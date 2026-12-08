from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm_sr.data import FEATURE_COLUMNS
from llm_sr.sr_baselines import (
    compute_regression_metrics,
    eval_compiled,
    run_evolutionary_sr,
    safe_compile_expression,
)


RAW_CSV = ROOT / "resource" / "datasets" / "srsd" / "polymer_aging_data.csv"
PHASE1_CSV = ROOT / "paper_artifacts" / "revision" / "baselines" / "phase1_per_fold_metrics.csv"
PHASE2_CSV = ROOT / "paper_artifacts" / "revision" / "llm_ablation" / "phase2_per_fold_metrics.csv"
OUT_DIR = ROOT / "paper_artifacts" / "revision" / "stats_and_logo"


def parse_series(sample_id: str) -> str:
    if sample_id == "0":
        return "control"
    parts = sample_id.split("-")
    if len(parts) == 2:
        return f"{parts[0]}C_0pct"
    if len(parts) == 3:
        return f"{parts[0]}C_{parts[1]}"
    return "other"


def paired_comparison(a_vals: np.ndarray, b_vals: np.ndarray, n_boot: int = 10000, seed: int = 0) -> dict:
    """Compare method A vs method B on identical folds (diff = A - B; negative means A is better)."""
    diff = np.asarray(a_vals, dtype=float) - np.asarray(b_vals, dtype=float)
    n = len(diff)
    mean_d = float(np.mean(diff))
    sd_d = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    se_d = sd_d / np.sqrt(n) if n > 1 else 0.0
    t_crit = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    ci_t = [mean_d - t_crit * se_d, mean_d + t_crit * se_d]

    rng = np.random.default_rng(seed)
    boot_means = rng.choice(diff, size=(n_boot, n), replace=True).mean(axis=1)
    ci_boot = [float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))]

    if sd_d > 1e-12:
        t_stat, p_t = stats.ttest_rel(a_vals, b_vals)
        t_stat, p_t = float(t_stat), float(p_t)
    else:
        t_stat, p_t = 0.0, 1.0

    try:
        if np.allclose(diff, 0.0):
            w_stat, p_w = 0.0, 1.0
        else:
            w_res = stats.wilcoxon(a_vals, b_vals, zero_method="wilcox", alternative="two-sided")
            w_stat, p_w = float(w_res.statistic), float(w_res.pvalue)
    except Exception:
        w_stat, p_w = float("nan"), float("nan")

    return {
        "n_folds": n,
        "a_mean": float(np.mean(a_vals)),
        "b_mean": float(np.mean(b_vals)),
        "mean_diff_A_minus_B": mean_d,
        "std_diff": sd_d,
        "ci95_t": ci_t,
        "ci95_bootstrap": ci_boot,
        "paired_t_stat": t_stat,
        "paired_t_pvalue": p_t,
        "wilcoxon_stat": w_stat,
        "wilcoxon_pvalue": p_w,
        "a_better_folds": int(np.sum(diff < -1e-12)),
        "b_better_folds": int(np.sum(diff > 1e-12)),
        "per_fold_diffs": [float(x) for x in diff],
    }


def _fit_ridge_logo(x_tr: np.ndarray, y_tr: np.ndarray) -> object:
    alphas = [1e-2, 1e-1, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0]
    kf = KFold(n_splits=5, shuffle=True, random_state=0)
    best = None
    for a in alphas:
        rmses = []
        for i_tr, i_va in kf.split(x_tr):
            m = make_pipeline(StandardScaler(), Ridge(alpha=a)).fit(x_tr[i_tr], y_tr[i_tr])
            rmses.append(compute_regression_metrics(y_tr[i_va], m.predict(x_tr[i_va]))["rmse"])
        score = float(np.mean(rmses))
        if best is None or score < best[0]:
            best = (score, a)
    assert best is not None
    return make_pipeline(StandardScaler(), Ridge(alpha=best[1])).fit(x_tr, y_tr)


def _fit_xgb_logo(x_tr: np.ndarray, y_tr: np.ndarray) -> object:
    grid = [
        {"n_estimators": n_est, "learning_rate": lr, "max_depth": md, "reg_lambda": reg}
        for n_est in [30, 60, 100]
        for lr in [0.05, 0.1]
        for md in [2, 3]
        for reg in [1.0, 5.0]
    ]
    kf = KFold(n_splits=5, shuffle=True, random_state=0)
    best = None
    for cfg in grid:
        rmses = []
        for i_tr, i_va in kf.split(x_tr):
            m = XGBRegressor(random_state=0, objective="reg:squarederror", **cfg).fit(x_tr[i_tr], y_tr[i_tr])
            rmses.append(compute_regression_metrics(y_tr[i_va], m.predict(x_tr[i_va]))["rmse"])
        score = float(np.mean(rmses))
        if best is None or score < best[0]:
            best = (score, cfg)
    assert best is not None
    return XGBRegressor(random_state=0, objective="reg:squarederror", **best[1]).fit(x_tr, y_tr)


def _fit_skeleton_ols(target: str, x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray) -> np.ndarray:
    def design(x: np.ndarray) -> np.ndarray:
        if target == "Fe":
            w2, w4, xld = x[:, 1], x[:, 3], x[:, 8]
            return np.column_stack([np.ones(len(x)), 1.0 / xld, w4 / xld, (w4 ** 2) / xld, w2])
        w4, v3, xld = x[:, 3], x[:, 6], x[:, 8]
        return np.column_stack([np.ones(len(x)), xld, 1.0 / v3, w4, w4 ** 2])

    X_tr = design(x_tr)
    beta, _, _, _ = np.linalg.lstsq(X_tr, y_tr, rcond=None)
    return design(x_te) @ beta


def run_logo_validation() -> dict:
    df = pd.read_csv(RAW_CSV)
    df["series"] = df["sample"].astype(str).apply(parse_series)
    X_all = df[FEATURE_COLUMNS].to_numpy(dtype=float)

    loto_groups = ["50C_0pct", "60C_0pct", "70C_0pct"]
    loso_groups = ["60C_5%", "60C_10%", "60C_15%"]
    all_groups = [("LOTO", g) for g in loto_groups] + [("LOSO", g) for g in loso_groups]

    logo_rows = []
    for target in ["Fe", "Hardness"]:
        y_all = df[target].to_numpy(dtype=float)
        for group_type, group_name in all_groups:
            test_mask = (df["series"] == group_name).to_numpy()
            train_mask = ~test_mask
            x_tr_full, y_tr_full = X_all[train_mask], y_all[train_mask]
            x_te, y_te = X_all[test_mask], y_all[test_mask]

            # Deterministic internal train/val split (26 train / 5 val) for SR selection without touching test group
            rng = np.random.default_rng(abs(hash((target, group_name))) % (2**31))
            idx = np.arange(len(y_tr_full))
            rng.shuffle(idx)
            val_idx, tr_idx = idx[:5], idx[5:]
            x_tr, y_tr = x_tr_full[tr_idx], y_tr_full[tr_idx]
            x_va, y_va = x_tr_full[val_idx], y_tr_full[val_idx]

            # 1. MLR_all
            m_mlr = LinearRegression().fit(x_tr_full, y_tr_full)
            preds = {
                "MLR_all": m_mlr.predict(x_te),
                "Ridge": _fit_ridge_logo(x_tr_full, y_tr_full).predict(x_te),
                "XGBoost_tuned": _fit_xgb_logo(x_tr_full, y_tr_full).predict(x_te),
                "Manuscript_Skeleton_Refit": _fit_skeleton_ols(target, x_tr_full, y_tr_full, x_te),
            }

            # G1 and G2 SR (3 seeds)
            for label, pg in [("G1_Unconstrained_SR", False), ("G2_Physics_Guided_SR_NoLLM", True)]:
                runs = []
                for s in [11, 22, 33]:
                    r = run_evolutionary_sr(
                        x_tr, y_tr, x_va, y_va, target=target, physics_guided=pg, seed=s, population_size=140, generations=25
                    )
                    runs.append((r["best"]["selection_loss"], r["best"]))
                runs.sort(key=lambda item: item[0])
                expr_str = runs[0][1]["expression"]
                _, fn = safe_compile_expression(expr_str)
                preds[label] = eval_compiled(fn, x_te)

            for method_name, y_pred in preds.items():
                m = compute_regression_metrics(y_te, y_pred)
                logo_rows.append(
                    {
                        "target": target,
                        "group_type": group_type,
                        "held_out_group": group_name,
                        "n_test": int(len(y_te)),
                        "method": method_name,
                        "test_rmse": m["rmse"],
                        "test_mae": m["mae"],
                        "test_r2": m["r2"],
                    }
                )

    logo_df = pd.DataFrame(logo_rows)
    summary_rows = []
    for (target, group_type, method), grp in logo_df.groupby(["target", "group_type", "method"]):
        summary_rows.append(
            {
                "target": target,
                "group_type": group_type,
                "method": method,
                "mean_rmse": float(grp["test_rmse"].mean()),
                "std_rmse": float(grp["test_rmse"].std(ddof=0)),
                "mean_mae": float(grp["test_mae"].mean()),
                "std_mae": float(grp["test_mae"].std(ddof=0)),
            }
        )
    return {"per_group": logo_rows, "summary": summary_rows}


def run_paired_stats_from_csvs() -> dict:
    dfs = []
    if PHASE1_CSV.exists():
        dfs.append(pd.read_csv(PHASE1_CSV))
    if PHASE2_CSV.exists():
        dfs.append(pd.read_csv(PHASE2_CSV))
    if not dfs:
        return {}
    df = pd.concat(dfs, ignore_index=True)

    results = {}
    for target in ["Fe", "Hardness"]:
        sub = df[df["target"] == target]
        methods = sorted(sub["method"].unique().tolist())
        piv_rmse = sub.pivot(index="fold", columns="method", values="test_rmse").sort_index()
        piv_mae = sub.pivot(index="fold", columns="method", values="test_mae").sort_index()

        # Choose reference method (G4 if available, else G2)
        ref = "G4_Physics_Guided_LLM_SR" if "G4_Physics_Guided_LLM_SR" in methods else "G2_Physics_Guided_SR_NoLLM"
        comps = {}
        for other in methods:
            if other == ref:
                continue
            comps[f"{ref}_vs_{other}"] = {
                "rmse": paired_comparison(piv_rmse[ref].to_numpy(), piv_rmse[other].to_numpy()),
                "mae": paired_comparison(piv_mae[ref].to_numpy(), piv_mae[other].to_numpy()),
            }
        # Also explicitly compare G2 vs G1 if both present
        if "G2_Physics_Guided_SR_NoLLM" in methods and "G1_Unconstrained_SR" in methods:
            comps["G2_vs_G1"] = {
                "rmse": paired_comparison(piv_rmse["G2_Physics_Guided_SR_NoLLM"].to_numpy(), piv_rmse["G1_Unconstrained_SR"].to_numpy()),
                "mae": paired_comparison(piv_mae["G2_Physics_Guided_SR_NoLLM"].to_numpy(), piv_mae["G1_Unconstrained_SR"].to_numpy()),
            }
        results[target] = {
            "reference_method": ref,
            "methods_included": methods,
            "comparisons": comps,
        }
    return results


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    paired = run_paired_stats_from_csvs()
    logo = run_logo_validation()

    (OUT_DIR / "paired_statistics.json").write_text(json.dumps(paired, indent=2), encoding="utf-8")
    (OUT_DIR / "logo_validation.json").write_text(json.dumps(logo, indent=2), encoding="utf-8")

    with (OUT_DIR / "logo_per_group.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(logo["per_group"][0].keys()))
        writer.writeheader()
        writer.writerows(logo["per_group"])

    with (OUT_DIR / "logo_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(logo["summary"][0].keys()))
        writer.writeheader()
        writer.writerows(logo["summary"])

    print("=== LOGO Validation Summary ===")
    for row in logo["summary"]:
        print(
            f"[{row['target']:8s}] {row['group_type']:4s} | {row['method']:28s} | "
            f"RMSE={row['mean_rmse']:.4f} +/- {row['std_rmse']:.4f} | MAE={row['mean_mae']:.4f}"
        )


if __name__ == "__main__":
    main()
