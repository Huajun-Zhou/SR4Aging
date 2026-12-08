from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm_sr.sr_baselines import (
    compute_regression_metrics,
    compute_train_feature_ranges,
    eval_compiled,
    run_evolutionary_sr,
    safe_compile_expression,
)
from scripts.run_revision_llm_ablation import run_single_fold_llm


EXT_CSV = ROOT / "resource" / "datasets" / "external_silicone_aging" / "silicone_aging_b0.csv"
OUT_DIR = ROOT / "paper_artifacts" / "revision" / "external_validation"

EXT_FEATURES = [
    "CI_surface",
    "CI_core",
    "XLD_surface",
    "XLD_core",
    "T_degC",
    "RH_percent",
    "salt_fog_h_per_cycle",
    "compression_percent",
]

SILICONE_PRIORS = [
    {
        "feature": "CI_surface",
        "direction": "decreasing",
        "mechanism": "surface carbonyl oxidation tracks thermo-oxidative degradation and lowers force retention",
    },
    {
        "feature": "CI_core",
        "direction": "decreasing",
        "mechanism": "bulk oxidation reduces elastic recovery and contact-force retention",
    },
    {
        "feature": "XLD_surface",
        "direction": "decreasing",
        "mechanism": "oxidative post-crosslinking increases compression set and reduces retained contact force",
    },
    {
        "feature": "T_degC",
        "direction": "decreasing",
        "mechanism": "higher aging temperature accelerates viscoelastic stress relaxation and chemical degradation",
    },
]


def build_silicone_physics_prompt(train_ranges: dict) -> str:
    range_lines = "\n".join(
        f"- {name}: min={train_ranges[name]['min']:.5g}, max={train_ranges[name]['max']:.5g}, mean={train_ranges[name]['mean']:.5g}"
        for name in EXT_FEATURES
    )
    prior_lines = "\n".join(
        f"- {p['feature']}: expected trend is {p['direction']} with respect to F_over_F0 ({p['mechanism']})"
        for p in SILICONE_PRIORS
    )
    return (
        "You are an expert computational materials scientist performing Physics-Guided Symbolic Regression for "
        "multi-field thermo-oxidative aging of filled silicone rubber gaskets (target: F_over_F0, normalized mechanical contact-force retention F/F0).\n\n"
        "## 1. Domain Variable Semantics\n"
        "- CI_surface: Near-surface FTIR carbonyl oxidation index (dimensionless, strictly positive)\n"
        "- CI_core: Bulk/core FTIR carbonyl oxidation index (dimensionless, strictly positive)\n"
        "- XLD_surface: Near-surface crosslink density (1e-4 mol/cm^3, strictly positive)\n"
        "- XLD_core: Bulk/core crosslink density (1e-4 mol/cm^3, strictly positive)\n"
        "- T_degC: Aging temperature (deg C)\n"
        "- RH_percent: Relative humidity (%)\n"
        "- salt_fog_h_per_cycle: Salt-fog exposure hours per cycle (h; note can be 0)\n"
        "- compression_percent: Applied static compression strain (%)\n\n"
        f"Observed training-split ranges (strictly training data only):\n{range_lines}\n\n"
        "## 2. Literature-Grounded Soft Monotonicity Priors\n"
        f"{prior_lines}\n\n"
        "## 3. Five Guiding Principles\n"
        "1. Physical Monotonicity: Prefer forms respecting the directional priors over the training domain.\n"
        "2. Non-Periodic Smooth Operators: Restrict operations to {+, -, *, /, **2, exp(), log()}. Do NOT use sin or cos.\n"
        "3. Modular Structure: Favor compact additive/ratio/exponential combinations capturing oxidation- and network-driven force relaxation.\n"
        "4. Parsimony (Occam's Razor): Use 1 to 4 basis terms per candidate.\n"
        "5. Numerical Fitting & Domain Safety: Provide symbolic basis_terms only (intercept and linear weights fitted by OLS on train); "
        "never place zero-capable variables (salt_fog_h_per_cycle) in denominators or log().\n\n"
        "Return ONLY a valid JSON array of candidate objects with keys: id, basis_terms (array of 1-4 SymPy expressions), rationale.\n"
    )


def _fit_ridge(x_tr: np.ndarray, y_tr: np.ndarray, x_va: np.ndarray, y_va: np.ndarray) -> object:
    best = None
    for alpha in [1e-3, 1e-2, 1e-1, 1.0, 5.0, 20.0, 100.0]:
        m = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(x_tr, y_tr)
        score = compute_regression_metrics(y_va, m.predict(x_va))["rmse"]
        if best is None or score < best[0]:
            best = (score, m)
    assert best is not None
    return best[1]


def _fit_xgb(x_tr: np.ndarray, y_tr: np.ndarray, x_va: np.ndarray, y_va: np.ndarray) -> object:
    best = None
    for n_est in [40, 80, 120]:
        for md in [2, 3]:
            for reg in [1.0, 5.0]:
                m = XGBRegressor(
                    n_estimators=n_est, learning_rate=0.08, max_depth=md, reg_lambda=reg, random_state=0, objective="reg:squarederror"
                ).fit(x_tr, y_tr)
                score = compute_regression_metrics(y_va, m.predict(x_va))["rmse"]
                if best is None or score < best[0]:
                    best = (score, m)
    assert best is not None
    return best[1]


def main():
    parser = argparse.ArgumentParser(description="External silicone rubber aging validation (4-fold LOTO)")
    parser.add_argument("--api-base", default="https://api.deepseek.com/v1")
    parser.add_argument("--api-key-env", default="DEEPSEEK_API_KEY")
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--candidates-per-round", type=int, default=8)
    parser.add_argument("--refinement-rounds", type=int, default=1)
    parser.add_argument("--skip-llm", action="store_true")
    args = parser.parse_args()

    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        env_path = ROOT / ".env"
        if env_path.exists():
            for line in env_path.read_text(encoding="utf-8").splitlines():
                if "=" in line and not line.strip().startswith("#"):
                    k, v = line.split("=", 1)
                    if k.strip() == args.api_key_env:
                        api_key = v.strip().strip('"').strip("'")
                        break

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(EXT_CSV)
    temps = sorted(int(t) for t in df["T_degC"].unique())

    rows = []
    for fold_idx, held_out_t in enumerate(temps, start=1):
        test_df = df[df["T_degC"] == held_out_t].copy()
        tr_all_df = df[df["T_degC"] != held_out_t].copy()

        # Specimen-grouped 80/20 split of tr_all_df into train and val (no specimen overlap)
        specs = sorted(tr_all_df["specimen_id"].unique().tolist())
        rng = np.random.default_rng(100 + fold_idx)
        rng.shuffle(specs)
        val_specs = set(specs[:7])
        val_df = tr_all_df[tr_all_df["specimen_id"].isin(val_specs)]
        tr_df = tr_all_df[~tr_all_df["specimen_id"].isin(val_specs)]

        x_tr, y_tr = tr_df[EXT_FEATURES].to_numpy(float), tr_df["F_over_F0"].to_numpy(float)
        x_va, y_va = val_df[EXT_FEATURES].to_numpy(float), val_df["F_over_F0"].to_numpy(float)
        x_te, y_te = test_df[EXT_FEATURES].to_numpy(float), test_df["F_over_F0"].to_numpy(float)

        # Baselines
        for mname, model in [
            ("MLR_all", LinearRegression().fit(x_tr, y_tr)),
            ("Ridge", _fit_ridge(x_tr, y_tr, x_va, y_va)),
            ("XGBoost_tuned", _fit_xgb(x_tr, y_tr, x_va, y_va)),
        ]:
            tm = compute_regression_metrics(y_te, model.predict(x_te))
            rows.append(
                {
                    "fold": fold_idx,
                    "held_out_T_degC": held_out_t,
                    "method": mname,
                    "test_rmse": tm["rmse"],
                    "test_mae": tm["mae"],
                    "test_r2": tm["r2"],
                    "expression": "",
                    "complexity_score": "",
                    "n_params": "",
                    "physics_violation": "",
                }
            )

        # G1 and G2 SR
        for mname, pg in [("G1_Unconstrained_SR", False), ("G2_Physics_Guided_SR_NoLLM", True)]:
            best_run = None
            for s in [10 * fold_idx + 1, 10 * fold_idx + 2]:
                r = run_evolutionary_sr(
                    x_tr, y_tr, x_va, y_va, target="F_over_F0", physics_guided=pg,
                    feature_names=EXT_FEATURES, priors=SILICONE_PRIORS, seed=s, population_size=140, generations=25,
                    parsimony_mode="multiplicative",
                )
                if best_run is None or r["best"]["selection_loss"] < best_run["selection_loss"]:
                    best_run = r["best"]
            _, fn = safe_compile_expression(best_run["expression"], EXT_FEATURES)
            tm = compute_regression_metrics(y_te, eval_compiled(fn, x_te))
            rows.append(
                {
                    "fold": fold_idx,
                    "held_out_T_degC": held_out_t,
                    "method": mname,
                    "test_rmse": tm["rmse"],
                    "test_mae": tm["mae"],
                    "test_r2": tm["r2"],
                    "expression": best_run["expression"],
                    "complexity_score": best_run["complexity"]["complexity_score"],
                    "n_params": best_run["complexity"]["n_params"],
                    "physics_violation": best_run["physics_audit"]["any_violation"],
                }
            )

        # G3 and G4 LLM-SR
        if not args.skip_llm and api_key:
            train_ranges = compute_train_feature_ranges(x_tr, EXT_FEATURES)
            for mode, pg, custom_p in [
                ("no_prior", False, None),
                ("physics_guided", True, build_silicone_physics_prompt(train_ranges)),
            ]:
                mode_label = "G4_Physics_Guided_LLM_SR" if pg else "G3_LLM_SR_NoPrior"
                fold_file = OUT_DIR / f"silicone_{mode}_T{held_out_t}.json"
                if fold_file.exists():
                    res = json.loads(fold_file.read_text(encoding="utf-8"))
                else:
                    res = run_single_fold_llm(
                        target="F_over_F0",
                        fold=fold_idx,
                        physics_guided=pg,
                        x_train=x_tr,
                        y_train=y_tr,
                        x_val=x_va,
                        y_val=y_va,
                        x_test=x_te,
                        y_test=y_te,
                        api_base=args.api_base,
                        api_key=api_key,
                        model=args.model,
                        n_candidates=args.candidates_per_round,
                        refinement_rounds=args.refinement_rounds,
                        temperature=0.4,
                        refinement_temperature=0.2,
                        seed=42 + 100 * fold_idx,
                        feature_names=EXT_FEATURES,
                        priors=SILICONE_PRIORS,
                        custom_system_prompt=custom_p,
                        parsimony_mode="multiplicative",
                    )
                    fold_file.write_text(
                        json.dumps({"timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "held_out_T_degC": held_out_t, **res}, indent=2),
                        encoding="utf-8",
                    )
                sel = res["selected"]
                tm = sel["test_metrics"]
                rows.append(
                    {
                        "fold": fold_idx,
                        "held_out_T_degC": held_out_t,
                        "method": mode_label,
                        "test_rmse": tm["rmse"],
                        "test_mae": tm["mae"],
                        "test_r2": tm["r2"],
                        "expression": sel["expression"],
                        "complexity_score": sel["complexity"]["complexity_score"],
                        "n_params": sel["complexity"]["n_params"],
                        "physics_violation": sel["physics_audit"]["any_violation"],
                    }
                )
                print(
                    f"[Silicone LOTO T={held_out_t}C] {mode_label:26s} | Test RMSE={tm['rmse']:.4f} | "
                    f"Viol={sel['physics_audit']['any_violation']} | Expr={sel['expression']}",
                    flush=True,
                )

    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUT_DIR / "external_loto_per_fold.csv", index=False)

    summary_rows = []
    print("\n=== EXTERNAL SILICONE RUBBER LOTO SUMMARY (70/90/110/130 C) ===")
    for method, grp in res_df.groupby("method", sort=False):
        viol_vals = grp["physics_violation"].astype(str).str.lower()
        viol_cnt = int((viol_vals == "true").sum()) if any(viol_vals.isin(["true", "false"])) else ""
        comp_nums = pd.to_numeric(grp["complexity_score"], errors="coerce").dropna()
        srow = {
            "method": method,
            "test_rmse_mean": float(grp["test_rmse"].mean()),
            "test_rmse_std_pop": float(grp["test_rmse"].std(ddof=0)),
            "test_mae_mean": float(grp["test_mae"].mean()),
            "test_r2_mean": float(grp["test_r2"].mean()),
            "mean_complexity": float(comp_nums.mean()) if len(comp_nums) else "",
            "physics_violations": viol_cnt,
        }
        summary_rows.append(srow)
        print(
            f"{method:28s} | RMSE={srow['test_rmse_mean']:.4f} +/- {srow['test_rmse_std_pop']:.4f} | "
            f"MAE={srow['test_mae_mean']:.4f} | R2={srow['test_r2_mean']:.4f} | Viol={viol_cnt}"
        )

    pd.DataFrame(summary_rows).to_csv(OUT_DIR / "external_loto_summary.csv", index=False)
    print(f"Saved external validation artifacts to {OUT_DIR}")


if __name__ == "__main__":
    main()
