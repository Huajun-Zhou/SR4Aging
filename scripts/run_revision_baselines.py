from __future__ import annotations

import csv
import json
import platform
import sys
from pathlib import Path

import numpy as np
import scipy
import sklearn
import sympy
import xgboost
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm_sr.data import FEATURE_COLUMNS, load_split_matrix
from llm_sr.sr_baselines import (
    compute_regression_metrics,
    eval_compiled,
    run_evolutionary_sr,
    safe_compile_expression,
)


DATASET_ROOT = ROOT / "resource" / "datasets" / "srsd" / "1_aging_csv"
OUT_DIR = ROOT / "paper_artifacts" / "revision" / "baselines"


def _inner_cv_score(model_builder, x_train: np.ndarray, y_train: np.ndarray, n_splits: int = 5) -> float:
    kf = KFold(n_splits=min(n_splits, len(y_train)), shuffle=False)
    rmses = []
    for tr_idx, va_idx in kf.split(x_train):
        model = model_builder()
        model.fit(x_train[tr_idx], y_train[tr_idx])
        pred = model.predict(x_train[va_idx])
        rmses.append(compute_regression_metrics(y_train[va_idx], pred)["rmse"])
    return float(np.mean(rmses))


def fit_eval_mlr_all(x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray, x_test: np.ndarray, y_test: np.ndarray) -> dict:
    model = LinearRegression()
    model.fit(x_train, y_train)
    return {
        "train": compute_regression_metrics(y_train, model.predict(x_train)),
        "val": compute_regression_metrics(y_val, model.predict(x_val)),
        "test": compute_regression_metrics(y_test, model.predict(x_test)),
        "details": {"n_features": int(x_train.shape[1]), "n_params": int(x_train.shape[1] + 1)},
    }


def fit_eval_mlr_forward(x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray, x_test: np.ndarray, y_test: np.ndarray) -> dict:
    """Strictly leak-free greedy forward feature selection (1..5 features) chosen by inner 5-fold CV + val."""
    n_features = x_train.shape[1]
    selected: list[int] = []
    best_overall = None
    for _ in range(min(5, n_features)):
        best_step = None
        for f_idx in range(n_features):
            if f_idx in selected:
                continue
            cand = selected + [f_idx]
            cv_rmse = _inner_cv_score(lambda: LinearRegression(), x_train[:, cand], y_train)
            model = LinearRegression().fit(x_train[:, cand], y_train)
            val_rmse = compute_regression_metrics(y_val, model.predict(x_val[:, cand]))["rmse"]
            score = 0.5 * cv_rmse + 0.5 * val_rmse
            if best_step is None or score < best_step[0]:
                best_step = (score, f_idx, cand, cv_rmse, val_rmse, model)
        assert best_step is not None
        score, f_idx, cand, cv_rmse, val_rmse, model = best_step
        selected = cand
        if best_overall is None or score < best_overall[0]:
            best_overall = (score, list(cand), cv_rmse, val_rmse, model)

    assert best_overall is not None
    _, best_cols, cv_rmse, _, model = best_overall
    return {
        "train": compute_regression_metrics(y_train, model.predict(x_train[:, best_cols])),
        "val": compute_regression_metrics(y_val, model.predict(x_val[:, best_cols])),
        "test": compute_regression_metrics(y_test, model.predict(x_test[:, best_cols])),
        "details": {
            "selected_features": [FEATURE_COLUMNS[i] for i in best_cols],
            "inner_cv_rmse": float(cv_rmse),
            "n_params": int(len(best_cols) + 1),
        },
    }


def fit_eval_ridge(x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray, x_test: np.ndarray, y_test: np.ndarray) -> dict:
    alphas = [1e-3, 1e-2, 1e-1, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0]
    best = None
    for alpha in alphas:
        cv_rmse = _inner_cv_score(lambda a=alpha: make_pipeline(StandardScaler(), Ridge(alpha=a)), x_train, y_train)
        model = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(x_train, y_train)
        val_rmse = compute_regression_metrics(y_val, model.predict(x_val))["rmse"]
        score = 0.5 * cv_rmse + 0.5 * val_rmse
        if best is None or score < best[0]:
            best = (score, alpha, cv_rmse, model)
    assert best is not None
    _, alpha, cv_rmse, model = best
    return {
        "train": compute_regression_metrics(y_train, model.predict(x_train)),
        "val": compute_regression_metrics(y_val, model.predict(x_val)),
        "test": compute_regression_metrics(y_test, model.predict(x_test)),
        "details": {"alpha": float(alpha), "inner_cv_rmse": float(cv_rmse), "n_params": int(x_train.shape[1] + 1)},
    }


def fit_eval_xgboost_default(x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray, x_test: np.ndarray, y_test: np.ndarray) -> dict:
    model = XGBRegressor(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        random_state=0,
        objective="reg:squarederror",
    )
    model.fit(x_train, y_train)
    return {
        "train": compute_regression_metrics(y_train, model.predict(x_train)),
        "val": compute_regression_metrics(y_val, model.predict(x_val)),
        "test": compute_regression_metrics(y_test, model.predict(x_test)),
        "details": {"n_estimators": 100, "learning_rate": 0.1, "max_depth": 3, "random_state": 0},
    }


def fit_eval_xgboost_tuned(x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray, x_test: np.ndarray, y_test: np.ndarray) -> dict:
    grid = [
        {"n_estimators": n_est, "learning_rate": lr, "max_depth": md, "reg_lambda": reg}
        for n_est in [30, 60, 100]
        for lr in [0.05, 0.1]
        for md in [2, 3]
        for reg in [1.0, 5.0]
    ]
    best = None
    for cfg in grid:
        cv_rmse = _inner_cv_score(
            lambda c=cfg: XGBRegressor(random_state=0, objective="reg:squarederror", **c),
            x_train,
            y_train,
        )
        model = XGBRegressor(random_state=0, objective="reg:squarederror", **cfg).fit(x_train, y_train)
        val_rmse = compute_regression_metrics(y_val, model.predict(x_val))["rmse"]
        score = 0.5 * cv_rmse + 0.5 * val_rmse
        if best is None or score < best[0]:
            best = (score, cfg, cv_rmse, model)
    assert best is not None
    _, cfg, cv_rmse, model = best
    return {
        "train": compute_regression_metrics(y_train, model.predict(x_train)),
        "val": compute_regression_metrics(y_val, model.predict(x_val)),
        "test": compute_regression_metrics(y_test, model.predict(x_test)),
        "details": {**cfg, "random_state": 0, "inner_cv_rmse": float(cv_rmse)},
    }


def fit_eval_sr_ablation(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    target: str,
    physics_guided: bool,
    fold: int,
) -> dict:
    # Run 3 independent seeds strictly on train+val and pick best by selection_loss (never seeing test)
    seed_runs = []
    for s_idx, seed in enumerate([100 * fold + 1, 100 * fold + 2, 100 * fold + 3]):
        res = run_evolutionary_sr(
            x_train=x_train,
            y_train=y_train,
            x_val=x_val,
            y_val=y_val,
            target=target,
            physics_guided=physics_guided,
            seed=seed,
            population_size=160,
            generations=30,
        )
        seed_runs.append((res["best"]["selection_loss"], seed, res))
    seed_runs.sort(key=lambda item: item[0])
    _, best_seed, best_res = seed_runs[0]
    chosen = best_res["best"]
    expr_str = chosen["expression"]
    _, fn = safe_compile_expression(expr_str)
    pred_test = eval_compiled(fn, x_test)
    test_metrics = compute_regression_metrics(y_test, pred_test)
    return {
        "train": chosen["train_metrics"],
        "val": chosen["val_metrics"],
        "test": test_metrics,
        "details": {
            "expression": expr_str,
            "best_seed": best_seed,
            "seeds_tried": [100 * fold + 1, 100 * fold + 2, 100 * fold + 3],
            "total_unique_evaluated": sum(r[2]["total_unique_evaluated"] for r in seed_runs),
            "complexity": chosen["complexity"],
            "physics_audit": chosen["physics_audit"],
            "inner_cv_rmse": chosen["inner_cv_rmse"],
        },
    }


def summarize_folds(per_fold: list[dict]) -> dict:
    out = {}
    for split in ["train", "val", "test"]:
        out[split] = {}
        for metric in ["rmse", "mae", "r2"]:
            vals = np.array([row[split][metric] for row in per_fold], dtype=float)
            out[split][f"{metric}_mean"] = float(np.mean(vals))
            out[split][f"{metric}_std_pop"] = float(np.std(vals, ddof=0))
            out[split][f"{metric}_std_sample"] = float(np.std(vals, ddof=1))
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    env_meta = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "sympy": sympy.__version__,
        "scikit_learn": sklearn.__version__,
        "xgboost": xgboost.__version__,
        "dataset_root": str(DATASET_ROOT),
        "protocol": "Canonical disjoint 5-fold test partition (train 25-26 / val 4 / test 7-8); all tuning and selection strictly inside train+val.",
    }

    all_results: dict = {"environment": env_meta, "targets": {}}
    flat_rows = []
    summary_rows = []

    methods = [
        ("MLR_all", lambda tr_x, tr_y, va_x, va_y, te_x, te_y, tgt, k: fit_eval_mlr_all(tr_x, tr_y, va_x, va_y, te_x, te_y)),
        ("MLR_forward", lambda tr_x, tr_y, va_x, va_y, te_x, te_y, tgt, k: fit_eval_mlr_forward(tr_x, tr_y, va_x, va_y, te_x, te_y)),
        ("Ridge", lambda tr_x, tr_y, va_x, va_y, te_x, te_y, tgt, k: fit_eval_ridge(tr_x, tr_y, va_x, va_y, te_x, te_y)),
        ("XGBoost_default", lambda tr_x, tr_y, va_x, va_y, te_x, te_y, tgt, k: fit_eval_xgboost_default(tr_x, tr_y, va_x, va_y, te_x, te_y)),
        ("XGBoost_tuned", lambda tr_x, tr_y, va_x, va_y, te_x, te_y, tgt, k: fit_eval_xgboost_tuned(tr_x, tr_y, va_x, va_y, te_x, te_y)),
        ("G1_Unconstrained_SR", lambda tr_x, tr_y, va_x, va_y, te_x, te_y, tgt, k: fit_eval_sr_ablation(tr_x, tr_y, va_x, va_y, te_x, te_y, tgt, physics_guided=False, fold=k)),
        ("G2_Physics_Guided_SR_NoLLM", lambda tr_x, tr_y, va_x, va_y, te_x, te_y, tgt, k: fit_eval_sr_ablation(tr_x, tr_y, va_x, va_y, te_x, te_y, tgt, physics_guided=True, fold=k)),
    ]

    for target in ["Fe", "Hardness"]:
        all_results["targets"][target] = {}
        for method_name, runner in methods:
            per_fold = []
            for fold in range(1, 6):
                tr = load_split_matrix(DATASET_ROOT, target, fold, "train")
                va = load_split_matrix(DATASET_ROOT, target, fold, "val")
                te = load_split_matrix(DATASET_ROOT, target, fold, "test")
                res = runner(tr[:, :-1], tr[:, -1], va[:, :-1], va[:, -1], te[:, :-1], te[:, -1], target, fold)
                res["fold"] = fold
                per_fold.append(res)
                flat_rows.append(
                    {
                        "target": target,
                        "method": method_name,
                        "fold": fold,
                        "train_rmse": res["train"]["rmse"],
                        "val_rmse": res["val"]["rmse"],
                        "test_rmse": res["test"]["rmse"],
                        "test_mae": res["test"]["mae"],
                        "test_r2": res["test"]["r2"],
                        "expression": res["details"].get("expression", ""),
                        "complexity_score": (res["details"].get("complexity") or {}).get("complexity_score", ""),
                        "n_params": (res["details"].get("complexity") or {}).get("n_params", res["details"].get("n_params", "")),
                        "physics_violation": (res["details"].get("physics_audit") or {}).get("any_violation", ""),
                    }
                )
            summary = summarize_folds(per_fold)
            all_results["targets"][target][method_name] = {
                "summary": summary,
                "per_fold": per_fold,
            }
            summary_rows.append(
                {
                    "target": target,
                    "method": method_name,
                    "test_rmse_mean": summary["test"]["rmse_mean"],
                    "test_rmse_std_pop": summary["test"]["rmse_std_pop"],
                    "test_rmse_std_sample": summary["test"]["rmse_std_sample"],
                    "test_mae_mean": summary["test"]["mae_mean"],
                    "test_mae_std_pop": summary["test"]["mae_std_pop"],
                    "test_r2_mean": summary["test"]["r2_mean"],
                }
            )
            print(
                f"[{target:8s}] {method_name:28s} | "
                f"Test RMSE = {summary['test']['rmse_mean']:.4f} +/- {summary['test']['rmse_std_pop']:.4f} | "
                f"Test MAE = {summary['test']['mae_mean']:.4f} +/- {summary['test']['mae_std_pop']:.4f}"
            )

    (OUT_DIR / "phase1_baselines_full.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    with (OUT_DIR / "phase1_per_fold_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat_rows[0].keys()))
        writer.writeheader()
        writer.writerows(flat_rows)
    with (OUT_DIR / "phase1_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"Saved Phase 1 artifacts to {OUT_DIR}")


if __name__ == "__main__":
    main()
