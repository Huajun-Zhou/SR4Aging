from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm_sr.data import FEATURE_COLUMNS
from llm_sr.sr_baselines import eval_compiled, safe_compile_expression, verify_physics_and_domain

RAW_CSV = ROOT / "resource" / "datasets" / "srsd" / "polymer_aging_data.csv"
OUT_JSON = ROOT / "paper_artifacts" / "revision" / "stats_and_logo" / "extrapolation_and_sensitivity_audit.json"


def audit_equation(name: str, target: str, expression: str, x_all: np.ndarray) -> dict:
    expr, fn = safe_compile_expression(expression, FEATURE_COLUMNS)
    free_vars = sorted(str(s) for s in expr.free_symbols)
    mins = np.min(x_all, axis=0)
    maxs = np.max(x_all, axis=0)
    spans = maxs - mins

    # 1. Perturbation sensitivity (+1% of empirical range)
    base_pred = eval_compiled(fn, x_all)
    y_span = float(np.max(base_pred) - np.min(base_pred))
    sensitivity = {}
    for var in free_vars:
        idx = FEATURE_COLUMNS.index(var)
        eps = 0.01 * spans[idx]
        x_plus = x_all.copy()
        x_plus[:, idx] += eps
        delta = np.abs(eval_compiled(fn, x_plus) - base_pred)
        sensitivity[var] = {
            "epsilon_1pct_range": float(eps),
            "mean_abs_delta": float(np.mean(delta)),
            "max_abs_delta": float(np.max(delta)),
            "normalized_mean_delta": float(np.mean(delta) / max(y_span, 1e-8)),
        }

    # 2. Domain-margin extrapolation stress test (0%, +10%, +20%, +35% outside observed hyperbox)
    rng = np.random.default_rng(42)
    margin_results = {}
    for margin in [0.0, 0.10, 0.20, 0.35]:
        lo = mins - margin * spans
        hi = maxs + margin * spans
        # Keep physically non-negative quantities >= 1e-4 unless testing singularity warning
        x_grid = rng.uniform(np.maximum(lo, 1e-4), hi, size=(2000, len(FEATURE_COLUMNS)))
        preds = eval_compiled(fn, x_grid)
        finite_frac = float(np.isfinite(preds).mean())
        p_min = float(np.nanmin(preds)) if np.isfinite(preds).any() else float("nan")
        p_max = float(np.nanmax(preds)) if np.isfinite(preds).any() else float("nan")
        plausible = bool(
            finite_frac == 1.0
            and ((0.0 < p_min and p_max < 1.5) if target == "Fe" else (40.0 < p_min and p_max < 100.0))
        )
        margin_results[f"margin_{int(margin*100)}pct"] = {
            "finite_fraction": finite_frac,
            "pred_min": p_min,
            "pred_max": p_max,
            "physically_plausible_bounds": plausible,
            "xld_tested_range": [float(max(lo[8], 1e-4)), float(hi[8])],
            "v3_tested_range": [float(max(lo[6], 1e-4)), float(hi[6])],
            "w4_tested_range": [float(max(lo[3], 1e-4)), float(hi[3])],
        }

    # 3. Physics audit over full observed dataset
    phys = verify_physics_and_domain(expression, x_all, target=target, feature_names=FEATURE_COLUMNS, seed=42)

    return {
        "name": name,
        "target": target,
        "expression": expression,
        "free_variables": free_vars,
        "observed_prediction_range": [float(np.min(base_pred)), float(np.max(base_pred))],
        "physics_audit": phys,
        "perturbation_sensitivity_1pct": sensitivity,
        "extrapolation_stress_test": margin_results,
    }


def main():
    df = pd.read_csv(RAW_CSV)
    x_all = df[FEATURE_COLUMNS].to_numpy(dtype=float)

    # Fit compact G4 consensus skeletons on full N=37 strictly for sensitivity/applicability-domain characterization
    xld = x_all[:, 8]
    y_fe = df["Fe"].to_numpy(dtype=float)
    b_fe, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(xld)), 1.0 / xld]), y_fe, rcond=None)
    fe_compact_expr = f"{b_fe[0]:.4f} + {b_fe[1]:.4f}/XLD"

    y_h = df["Hardness"].to_numpy(dtype=float)
    b_h, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(xld)), xld]), y_h, rcond=None)
    h_compact_expr = f"{b_h[0]:.2f} + {b_h[1]:.2f}*XLD"

    audits = [
        audit_equation("Eq10_Fe_manuscript", "Fe", "0.157 + (2.44 - 0.35*w4 + 16.33*w4**2)/XLD - 1.15*w2", x_all),
        audit_equation("G4_Fe_consensus_2param", "Fe", fe_compact_expr, x_all),
        audit_equation("Eq6_Hardness_manuscript", "Hardness", "33.94 + 12.63*XLD + 0.192/v3 - 127.35*w4 + 1180.94*w4**2", x_all),
        audit_equation("G4_Hardness_consensus_2param", "Hardness", h_compact_expr, x_all),
    ]

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(audits, indent=2), encoding="utf-8")
    for a in audits:
        m0 = a["extrapolation_stress_test"]["margin_0pct"]
        m20 = a["extrapolation_stress_test"]["margin_20pct"]
        m35 = a["extrapolation_stress_test"]["margin_35pct"]
        print(
            f"{a['name']:30s} | Expr={a['expression']}\n"
            f"   0% margin: [{m0['pred_min']:.3f}, {m0['pred_max']:.3f}] plausible={m0['physically_plausible_bounds']} | "
            f"20%: [{m20['pred_min']:.3f}, {m20['pred_max']:.3f}] plausible={m20['physically_plausible_bounds']} | "
            f"35%: [{m35['pred_min']:.3f}, {m35['pred_max']:.3f}] plausible={m35['physically_plausible_bounds']}"
        )


if __name__ == "__main__":
    main()
