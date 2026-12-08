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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm_sr.data import FEATURE_COLUMNS
from llm_sr.evidence import TARGET_PRIORS
from scripts.run_revision_llm_ablation import run_single_fold_llm
from scripts.run_revision_stats_and_logo import parse_series

RAW_CSV = ROOT / "resource" / "datasets" / "srsd" / "polymer_aging_data.csv"
OUT_DIR = ROOT / "paper_artifacts" / "revision" / "stats_and_logo"
LOGO_LLM_DIR = OUT_DIR / "pb_logo_g4"


def main():
    parser = argparse.ArgumentParser(description="Run end-to-end leak-free G4 Physics-Guided LLM-SR on PB LOTO and LOSO groups")
    parser.add_argument("--api-base", default="https://api.deepseek.com/v1")
    parser.add_argument("--api-key-env", default="DEEPSEEK_API_KEY")
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--candidates-per-round", type=int, default=8)
    parser.add_argument("--refinement-rounds", type=int, default=2)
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
    if not api_key:
        raise RuntimeError(f"Missing {args.api_key_env}")

    LOGO_LLM_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(RAW_CSV)
    df["series"] = df["sample"].astype(str).apply(parse_series)
    X_all = df[FEATURE_COLUMNS].to_numpy(dtype=float)

    all_groups = [
        ("LOTO", "50C_0pct"),
        ("LOTO", "60C_0pct"),
        ("LOTO", "70C_0pct"),
        ("LOSO", "60C_5%"),
        ("LOSO", "60C_10%"),
        ("LOSO", "60C_15%"),
    ]

    g4_rows = []
    for target in ["Fe", "Hardness"]:
        y_all = df[target].to_numpy(dtype=float)
        for g_idx, (group_type, group_name) in enumerate(all_groups, start=1):
            test_mask = (df["series"] == group_name).to_numpy()
            train_mask = ~test_mask
            x_tr_full, y_tr_full = X_all[train_mask], y_all[train_mask]
            x_te, y_te = X_all[test_mask], y_all[test_mask]

            # Identical deterministic internal split (26 train / 5 val) as run_revision_stats_and_logo.py
            rng = np.random.default_rng(abs(hash((target, group_name))) % (2**31))
            idx = np.arange(len(y_tr_full))
            rng.shuffle(idx)
            val_idx, tr_idx = idx[:5], idx[5:]
            x_tr, y_tr = x_tr_full[tr_idx], y_tr_full[tr_idx]
            x_va, y_va = x_tr_full[val_idx], y_tr_full[val_idx]

            safe_g = group_name.replace("%", "pct")
            out_file = LOGO_LLM_DIR / f"{target.lower()}_{group_type.lower()}_{safe_g}.json"
            if out_file.exists():
                res = json.loads(out_file.read_text(encoding="utf-8"))
                print(f"[RESUME] {out_file.name}", flush=True)
            else:
                res = run_single_fold_llm(
                    target=target,
                    fold=g_idx,
                    physics_guided=True,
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
                    seed=700 + 10 * g_idx,
                    feature_names=FEATURE_COLUMNS,
                    priors=TARGET_PRIORS[target],
                )
                out_file.write_text(
                    json.dumps(
                        {
                            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                            "group_type": group_type,
                            "held_out_group": group_name,
                            **res,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )

            sel = res["selected"]
            tm = sel["test_metrics"]
            g4_rows.append(
                {
                    "target": target,
                    "group_type": group_type,
                    "held_out_group": group_name,
                    "n_test": int(len(y_te)),
                    "method": "G4_Physics_Guided_LLM_SR",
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
                f"[{target:8s}] {group_type} {group_name:9s} | G4 Test RMSE={tm['rmse']:.4f} | "
                f"Viol={sel['physics_audit']['any_violation']} | Expr={sel['expression']}",
                flush=True,
            )

    pd.DataFrame(g4_rows).to_csv(OUT_DIR / "logo_g4_per_group.csv", index=False)

    # Merge into logo_per_group.csv and rebuild logo_summary.csv cleanly
    base_df = pd.read_csv(OUT_DIR / "logo_per_group.csv")
    base_df = base_df[base_df["method"] != "G4_Physics_Guided_LLM_SR"]
    add_df = pd.DataFrame(g4_rows)[["target", "group_type", "held_out_group", "n_test", "method", "test_rmse", "test_mae", "test_r2"]]
    merged = pd.concat([base_df, add_df], ignore_index=True)
    merged.to_csv(OUT_DIR / "logo_per_group.csv", index=False)

    summary_rows = []
    for (target, group_type, method), grp in merged.groupby(["target", "group_type", "method"]):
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
    pd.DataFrame(summary_rows).to_csv(OUT_DIR / "logo_summary.csv", index=False)
    print("\n=== UPDATED PB LOGO SUMMARY (WITH END-TO-END G4) ===")
    for row in summary_rows:
        if row["method"] in {"G4_Physics_Guided_LLM_SR", "G2_Physics_Guided_SR_NoLLM", "XGBoost_tuned", "Ridge", "G1_Unconstrained_SR"}:
            print(f"[{row['target']:8s}] {row['group_type']:4s} | {row['method']:28s} | RMSE={row['mean_rmse']:.4f} +/- {row['std_rmse']:.4f}")


if __name__ == "__main__":
    main()
