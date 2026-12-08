from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm_sr.data import load_raw_dataset, load_split_matrix, observed_feature_ranges
from llm_sr.diagnostics import expression_complexity, expression_diagnostics, sampled_monotonicity
from llm_sr.fitting import compute_metrics, evaluate_expression


DEFAULT_DATASET_ROOT = ROOT / "resource" / "datasets" / "srsd" / "1_aging_csv"


def summarize_metric_rows(rows: list[dict[str, float]]) -> dict[str, float]:
    summary = {}
    for key in ["rmse", "mae", "r2"]:
        values = np.asarray([row[key] for row in rows], dtype=float)
        summary[f"{key}_mean"] = float(values.mean())
        summary[f"{key}_std"] = float(values.std())
    return summary


def kfold_metrics(train_matrix: np.ndarray, expression: str, n_splits: int) -> list[dict[str, float]]:
    splitter = KFold(n_splits=n_splits, shuffle=False)
    rows = []
    for _, test_index in splitter.split(train_matrix):
        fold_matrix = train_matrix[test_index]
        predictions = evaluate_expression(expression, fold_matrix[:, :-1])
        metrics = compute_metrics(fold_matrix[:, -1], predictions)
        metrics["n"] = int(fold_matrix.shape[0])
        rows.append(metrics)
    return rows


def build_parser():
    parser = argparse.ArgumentParser(description="Evaluate a fixed symbolic formula on the released PB aging splits")
    parser.add_argument("--target", choices=["Fe", "Hardness"], required=True)
    parser.add_argument("--expression", required=True)
    parser.add_argument("--dataset-root", default=str(DEFAULT_DATASET_ROOT))
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--output")
    return parser


def main():
    args = build_parser().parse_args()
    dataset_root = Path(args.dataset_root)
    raw_df = load_raw_dataset(dataset_root.parent)
    feature_ranges = observed_feature_ranges(raw_df)

    per_fold = []
    for fold in range(1, 6):
        train_matrix = load_split_matrix(dataset_root, args.target, fold, "train")
        val_matrix = load_split_matrix(dataset_root, args.target, fold, "val")
        test_matrix = load_split_matrix(dataset_root, args.target, fold, "test")
        train_metrics = compute_metrics(train_matrix[:, -1], evaluate_expression(args.expression, train_matrix[:, :-1]))
        validation_metrics = compute_metrics(val_matrix[:, -1], evaluate_expression(args.expression, val_matrix[:, :-1]))
        test_metrics = compute_metrics(test_matrix[:, -1], evaluate_expression(args.expression, test_matrix[:, :-1]))
        cv_rows = kfold_metrics(train_matrix, args.expression, args.cv_folds)
        per_fold.append(
            {
                "fold": fold,
                "split_sizes": {
                    "train": int(train_matrix.shape[0]),
                    "val": int(val_matrix.shape[0]),
                    "test": int(test_matrix.shape[0]),
                },
                "train_metrics": train_metrics,
                "validation_metrics": validation_metrics,
                "test_metrics": test_metrics,
                "cv_fold_metrics": cv_rows,
                "cv_dispersion": summarize_metric_rows(cv_rows),
            }
        )

    train_summary = summarize_metric_rows([item["train_metrics"] for item in per_fold])
    validation_summary = summarize_metric_rows([item["validation_metrics"] for item in per_fold])
    test_summary = summarize_metric_rows([item["test_metrics"] for item in per_fold])
    full_matrix = np.concatenate(
        [load_split_matrix(dataset_root, args.target, fold, split) for fold in range(1, 6) for split in ["train", "val", "test"]],
        axis=0,
    )
    report = {
        "evaluation_protocol_summary": {
            "target": args.target,
            "expression": args.expression,
            "dataset_path": str(dataset_root.parent / "polymer_aging_data.csv"),
            "runs": {"count": 5, "folds": [1, 2, 3, 4, 5]},
            "splits": {
                "train": int(per_fold[0]["split_sizes"]["train"]),
                "val": int(per_fold[0]["split_sizes"]["val"]),
                "test": int(per_fold[0]["split_sizes"]["test"]),
                "ratio": "7:1:2",
            },
            "cross_validation": {
                "folds": args.cv_folds,
                "scope": "training_split",
                "refit": False,
            },
            "validation_set_usage": "held_out_for_formula_screening",
        },
        "aggregated_performance": {
            "train": train_summary,
            "validation": validation_summary,
            "test": test_summary,
        },
        "expression_diagnostics": expression_diagnostics(args.expression, full_matrix[:, :-1]),
        "expression_complexity": expression_complexity(args.expression),
        "monotonicity_checks": sampled_monotonicity(args.expression, full_matrix[:, :-1], feature_ranges, args.target),
        "per_fold_diagnostics": per_fold,
    }

    output_path = Path(args.output) if args.output else ROOT / "paper_artifacts" / "llm" / f"{args.target.lower()}_formula_report.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(output_path)}, indent=2))


if __name__ == "__main__":
    main()
