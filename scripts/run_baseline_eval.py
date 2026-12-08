from __future__ import annotations

import argparse
from pathlib import Path

from paper_analysis_common import DEFAULT_DATASET_ROOT, ROOT, evaluate_model


def build_parser():
    parser = argparse.ArgumentParser(description="Run standardized baseline evaluation for the released paper splits")
    parser.add_argument("--model", choices=["mlr", "xgboost"], required=True)
    parser.add_argument("--target", choices=["Fe", "Hardness"], required=True)
    parser.add_argument("--dataset-root", default=str(DEFAULT_DATASET_ROOT))
    parser.add_argument("--output-dir", default=str(ROOT / "paper_artifacts" / "baselines"))
    parser.add_argument("--representative-fold", type=int, default=3)
    parser.add_argument("--figure-stem")
    return parser


def main():
    args = build_parser().parse_args()
    output_dir = Path(args.output_dir)
    figure_stem = args.figure_stem
    if figure_stem is None:
        figure_stem = f"{args.model}_{args.target.lower()}_fold{args.representative_fold}"
    evaluate_model(
        model_name=args.model,
        target=args.target,
        dataset_root=Path(args.dataset_root),
        output_dir=output_dir,
        representative_fold=args.representative_fold,
        figure_stem=figure_stem,
    )


if __name__ == "__main__":
    main()
