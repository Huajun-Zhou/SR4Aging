from __future__ import annotations

from pathlib import Path

from paper_analysis_common import ROOT, evaluate_model


def main():
    base_output = ROOT / "paper_artifacts" / "baselines"
    evaluate_model(
        model_name="mlr",
        target="Hardness",
        dataset_root=ROOT / "resource" / "datasets" / "srsd" / "1_aging_csv",
        output_dir=base_output,
        representative_fold=3,
        figure_stem="mlr_hardness_fold3",
    )
    evaluate_model(
        model_name="xgboost",
        target="Hardness",
        dataset_root=ROOT / "resource" / "datasets" / "srsd" / "1_aging_csv",
        output_dir=base_output,
        representative_fold=3,
        figure_stem="xgboost_hardness_fold3_rebuilt",
    )
    evaluate_model(
        model_name="xgboost",
        target="Hardness",
        dataset_root=ROOT / "resource" / "datasets" / "srsd_v3_ln" / "1_aging_csv",
        output_dir=base_output,
        representative_fold=3,
        figure_stem="xgboost_hardness_fold3_ln_v3_rebuilt",
        artifact_stem="xgboost_hardness_ln_v3",
    )


if __name__ == "__main__":
    main()
