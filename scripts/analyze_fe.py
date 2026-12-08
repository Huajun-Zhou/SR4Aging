from __future__ import annotations

from pathlib import Path

from paper_analysis_common import ROOT, evaluate_model


def main():
    base_output = ROOT / "paper_artifacts" / "baselines"
    evaluate_model(
        model_name="mlr",
        target="Fe",
        dataset_root=ROOT / "resource" / "datasets" / "srsd" / "1_aging_csv",
        output_dir=base_output,
        representative_fold=3,
        figure_stem="mlr_fe_fold3",
    )
    evaluate_model(
        model_name="xgboost",
        target="Fe",
        dataset_root=ROOT / "resource" / "datasets" / "srsd" / "1_aging_csv",
        output_dir=base_output,
        representative_fold=3,
        figure_stem="xgboost_fe_fold3_rebuilt",
    )
    evaluate_model(
        model_name="xgboost",
        target="Fe",
        dataset_root=ROOT / "resource" / "datasets" / "srsd_xld_inv" / "1_aging_csv",
        output_dir=base_output,
        representative_fold=3,
        figure_stem="xgboost_fe_fold3_xld_inv_rebuilt",
        artifact_stem="xgboost_fe_xld_inv",
    )


if __name__ == "__main__":
    main()
