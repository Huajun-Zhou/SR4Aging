from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "paper_artifacts"


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    formulas = [
        {
            "equation_id": "Eq. (6)",
            "target": "Hardness",
            "expression": "H = 33.94 + 12.63*XLD + 0.192/v3 - 127.35*w4 + 1180.94*w4^2",
            "status": "machine_readable",
            "source": "paper_artifacts/llm/diagnostic_report_hardness.json",
            "notes": "Representative hardness law reported in the manuscript and preserved in the released diagnostic artifact.",
        },
        {
            "equation_id": "Eq. (10)",
            "target": "Fe",
            "expression": "Fe = 0.157 + (2.44 - 0.35*w4 + 16.33*w4^2)/XLD - 1.15*w2",
            "status": "machine_readable",
            "source": "Manuscript Eq. (10); paper_artifacts/llm/fe_formula_report.json",
            "notes": "Representative fracture-elongation law reported in the manuscript and verified against fold-3 parity outputs.",
        },
    ]
    write_csv(ARTIFACTS / "final_formulas.csv", list(formulas[0].keys()), formulas)

    tables = [
        {
            "table_id": "Table 2",
            "file_path": "paper_artifacts/data/data_dictionary.csv",
            "description": "Variable mapping for the aging dataset.",
        },
        {
            "table_id": "Table 4",
            "file_path": "paper_artifacts/reported_metrics.csv",
            "description": "Comparative performance table transcribed from the manuscript.",
        },
        {
            "table_id": "Split Manifest",
            "file_path": "paper_artifacts/data/split_manifest.csv",
            "description": "Sample-level mapping from released raw rows to each fold and split.",
        },
    ]
    write_csv(ARTIFACTS / "table_inventory.csv", list(tables[0].keys()), tables)

    manifest = {
        "files": {
            "reported_metrics": "paper_artifacts/reported_metrics.csv",
            "data_dictionary": "paper_artifacts/data/data_dictionary.csv",
            "split_manifest": "paper_artifacts/data/split_manifest.csv",
            "repository_checks": "paper_artifacts/data/repository_checks.json",
            "figure_inventory": "paper_artifacts/figure_inventory.csv",
            "table_inventory": "paper_artifacts/table_inventory.csv",
            "final_formulas": "paper_artifacts/final_formulas.csv",
            "llm_diagnostic": "paper_artifacts/llm/diagnostic_report_hardness.json",
            "framework_readme": "paper_artifacts/framework/README.md",
            "framework_config": "configs/llm_sr/aging_framework.json"
        }
    }
    (ARTIFACTS / "release_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Paper artifact inventories exported.")


if __name__ == "__main__":
    main()
