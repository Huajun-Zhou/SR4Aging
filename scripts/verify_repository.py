from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "paper_artifacts" / "data" / "repository_checks.json"


def count_rows(path: Path):
    with path.open("r", encoding="utf-8", newline="") as handle:
        return sum(1 for _ in csv.reader(handle)) - 1


def count_nonempty_lines(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def summarize_split_dir(path: Path):
    summary = {}
    for file_path in sorted(path.glob("*.txt")):
        summary[file_path.name] = count_nonempty_lines(file_path)
    return summary


def main():
    raw_csv = ROOT / "resource" / "datasets" / "srsd" / "polymer_aging_data.csv"
    split_manifest = ROOT / "paper_artifacts" / "data" / "split_manifest.csv"
    payload = {
        "raw_rows": count_rows(raw_csv),
        "manifest_exists": split_manifest.exists(),
        "canonical_splits": {
            split: summarize_split_dir(ROOT / "resource" / "datasets" / "srsd" / "1_aging" / split)
            for split in ["train", "val", "test"]
        },
        "derived_packages": {
            "srsd_xld_inv": (ROOT / "resource" / "datasets" / "srsd_xld_inv" / "polymer_aging_data.csv").exists(),
            "srsd_v3_ln": (ROOT / "resource" / "datasets" / "srsd_v3_ln" / "polymer_aging_data.csv").exists(),
        },
        "paper_artifacts": {
            "metrics_table": (ROOT / "paper_artifacts" / "reported_metrics.csv").exists(),
            "diagnostic_report": (ROOT / "paper_artifacts" / "llm" / "diagnostic_report_hardness.json").exists(),
        },
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote repository checks to {OUTPUT}")


if __name__ == "__main__":
    main()
