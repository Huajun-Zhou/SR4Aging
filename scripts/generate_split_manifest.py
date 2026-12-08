from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RAW_DATA = ROOT / "resource" / "datasets" / "srsd" / "polymer_aging_data.csv"
SPLIT_ROOT = ROOT / "resource" / "datasets" / "srsd" / "1_aging"
OUTPUT = ROOT / "paper_artifacts" / "data" / "split_manifest.csv"

FEATURE_COLUMNS = [
    "w1",
    "w2",
    "w3",
    "w4",
    "v1",
    "v2",
    "v3",
    "v4",
    "XLD",
    "LC_antioxidant",
    "LC_plasticizer",
]


def load_raw_rows():
    with RAW_DATA.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    lookup = {}
    for row in rows:
        feature_key = tuple(round(float(row[column]), 8) for column in FEATURE_COLUMNS)
        lookup.setdefault(feature_key, []).append(row)
    return lookup


def parse_split_file(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            parts = [float(value) for value in line.split("\t")]
            rows.append(parts)
    return rows


def resolve_samples(raw_lookup, rows, target_name):
    resolved = []
    target_index = {"Fe": "Fe", "Hardness": "Hardness"}[target_name]
    seen = Counter()
    for row in rows:
        feature_key = tuple(round(value, 8) for value in row[:-1])
        candidates = raw_lookup.get(feature_key, [])
        match = None
        for candidate in candidates:
            sample_name = candidate["sample"]
            if round(float(candidate[target_index]), 8) == round(row[-1], 8) and seen[sample_name] == 0:
                match = candidate
                break
        if match is None:
            raise ValueError(f"Could not resolve row for target {target_name}: {row}")
        seen[match["sample"]] += 1
        resolved.append(match["sample"])
    return resolved


def main():
    raw_lookup = load_raw_rows()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["target", "fold", "split", "sample"])
        for split in ["train", "val", "test"]:
            split_dir = SPLIT_ROOT / split
            for file_path in sorted(split_dir.glob("*.txt")):
                target_name = file_path.name.split("_fold_")[0]
                fold = file_path.stem.split("_fold_")[1]
                samples = resolve_samples(raw_lookup, parse_split_file(file_path), target_name)
                for sample in samples:
                    writer.writerow([target_name, fold, split, sample])
    print(f"Wrote split manifest to {OUTPUT}")


if __name__ == "__main__":
    main()
