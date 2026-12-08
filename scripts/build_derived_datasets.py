from __future__ import annotations

import csv
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CANONICAL_ROOT = ROOT / "resource" / "datasets" / "srsd"

FEATURE_INDEX = {
    "v3": 6,
    "XLD": 8,
}


def load_tabular(path: Path, delimiter: str):
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            rows.append([float(part) for part in line.split(delimiter)])
    return rows


def write_tabular(path: Path, rows, delimiter: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        for row in rows:
            handle.write(delimiter.join(str(value) for value in row) + "\n")


def transform_xld_inv(row):
    new_row = list(row)
    new_row[FEATURE_INDEX["XLD"]] = 1.0 / new_row[FEATURE_INDEX["XLD"]]
    return new_row


def transform_v3_ln(row):
    new_row = list(row)
    new_row[FEATURE_INDEX["v3"]] = math.log(new_row[FEATURE_INDEX["v3"]])
    return new_row


def build_variant(raw_csv: Path, output_root: Path, transform_name: str, transform_fn):
    output_root.mkdir(parents=True, exist_ok=True)
    with raw_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames
        rows = list(reader)

    transformed_rows = []
    for row in rows:
        row = dict(row)
        if transform_name == "xld_inv":
            row["XLD"] = str(1.0 / float(row["XLD"]))
        elif transform_name == "v3_ln":
            row["v3"] = str(math.log(float(row["v3"])))
        transformed_rows.append(row)

    with (output_root / "polymer_aging_data.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(transformed_rows)

    for relative_dir in [Path("1_aging"), Path("1_aging_csv")]:
        source_dir = CANONICAL_ROOT / relative_dir
        for split in ["train", "val", "test"]:
            split_dir = source_dir / split
            if not split_dir.exists():
                continue
            for file_path in sorted(split_dir.iterdir()):
                if not file_path.is_file():
                    continue
                delimiter = "," if file_path.suffix == ".csv" else "\t"
                rows = load_tabular(file_path, delimiter)
                transformed = [transform_fn(row) for row in rows]
                output_path = output_root / relative_dir / split / file_path.name
                write_tabular(output_path, transformed, delimiter)


def main():
    raw_csv = CANONICAL_ROOT / "polymer_aging_data.csv"
    build_variant(raw_csv, ROOT / "resource" / "datasets" / "srsd_xld_inv", "xld_inv", transform_xld_inv)
    build_variant(raw_csv, ROOT / "resource" / "datasets" / "srsd_v3_ln", "v3_ln", transform_v3_ln)
    print("Derived datasets rebuilt successfully.")


if __name__ == "__main__":
    main()
