from __future__ import annotations

import csv
import json
import math
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "resource" / "datasets" / "srsd" / "polymer_aging_data.csv"
SPLIT_MANIFEST = ROOT / "paper_artifacts" / "data" / "split_manifest.csv"
OUT_STATS = ROOT / "paper_artifacts" / "data" / "dataset_statistics.csv"
OUT_AUDIT = ROOT / "paper_artifacts" / "data" / "dataset_audit.json"

VARIABLES = [
    ("w1", "omega1", "input", "relative intensity", "Surface IR 2914 cm^-1 (C-H stretch)"),
    ("w2", "omega2", "input", "relative intensity", "Surface IR 2840 cm^-1 (C-H stretch)"),
    ("w3", "omega3", "input", "relative intensity", "Surface IR 964 cm^-1 (cis-1,4 C=C)"),
    ("w4", "omega4", "input", "relative intensity", "Surface IR 1736 cm^-1 (carbonyl C=O)"),
    ("v1", "nu1", "input", "relative intensity", "Cross-section IR 2914 cm^-1 (C-H stretch)"),
    ("v2", "nu2", "input", "relative intensity", "Cross-section IR 2840 cm^-1 (C-H stretch)"),
    ("v3", "nu3", "input", "relative intensity", "Cross-section IR 964 cm^-1 (cis-1,4 C=C)"),
    ("v4", "nu4", "input", "relative intensity", "Cross-section IR 1736 cm^-1 (carbonyl C=O)"),
    ("XLD", "XLD", "input", "mol/L", "Crosslink density (low-field NMR)"),
    ("LC_antioxidant", "LCa", "input", "mg/g", "Residual antioxidant content (LC)"),
    ("LC_plasticizer", "LCp", "input", "mg/g", "Plasticizer content (LC)"),
    ("Fe", "Fe", "target", "dimensionless (normalized to unaged control)", "Normalized elongation at break (epsilon_b / epsilon_b,0)"),
    ("Hardness", "Shore A hardness", "target", "Shore A (HA)", "Shore A hardness"),
]


def parse_condition_group(sample_id: str) -> dict[str, str]:
    if sample_id == "0":
        return {"temperature_C": "unaged", "strain_pct": "0%", "days": "0", "series": "control"}
    parts = sample_id.split("-")
    if len(parts) == 2:
        temp, day = parts
        return {"temperature_C": temp, "strain_pct": "0%", "days": day.rstrip("d"), "series": f"{temp}C_0pct"}
    if len(parts) == 3:
        temp, strain, day = parts
        return {"temperature_C": temp, "strain_pct": strain, "days": day.rstrip("d"), "series": f"{temp}C_{strain}"}
    return {"temperature_C": "unknown", "strain_pct": "unknown", "days": "unknown", "series": "unknown"}


def main():
    with RAW_CSV.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    stats_rows = []
    zero_details = {}
    for col, symbol, role, unit, desc in VARIABLES:
        values = [float(r[col]) for r in rows]
        n = len(values)
        mean_v = sum(values) / n
        std_v = math.sqrt(sum((x - mean_v) ** 2 for x in values) / (n - 1))
        sorted_v = sorted(values)
        median_v = sorted_v[n // 2] if n % 2 == 1 else 0.5 * (sorted_v[n // 2 - 1] + sorted_v[n // 2])
        zero_samples = [r["sample"] for r in rows if float(r[col]) == 0.0]
        if zero_samples:
            zero_details[col] = {"count": len(zero_samples), "samples": zero_samples}
        stats_rows.append(
            {
                "column": col,
                "paper_symbol": symbol,
                "role": role,
                "unit": unit,
                "preprocessing": "raw (unstandardized)" if role == "input" else ("normalized to unaged control sample 0" if col == "Fe" else "raw Shore A"),
                "min": f"{min(values):.5f}",
                "median": f"{median_v:.5f}",
                "max": f"{max(values):.5f}",
                "mean": f"{mean_v:.5f}",
                "std_sample": f"{std_v:.5f}",
                "zero_count": len(zero_samples),
                "description": desc,
            }
        )

    OUT_STATS.parent.mkdir(parents=True, exist_ok=True)
    with OUT_STATS.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(stats_rows[0].keys()))
        writer.writeheader()
        writer.writerows(stats_rows)

    series_counts = Counter()
    temp_counts = Counter()
    strain_counts = Counter()
    day_counts = Counter()
    for r in rows:
        meta = parse_condition_group(r["sample"])
        series_counts[meta["series"]] += 1
        temp_counts[meta["temperature_C"]] += 1
        strain_counts[meta["strain_pct"]] += 1
        day_counts[meta["days"]] += 1

    control_rows = [r for r in rows if r["sample"] == "0"]
    audit = {
        "n_samples": len(rows),
        "control_sample": {
            "sample": control_rows[0]["sample"],
            "Fe": float(control_rows[0]["Fe"]),
            "Hardness": float(control_rows[0]["Hardness"]),
            "XLD": float(control_rows[0]["XLD"]),
        } if control_rows else None,
        "fe_normalization": {
            "formula": "Fe = epsilon_b / epsilon_b,0",
            "reference_sample": "0 (unaged control, Fe = 1.000)",
            "min": min(float(r["Fe"]) for r in rows),
            "max": max(float(r["Fe"]) for r in rows),
        },
        "condition_distribution": {
            "by_series": dict(sorted(series_counts.items())),
            "by_temperature_C": dict(sorted(temp_counts.items())),
            "by_strain_pct": dict(sorted(strain_counts.items())),
            "by_days": dict(sorted(day_counts.items(), key=lambda kv: int(kv[0]) if kv[0].isdigit() else 999)),
        },
        "exact_zero_entries": zero_details,
    }
    OUT_AUDIT.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_STATS} and {OUT_AUDIT}")


if __name__ == "__main__":
    main()
