from __future__ import annotations

import argparse
import json
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "resource" / "datasets" / "external_silicone_aging"


def load_xlsx_df(z: zipfile.ZipFile, name: str) -> pd.DataFrame:
    with zipfile.ZipFile(z.open(name)) as xz:
        ss: list[str] = []
        if "xl/sharedStrings.xml" in xz.namelist():
            root = ET.fromstring(xz.read("xl/sharedStrings.xml"))
            for si in root:
                ss.append("".join(t.text or "" for t in si.iter() if t.tag.endswith("}t")))
        sheet = sorted([n for n in xz.namelist() if n.startswith("xl/worksheets/sheet")])[0]
        root = ET.fromstring(xz.read(sheet))
        ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        rows = []
        for r in root.findall(".//s:row", ns):
            vals = []
            for c in r.findall("s:c", ns):
                t = c.attrib.get("t")
                if t == "inlineStr":
                    vals.append("".join(x.text or "" for x in c.iter() if x.tag.endswith("}t")))
                else:
                    v = c.find("s:v", ns)
                    if v is None:
                        vals.append(None)
                    elif t == "s":
                        vals.append(ss[int(v.text)])
                    else:
                        vals.append(v.text)
            rows.append(vals)
    df = pd.DataFrame(rows[1:], columns=rows[0])
    for col in df.columns:
        try:
            df[col] = pd.to_numeric(df[col])
        except Exception:
            pass
    return df


def main():
    parser = argparse.ArgumentParser(
        description="Build curated B0 silicone-rubber aging dataset from the PhyAge-EMR archive."
    )
    parser.add_argument(
        "--zip-path",
        type=Path,
        required=True,
        help="Path to downloaded PhyAge-EMR repository zip containing data/*.xlsx.",
    )
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.zip_path) as z:
        ox = load_xlsx_df(z, "data/Layer_Resolved_Oxidation.xlsx")
        cf = load_xlsx_df(z, "data/Compression_Force_History.xlsx")
        lt = load_xlsx_df(z, "data/Lifetime_Labels.xlsx")

    b0 = ox[ox["formulation_id"] == "B0"].copy()
    agg = (
        b0.groupby(["specimen_id", "T_degC", "compression_percent", "aging_time_h"], as_index=False)
        .agg(
            CI_surface=("carbonyl_index", lambda s: float(s.iloc[0])),
            CI_core=("carbonyl_index", lambda s: float(s.iloc[len(s) // 2])),
            XLD_surface=("crosslink_density_1e-4_mol_per_cm3", lambda s: float(s.iloc[0])),
            XLD_core=("crosslink_density_1e-4_mol_per_cm3", lambda s: float(s.iloc[len(s) // 2])),
        )
    )
    merged = pd.merge(
        agg,
        cf[["specimen_id", "aging_time_h", "contact_force_kN", "F_over_F0"]],
        on=["specimen_id", "aging_time_h"],
        how="inner",
    )
    merged = pd.merge(
        merged,
        lt[["specimen_id", "condition_id", "RH_percent", "salt_fog_h_per_cycle"]],
        on="specimen_id",
        how="left",
    )
    cols = [
        "specimen_id",
        "condition_id",
        "T_degC",
        "RH_percent",
        "salt_fog_h_per_cycle",
        "compression_percent",
        "aging_time_h",
        "CI_surface",
        "CI_core",
        "XLD_surface",
        "XLD_core",
        "F_over_F0",
    ]
    merged = merged[cols].sort_values(["T_degC", "specimen_id", "aging_time_h"]).reset_index(drop=True)
    out_csv = OUT_DIR / "silicone_aging_b0.csv"
    merged.to_csv(out_csv, index=False)

    meta = {
        "dataset_name": "Silicone Rubber Multi-Field Thermo-Oxidative Aging (PhyAge-EMR Baseline B0 Cohort)",
        "source_repository": "https://github.com/a18907052542-lang/PhyAge-EMR",
        "n_rows": int(len(merged)),
        "n_unique_specimens": int(merged["specimen_id"].nunique()),
        "temperatures_C": sorted(int(x) for x in merged["T_degC"].unique()),
        "feature_columns": [
            "CI_surface",
            "CI_core",
            "XLD_surface",
            "XLD_core",
            "T_degC",
            "RH_percent",
            "salt_fog_h_per_cycle",
            "compression_percent",
        ],
        "target_column": "F_over_F0",
        "target_description": "Normalized mechanical contact-force retention (F / F0, dimensionless)",
    }
    (OUT_DIR / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (OUT_DIR / "README.md").write_text(
        "# External Validation Dataset: Silicone Rubber Multi-Field Aging (PhyAge-EMR B0)\n\n"
        "- Source: Open academic dataset `PhyAge-EMR` (`https://github.com/a18907052542-lang/PhyAge-EMR`).\n"
        "- Material: Silver-coated aluminum filled silicone rubber gaskets (baseline formulation B0, 48 specimens x 5 checkpoints = 240 records across 70, 90, 110, 130 C).\n"
        "- Descriptors: Surface and core carbonyl indices (`CI_surface`, `CI_core`), surface and core crosslink densities (`XLD_surface`, `XLD_core`), temperature (`T_degC`), relative humidity (`RH_percent`), salt-fog duration (`salt_fog_h_per_cycle`), and compression strain (`compression_percent`).\n"
        "- Target: Normalized mechanical contact-force retention (`F_over_F0`).\n",
        encoding="utf-8",
    )
    print(f"Saved external dataset: {out_csv} ({len(merged)} rows, {merged['specimen_id'].nunique()} specimens)")


if __name__ == "__main__":
    main()
