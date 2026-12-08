from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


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

PAPER_SYMBOLS = {
    "w1": "omega1",
    "w2": "omega2",
    "w3": "omega3",
    "w4": "omega4",
    "v1": "nu1",
    "v2": "nu2",
    "v3": "nu3",
    "v4": "nu4",
    "XLD": "XLD",
    "LC_antioxidant": "LCa",
    "LC_plasticizer": "LCp",
}


def load_raw_dataset(root: Path) -> pd.DataFrame:
    return pd.read_csv(root / "polymer_aging_data.csv")


def load_split_matrix(dataset_root: Path, target: str, fold: int, split: str) -> np.ndarray:
    path = dataset_root / split / f"{target}_fold_{fold}.txt.csv"
    return np.atleast_2d(np.loadtxt(path, delimiter=","))


def build_split_summary(dataset_root: Path, target: str, fold: int) -> dict:
    summary = {}
    for split in ["train", "val", "test"]:
        matrix = load_split_matrix(dataset_root, target, fold, split)
        summary[split] = {
            "rows": int(matrix.shape[0]),
            "columns": int(matrix.shape[1]),
        }
    return summary


def observed_feature_ranges(raw_df: pd.DataFrame) -> dict[str, dict[str, float]]:
    payload = {}
    for column in FEATURE_COLUMNS:
        values = raw_df[column].astype(float)
        payload[column] = {
            "min": float(values.min()),
            "max": float(values.max()),
            "mean": float(values.mean()),
        }
    return payload
