# Dataset Guide

## Canonical release

- `srsd/polymer_aging_data.csv`: raw table used in the manuscript.
- `srsd/1_aging/`: released split files in tab-delimited text format.
- `srsd/1_aging_csv/`: csv-formatted copies for DSO/uDSR.

Each split file contains 11 input features followed by one target column. The target is always the last column.

## Derived releases

- `srsd_xld_inv/`: same package with `XLD` replaced by `1 / XLD`.
- `srsd_v3_ln/`: same package with `v3` replaced by `ln(v3)`.

These correspond to the descriptor-transfer ablations discussed in the manuscript.

## Variable mapping

| Raw column | Paper symbol | Meaning |
| --- | --- | --- |
| `w1` | `omega1` | surface IR 2914 cm^-1 |
| `w2` | `omega2` | surface IR 2840 cm^-1 |
| `w3` | `omega3` | surface IR 964 cm^-1 |
| `w4` | `omega4` | surface IR 1736 cm^-1 |
| `v1` | `nu1` | cross-section IR 2914 cm^-1 |
| `v2` | `nu2` | cross-section IR 2840 cm^-1 |
| `v3` | `nu3` | cross-section IR 964 cm^-1 |
| `v4` | `nu4` | cross-section IR 1736 cm^-1 |
| `XLD` | `XLD` | crosslink density |
| `LC_antioxidant` | `LCa` | antioxidant content |
| `LC_plasticizer` | `LCp` | plasticizer content |
| `Fe` | `Fe` | normalized elongation at fracture |
| `Hardness` | `Hardness` | Shore hardness |

## Split naming

- `Fe_fold_k.txt`: split files for the `Fe` target.
- `Hardness_fold_k.txt`: split files for the `Hardness` target.
- each fold contains `train`, `val`, and `test` subsets.
