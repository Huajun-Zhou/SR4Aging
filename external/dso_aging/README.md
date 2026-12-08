# DSO and uDSR wrappers for polymer aging

This directory contains the released runner scripts and configuration files used to launch DSO and uDSR on the polymer-aging split datasets.

## Expected external dependency

Install `dso` from the upstream `deep-symbolic-optimization` repository in an active environment before using these wrappers.

## Run all folds for one target

```bash
TARGET=Hardness bash run_dso.sh
TARGET=Hardness bash run_udsr.sh
```

## Run a subset of folds

```bash
TARGET=Fe FOLDS=1,3,5 bash run_dso.sh
TARGET=Fe FOLDS=1,3,5 bash run_udsr.sh
```

## Environment variables

- `TARGET`: `Hardness` or `Fe`
- `FOLDS`: comma-separated fold ids, default `1,2,3,4,5`
- `DATASET_ROOT`: defaults to `../../resource/datasets/srsd/1_aging_csv/train`

## Notes

- log files are written to `external/dso_aging/logs/`
- configs under `configs/dsr/` are for DSO
- configs under `configs/udsr/` are for uDSR
