#!/usr/bin/env bash
set -euo pipefail

mkdir -p ./logs

TARGET="${TARGET:-Hardness}"
DATASET_ROOT="${DATASET_ROOT:-../../resource/datasets/srsd/1_aging_csv/train}"
FOLDS="${FOLDS:-1,2,3,4,5}"

IFS=',' read -r -a fold_array <<< "${FOLDS}"

for fold in "${fold_array[@]}"; do
  filepath="${DATASET_ROOT}/${TARGET}_fold_${fold}.txt.csv"
  filename=$(basename "${filepath}")
  if [ ! -f "${filepath}" ]; then
    echo "missing dataset: ${filepath}" >&2
    exit 1
  fi
  for i in {1..5}; do
    python -m dso.run "./configs/dsr/config_wo_const${i}.json" --b "${filepath}" --seed "${i}" > "./logs/${TARGET}_fold_${fold}_config_wo_const${i}.log" 2>&1 &
    python -m dso.run "./configs/dsr/config_w_const${i}.json" --b "${filepath}" --seed "${i}" > "./logs/${TARGET}_fold_${fold}_config_w_const${i}.log" 2>&1
    echo "completed ${filename} with config pair ${i}"
  done
done

wait
