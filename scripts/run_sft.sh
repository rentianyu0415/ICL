#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
MODEL_PATH=${MODEL_PATH:?Set MODEL_PATH to the merged official ICL model}
TRAIN_PARQUET=${TRAIN_PARQUET:-${ROOT}/artifacts/states/train.parquet}
VAL_PARQUET=${VAL_PARQUET:-${ROOT}/artifacts/states/val.parquet}
OUTPUT_DIR=${OUTPUT_DIR:-${ROOT}/outputs/continued_sft}

export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"
python3 -m dynamic_rubrics_rl.train_sft \
  --model "${MODEL_PATH}" \
  --train-parquet "${TRAIN_PARQUET}" \
  --val-parquet "${VAL_PARQUET}" \
  --output "${OUTPUT_DIR}" \
  --learning-rate 2e-5 \
  --epochs 1 \
  --batch-size 1 \
  --gradient-accumulation 8 \
  "$@"
