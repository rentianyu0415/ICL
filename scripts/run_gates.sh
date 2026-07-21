#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
MODEL_PATH=${MODEL_PATH:?Set MODEL_PATH to the common merged policy checkpoint}
TRAIN_PARQUET=${TRAIN_PARQUET:-${ROOT}/artifacts/states/train.parquet}
VAL_PARQUET=${VAL_PARQUET:-${ROOT}/artifacts/states/val.parquet}
OUTPUT_DIR=${OUTPUT_DIR:-${ROOT}/outputs/gates}
LORA_ARGS=()
if [[ -n "${LORA_PATH:-}" ]]; then
  LORA_ARGS=(--lora "${LORA_PATH}")
fi

export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"
python3 -m dynamic_rubrics_rl.gates format \
  --states "${TRAIN_PARQUET}" \
  --model "${MODEL_PATH}" \
  --output-dir "${OUTPUT_DIR}" \
  "${LORA_ARGS[@]}"

python3 -m dynamic_rubrics_rl.gates reward \
  --states "${VAL_PARQUET}" \
  --model "${MODEL_PATH}" \
  --output-dir "${OUTPUT_DIR}" \
  "${LORA_ARGS[@]}"
