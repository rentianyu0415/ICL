#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
OUTPUT_ROOT=${OUTPUT_ROOT:-${ROOT}/outputs}
TRAIN_PARQUET=${TRAIN_PARQUET:-${ROOT}/artifacts/states/train.parquet}
MODEL_MARKER=${MODEL_MARKER:?Set MODEL_MARKER to a common-model config or safetensors index file}

export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"
python3 -m dynamic_rubrics_rl.verify_runs \
  --outcome-config "${OUTPUT_ROOT}/manifests/rstp_outcome_grpo.json" \
  --rubric-config "${OUTPUT_ROOT}/manifests/rstp_rubric_grpo.json" \
  --train-parquet "${TRAIN_PARQUET}" \
  --common-model-marker "${MODEL_MARKER}" \
  --output "${OUTPUT_ROOT}/run_equivalence.json"
