#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export OUTPUT_ROOT=${OUTPUT_ROOT:-${ROOT}/outputs/sanity}
export TOTAL_STEPS=1
MODEL_PATH=${MODEL_PATH:?Set MODEL_PATH to the common merged Qwen2-VL checkpoint}
INITIALIZATION_REPORT=${OUTPUT_ROOT}/initialization.json
MEMORY_LOG=${OUTPUT_ROOT}/gpu_memory.csv
mkdir -p "${OUTPUT_ROOT}"

MONITOR_PID=""
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 1 >"${MEMORY_LOG}" 2>/dev/null &
  MONITOR_PID=$!
  trap 'if [[ -n "${MONITOR_PID}" ]]; then kill "${MONITOR_PID}" 2>/dev/null || true; fi' EXIT
fi

export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"
python3 -m dynamic_rubrics_rl.initialization_check \
  --model "${MODEL_PATH}" \
  --seed "${SEED:-42}" \
  --output "${INITIALIZATION_REPORT}"

"${ROOT}/scripts/run_grpo.sh" rubric \
  trainer.save_freq=1 \
  trainer.test_freq=1 \
  "$@"

if [[ -n "${MONITOR_PID}" ]]; then
  kill "${MONITOR_PID}" 2>/dev/null || true
  wait "${MONITOR_PID}" 2>/dev/null || true
  MONITOR_PID=""
fi

python3 -m dynamic_rubrics_rl.sanity_report \
  --initialization "${INITIALIZATION_REPORT}" \
  --checkpoint-dir "${OUTPUT_ROOT}/checkpoints/rstp_rubric_grpo" \
  --rollout-dir "${OUTPUT_ROOT}/rollouts/rstp_rubric_grpo" \
  --validation-dir "${OUTPUT_ROOT}/validation/rstp_rubric_grpo" \
  --memory-log "${MEMORY_LOG}" \
  --output "${OUTPUT_ROOT}/sanity_report.json"
