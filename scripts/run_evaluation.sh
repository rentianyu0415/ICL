#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
DATASET_ROOT=${DATASET_ROOT:?Set DATASET_ROOT to the extracted RSTPReid directory}
RETRIEVER_CONFIG=${RETRIEVER_CONFIG:?Set RETRIEVER_CONFIG to the ICL RDE configs.yaml}
RETRIEVER_CHECKPOINT=${RETRIEVER_CHECKPOINT:?Set RETRIEVER_CHECKPOINT to the ICL RDE best.pth}
POLICY_MODEL=${POLICY_MODEL:?Set POLICY_MODEL to the common merged Qwen2-VL checkpoint}
POLICY_NAME=${POLICY_NAME:-structured_policy}
OUTPUT_DIR=${OUTPUT_DIR:-${ROOT}/outputs/evaluation/${POLICY_NAME}}
LORA_ARGS=()
if [[ -n "${POLICY_LORA:-}" ]]; then
  LORA_ARGS=(--policy-lora "${POLICY_LORA}")
fi

export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"
python3 -m dynamic_rubrics_rl.evaluate \
  --dataset-root "${DATASET_ROOT}" \
  --attribute-cache "${ROOT}/artifacts/attribute_cache.json" \
  --retriever-config "${RETRIEVER_CONFIG}" \
  --retriever-checkpoint "${RETRIEVER_CHECKPOINT}" \
  --policy-model "${POLICY_MODEL}" \
  --output-dir "${OUTPUT_DIR}" \
  "${LORA_ARGS[@]}" \
  "$@"
