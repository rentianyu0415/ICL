#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
DATASET_ROOT=${DATASET_ROOT:?Set DATASET_ROOT to the extracted RSTPReid directory}
RETRIEVER_CONFIG=${RETRIEVER_CONFIG:?Set RETRIEVER_CONFIG to the ICL RDE configs.yaml}
RETRIEVER_CHECKPOINT=${RETRIEVER_CHECKPOINT:?Set RETRIEVER_CHECKPOINT to the ICL RDE best.pth}
POLICY_MODEL=${POLICY_MODEL:?Set POLICY_MODEL to the merged official ICL Qwen2-VL model}

export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"
python3 -m dynamic_rubrics_rl.official_icl \
  --dataset-root "${DATASET_ROOT}" \
  --retriever-config "${RETRIEVER_CONFIG}" \
  --retriever-checkpoint "${RETRIEVER_CHECKPOINT}" \
  --policy-model "${POLICY_MODEL}" \
  --output-dir "${ROOT}/outputs/official_icl_thi" \
  "$@"
