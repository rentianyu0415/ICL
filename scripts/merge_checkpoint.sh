#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
BASE_MODEL=${BASE_MODEL:?Set BASE_MODEL to Qwen2-VL-7B-Instruct or the merged ICL checkpoint}
ADAPTER=${ADAPTER:?Set ADAPTER to the ICL or Continued-SFT adapter directory}
OUTPUT=${OUTPUT:?Set OUTPUT to the merged checkpoint directory}

export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"
python3 -m dynamic_rubrics_rl.merge_lora \
  --base-model "${BASE_MODEL}" \
  --adapter "${ADAPTER}" \
  --output "${OUTPUT}"
