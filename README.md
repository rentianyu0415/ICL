# Dynamic Rubrics RL for ICL

Research code for structured, multimodal interaction in **ICL (Human-centered Interactive Learning)**. The project adds a Qwen2-VL policy on top of the frozen ICL-RDE retriever. For each retrieved candidate, the policy returns a constrained JSON action: whether to accept the candidate and which visual attributes should be fed back into the query.

The central idea is to make interactive retrieval feedback explicit and trainable:

```text
query + retrieved candidates
            |
            v
      Qwen2-VL policy
            |
   accept/reject + attributes
            |
            v
  attribute-augmented query -> frozen ICL-RDE retriever
```

GRPO compares two training signals: an outcome-only reward based on retrieval results, and a dynamic-rubric reward that also evaluates the decision and attribute selection. This repository contains the implementation and reproducibility tooling for that comparison. The current release is intended for method inspection and further research; the available runs do not support a claim of consistent performance improvement.

## Repository Layout

```text
dynamic_rubrics_rl/     Core package: states, actions, rewards, training and evaluation
scripts/                End-to-end shell entry points
tests/                  CPU-friendly unit tests
pyproject.toml          Installation and optional dependency groups
```

Datasets, base models, external ICL/RDE and RuscaRL code, and generated outputs are intentionally kept outside the Git repository.

## Installation

Python 3.10 or newer is required.

```bash
pip install -e '.[retrieval,test]'
# Required only for Continued-SFT or GRPO training:
pip install -e '.[training]'
```

The full pipeline expects the following external resources:

- RSTPReid images and annotations, plus the ICL RDA annotation archive;
- a Qwen2-VL-7B-Instruct checkpoint with the official ICL adapter merged;
- the official ICL-RDE code, `configs.yaml`, and a matching `best.pth` retriever checkpoint;
- a local RuscaRL/VERL checkout for GRPO training.

## Quick Start

Prepare the dataset and deterministic attribute cache:

```bash
python -m dynamic_rubrics_rl.prepare_data \
  --rstp-zip /path/to/RSTPReid.zip \
  --rda-zip /path/to/RDA_data.zip
```

Build training and validation states:

```bash
python -m dynamic_rubrics_rl.build_states \
  --dataset-root data/RSTPReid \
  --attribute-cache artifacts/attribute_cache.json \
  --icl-repo /path/to/ICL/2025-CVPR-ICL \
  --retriever-config /path/to/configs.yaml \
  --retriever-checkpoint /path/to/best.pth
```

Run the format and reward gates before training:

```bash
MODEL_PATH=/path/to/merged_icl_model bash scripts/run_gates.sh
```

Run either controlled GRPO branch:

```bash
MODEL_PATH=/path/to/merged_icl_model \
RUSCARL_ROOT=/path/to/RuscaRL-main \
bash scripts/run_grpo.sh outcome

MODEL_PATH=/path/to/merged_icl_model \
RUSCARL_ROOT=/path/to/RuscaRL-main \
bash scripts/run_grpo.sh rubric
```

For evaluation, set `POLICY_LORA` to an adapter directory when evaluating a trained policy:

```bash
DATASET_ROOT=data/RSTPReid \
RETRIEVER_CONFIG=/path/to/configs.yaml \
RETRIEVER_CHECKPOINT=/path/to/best.pth \
POLICY_MODEL=/path/to/merged_icl_model \
POLICY_LORA=/path/to/adapter \
POLICY_NAME=rubric \
bash scripts/run_evaluation.sh
```

Run the lightweight test suite with:

```bash
PYTHONPATH=. python -m unittest discover -s tests -v
bash -n scripts/*.sh
```

## Release Adapters

The [v0.1.0 release](https://github.com/rentianyu0415/ICL/releases/tag/v0.1.0) provides three PEFT adapter archives:

- `continued-sft-adapter.tar.gz`: Continued-SFT initialization adapter;
- `outcome-grpo-adapter-experimental.tar.gz`: outcome-only GRPO adapter;
- `rubric-grpo-adapter-experimental.tar.gz`: dynamic-rubric GRPO adapter.

The archives contain adapters only. They require the corresponding merged ICL/Qwen2-VL base model and do not include the dataset or ICL-RDE retriever checkpoint.

## License

The original source code in this repository is released under the [Apache License 2.0](LICENSE).

This license applies only to the original code contained in this repository. External ICL/RDE and RuscaRL code, datasets, base or pretrained models, and released adapter weights remain subject to their respective upstream licenses and usage terms.
