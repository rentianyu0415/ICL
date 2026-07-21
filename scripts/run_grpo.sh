#!/usr/bin/env bash
set -euo pipefail

MODE=${1:?Usage: run_grpo.sh outcome|rubric}
if [[ "${MODE}" != "outcome" && "${MODE}" != "rubric" ]]; then
  echo "MODE must be outcome or rubric" >&2
  exit 2
fi
shift

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
RUSCARL_ROOT=${RUSCARL_ROOT:?Set RUSCARL_ROOT to the local RuscaRL/VERL checkout}
MODEL_PATH=${MODEL_PATH:?Set MODEL_PATH to the common merged Qwen2-VL checkpoint}
TRAIN_PARQUET=${TRAIN_PARQUET:-${ROOT}/artifacts/states/train.parquet}
VAL_PARQUET=${VAL_PARQUET:-${ROOT}/artifacts/states/val.parquet}
OUTPUT_ROOT=${OUTPUT_ROOT:-${ROOT}/outputs}
SEED=${SEED:-42}
TOTAL_STEPS=${TOTAL_STEPS:-80}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-8}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-${TRAIN_BATCH_SIZE}}
ROLLOUT_N=${ROLLOUT_N:-4}
ACTOR_LR=${ACTOR_LR:-1e-6}
PPO_EPOCHS=${PPO_EPOCHS:-1}
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.70}
DATA_SHUFFLE=${DATA_SHUFFLE:-False}
KL_LOSS_COEF=${KL_LOSS_COEF:-0.01}
ENTROPY_COEFF=${ENTROPY_COEFF:-0.01}
FORMAT_GATE=${FORMAT_GATE:-${ROOT}/outputs/gates/format_gate.json}
REWARD_GATE=${REWARD_GATE:-${ROOT}/outputs/gates/reward_gate.json}

if [[ "${MODE}" == "outcome" ]]; then
  REWARD_FUNCTION=compute_outcome_scores
else
  REWARD_FUNCTION=compute_rubric_scores
fi

EXPERIMENT_NAME=rstp_${MODE}_grpo
MANIFEST_DIR=${OUTPUT_ROOT}/manifests
export PYTHONPATH="${ROOT}:${RUSCARL_ROOT}:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export DYNAMIC_RUBRICS_SEED="${SEED}"
export PYTHONHASHSEED="${SEED}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8

python3 -m dynamic_rubrics_rl.check_gates \
  --format-gate "${FORMAT_GATE}" \
  --reward-gate "${REWARD_GATE}" \
  --model "${MODEL_PATH}" \
  --train-parquet "${TRAIN_PARQUET}" \
  --val-parquet "${VAL_PARQUET}" \
  --rollout-n "${ROLLOUT_N}"

mkdir -p "${MANIFEST_DIR}"
python3 -m dynamic_rubrics_rl.run_manifest \
  --mode "${MODE}" \
  --model "${MODEL_PATH}" \
  --train-parquet "${TRAIN_PARQUET}" \
  --val-parquet "${VAL_PARQUET}" \
  --format-gate "${FORMAT_GATE}" \
  --reward-gate "${REWARD_GATE}" \
  --seed "${SEED}" \
  --steps "${TOTAL_STEPS}" \
  --train-batch-size "${TRAIN_BATCH_SIZE}" \
  --rollout-n "${ROLLOUT_N}" \
  --actor-lr "${ACTOR_LR}" \
  --ppo-epochs "${PPO_EPOCHS}" \
  $( [[ "${DATA_SHUFFLE}" == "True" ]] && printf '%s' '--shuffle' || printf '%s' '--no-shuffle' ) \
  --kl-coef "${KL_LOSS_COEF}" \
  --entropy-coeff "${ENTROPY_COEFF}" \
  --output-root "${OUTPUT_ROOT}" \
  --output "${MANIFEST_DIR}/${EXPERIMENT_NAME}.json"

cd "${RUSCARL_ROOT}"
python3 -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  algorithm.use_kl_in_reward=False \
  "data.train_files='${TRAIN_PARQUET}'" \
  "data.val_files='${VAL_PARQUET}'" \
  data.train_batch_size="${TRAIN_BATCH_SIZE}" \
  data.max_prompt_length=512 \
  data.max_response_length=48 \
  data.filter_overlong_prompts=False \
  data.truncation=error \
  data.image_key=images \
  data.shuffle="${DATA_SHUFFLE}" \
  +data.seed="${SEED}" \
  "custom_reward_function.path='${ROOT}/reward_entrypoints.py'" \
  custom_reward_function.name="${REWARD_FUNCTION}" \
  reward_model.reward_manager=batch \
  "actor_rollout_ref.model.path='${MODEL_PATH}'" \
  actor_rollout_ref.model.external_lib=dynamic_rubrics_rl.seed_init \
  actor_rollout_ref.model.lora_rank=8 \
  actor_rollout_ref.model.lora_alpha=16 \
  actor_rollout_ref.model.target_modules=all-linear \
  actor_rollout_ref.model.exclude_modules='.*visual.*' \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.optim.lr="${ACTOR_LR}" \
  actor_rollout_ref.actor.optim.warmup_style=constant \
  actor_rollout_ref.actor.ppo_mini_batch_size="${PPO_MINI_BATCH_SIZE}" \
  actor_rollout_ref.actor.ppo_epochs="${PPO_EPOCHS}" \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.kl_loss_coef="${KL_LOSS_COEF}" \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.actor.entropy_coeff="${ENTROPY_COEFF}" \
  actor_rollout_ref.actor.fsdp_config.param_offload=False \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.load_format=safetensors \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
  actor_rollout_ref.rollout.gpu_memory_utilization="${GPU_MEMORY_UTILIZATION}" \
  actor_rollout_ref.rollout.n="${ROLLOUT_N}" \
  actor_rollout_ref.rollout.temperature=0.8 \
  actor_rollout_ref.rollout.top_p=0.95 \
  actor_rollout_ref.rollout.max_num_batched_tokens=4096 \
  actor_rollout_ref.rollout.max_num_seqs=32 \
  actor_rollout_ref.rollout.enable_chunked_prefill=False \
  actor_rollout_ref.rollout.free_cache_engine=True \
  +actor_rollout_ref.rollout.seed="${SEED}" \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
  actor_rollout_ref.ref.fsdp_config.param_offload=True \
  trainer.critic_warmup=0 \
  trainer.logger=['console','tensorboard'] \
  trainer.project_name=dynamic_rubrics_rl \
  trainer.experiment_name="${EXPERIMENT_NAME}" \
  trainer.n_gpus_per_node=1 \
  trainer.nnodes=1 \
  trainer.total_epochs=1 \
  trainer.total_training_steps="${TOTAL_STEPS}" \
  trainer.save_freq=80 \
  trainer.test_freq=10 \
  "trainer.default_local_dir='${OUTPUT_ROOT}/checkpoints/${EXPERIMENT_NAME}'" \
  "trainer.rollout_data_dir='${OUTPUT_ROOT}/rollouts/${EXPERIMENT_NAME}'" \
  "trainer.validation_data_dir='${OUTPUT_ROOT}/validation/${EXPERIMENT_NAME}'" \
  "$@"

python3 -m dynamic_rubrics_rl.collect_training \
  --rollout-dir "${OUTPUT_ROOT}/rollouts/${EXPERIMENT_NAME}" \
  --output-dir "${OUTPUT_ROOT}/summaries/${EXPERIMENT_NAME}"
