from __future__ import annotations

import argparse

from .io_utils import fingerprint_path, sha256_file, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Write the resolved fixed-control manifest for one GRPO branch")
    parser.add_argument("--mode", choices=["outcome", "rubric"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--train-parquet", required=True)
    parser.add_argument("--val-parquet", required=True)
    parser.add_argument("--format-gate", required=True)
    parser.add_argument("--reward-gate", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--train-batch-size", type=int, default=8)
    parser.add_argument("--rollout-n", type=int, default=4)
    parser.add_argument("--actor-lr", type=float, default=1e-6)
    parser.add_argument("--ppo-epochs", type=int, default=1)
    parser.add_argument("--shuffle", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--kl-coef", type=float, default=0.01)
    parser.add_argument("--entropy-coeff", type=float, default=0.01)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    experiment = f"rstp_{args.mode}_grpo"
    manifest = {
        "data": {
            "train_sha256": sha256_file(args.train_parquet),
            "val_sha256": sha256_file(args.val_parquet),
            "seed": args.seed,
            "train_batch_size": args.train_batch_size,
            "max_prompt_length": 512,
            "max_response_length": 48,
            "shuffle": args.shuffle,
        },
        "model": {
            "fingerprint": fingerprint_path(args.model),
            "lora_rank": 8,
            "lora_alpha": 16,
            "exclude_modules": ".*visual.*",
        },
        "rollout": {"n": args.rollout_n, "temperature": 0.8, "top_p": 0.95, "seed": args.seed},
        "optimizer": {
            "lr": args.actor_lr,
            "ppo_epochs": args.ppo_epochs,
            "kl_coef": args.kl_coef,
            "entropy_coeff": args.entropy_coeff,
            "steps": args.steps,
        },
        "gates": {
            "format_sha256": sha256_file(args.format_gate),
            "reward_sha256": sha256_file(args.reward_gate),
        },
        "custom_reward_function": {
            "name": "compute_outcome_scores" if args.mode == "outcome" else "compute_rubric_scores"
        },
        "trainer": {
            "experiment_name": experiment,
            "default_local_dir": f"{args.output_root}/checkpoints/{experiment}",
            "rollout_data_dir": f"{args.output_root}/rollouts/{experiment}",
            "validation_data_dir": f"{args.output_root}/validation/{experiment}",
        },
    }
    write_json(args.output, manifest)


if __name__ == "__main__":
    main()
