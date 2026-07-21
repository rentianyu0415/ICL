from __future__ import annotations

import argparse
import json
from pathlib import Path

from .io_utils import fingerprint_path, read_json, sha256_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Require current, passing format and reward gates before GRPO")
    parser.add_argument("--format-gate", required=True)
    parser.add_argument("--reward-gate", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--lora")
    parser.add_argument("--train-parquet", required=True)
    parser.add_argument("--val-parquet", required=True)
    parser.add_argument("--rollout-n", type=int, default=4)
    args = parser.parse_args()
    expected_model = fingerprint_path(args.model)
    expected_lora = fingerprint_path(args.lora) if args.lora else None
    checks = []
    for name, path, states in (
        ("format", args.format_gate, args.train_parquet),
        ("reward", args.reward_gate, args.val_parquet),
    ):
        result = read_json(path)
        bindings = result.get("bindings", {})
        passed = bool(result.get("passed"))
        current = (
            bindings.get("model_fingerprint") == expected_model
            and bindings.get("lora_fingerprint") == expected_lora
            and bindings.get("states_sha256") == sha256_file(states)
        )
        if name == "reward":
            current = current and bindings.get("reward_implementation_sha256") == sha256_file(
                Path(__file__).with_name("rewards.py")
            )
            current = current and int(bindings.get("exploration_samples_per_state", 0)) >= args.rollout_n
        checks.append({"gate": name, "passed": passed, "bindings_current": current})
    report = {"passed": all(item["passed"] and item["bindings_current"] for item in checks), "checks": checks}
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
