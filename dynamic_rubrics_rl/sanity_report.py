from __future__ import annotations

import argparse
import json
from pathlib import Path

from .io_utils import read_json, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate machine-readable outputs from the one-step GRPO sanity run")
    parser.add_argument("--initialization", required=True)
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--rollout-dir", required=True)
    parser.add_argument("--validation-dir", required=True)
    parser.add_argument("--memory-log")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    initialization = read_json(args.initialization)
    checkpoint_files = [str(path) for path in Path(args.checkpoint_dir).rglob("*") if path.is_file()]
    rollout_files = [str(path) for path in Path(args.rollout_dir).rglob("*.jsonl") if path.is_file()]
    validation_files = [str(path) for path in Path(args.validation_dir).rglob("*.jsonl") if path.is_file()]
    memory_values = []
    if args.memory_log and Path(args.memory_log).exists():
        for line in Path(args.memory_log).read_text(encoding="utf-8", errors="ignore").splitlines():
            token = line.strip().split()[0] if line.strip() else ""
            if token.isdigit():
                memory_values.append(int(token))
    report = {
        "passed": bool(initialization.get("passed")) and bool(checkpoint_files) and bool(rollout_files) and bool(validation_files),
        "initialization": initialization,
        "checkpoint_files": checkpoint_files,
        "rollout_files": rollout_files,
        "validation_files": validation_files,
        "peak_gpu_memory_mib": max(memory_values) if memory_values else None,
    }
    write_json(args.output, report)
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
