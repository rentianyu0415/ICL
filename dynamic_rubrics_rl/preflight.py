from __future__ import annotations

import argparse
import importlib
import json
import shutil
import subprocess
from pathlib import Path

from .io_utils import write_json


REQUIRED_MODULES = (
    "torch",
    "torchvision",
    "transformers",
    "datasets",
    "peft",
    "vllm",
    "ray",
    "pandas",
    "pyarrow",
    "qwen_vl_utils",
    "verl",
    "easydict",
    "ftfy",
    "PIL",
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Check the A800 environment and required experiment assets")
    parser.add_argument("--model", required=True)
    parser.add_argument("--retriever-config", required=True)
    parser.add_argument("--retriever-checkpoint", required=True)
    parser.add_argument("--train-parquet", default="artifacts/states/train.parquet")
    parser.add_argument("--val-parquet", default="artifacts/states/val.parquet")
    parser.add_argument("--output", default="outputs/preflight.json")
    args = parser.parse_args()
    modules = {}
    for name in REQUIRED_MODULES:
        try:
            module = importlib.import_module(name)
            modules[name] = {"available": True, "version": getattr(module, "__version__", "unknown")}
        except Exception as exc:
            modules[name] = {"available": False, "error": f"{type(exc).__name__}: {exc}"}
    gpu = {"available": False}
    if shutil.which("nvidia-smi"):
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            text=True,
            capture_output=True,
        )
        gpu = {"available": result.returncode == 0, "output": result.stdout.strip(), "error": result.stderr.strip()}
    paths = {
        name: {"path": str(Path(value).resolve()), "exists": Path(value).exists()}
        for name, value in {
            "model": args.model,
            "retriever_config": args.retriever_config,
            "retriever_checkpoint": args.retriever_checkpoint,
            "train_parquet": args.train_parquet,
            "val_parquet": args.val_parquet,
        }.items()
    }
    passed = gpu["available"] and all(item["available"] for item in modules.values()) and all(item["exists"] for item in paths.values())
    report = {"passed": passed, "gpu": gpu, "modules": modules, "paths": paths}
    write_json(args.output, report)
    print(json.dumps(report, indent=2))
    if not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
