from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .io_utils import sha256_file, write_json


IGNORED_KEYS = {
    "custom_reward_function.name",
    "trainer.experiment_name",
    "trainer.default_local_dir",
    "trainer.rollout_data_dir",
    "trainer.validation_data_dir",
}


def _flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(value, dict):
        output: dict[str, Any] = {}
        for key, child in value.items():
            path = f"{prefix}.{key}" if prefix else key
            output.update(_flatten(child, path))
        return output
    return {prefix: value}


def compare_configs(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    lhs, rhs = _flatten(left), _flatten(right)
    keys = sorted(set(lhs) | set(rhs))
    differences = {key: {"outcome": lhs.get(key), "rubric": rhs.get(key)} for key in keys if lhs.get(key) != rhs.get(key)}
    unexpected = {key: value for key, value in differences.items() if key not in IGNORED_KEYS}
    return {"differences": differences, "unexpected_differences": unexpected, "passed": not unexpected}


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify that Outcome and Rubric runs differ only in reward/output fields")
    parser.add_argument("--outcome-config", required=True)
    parser.add_argument("--rubric-config", required=True)
    parser.add_argument("--train-parquet", required=True)
    parser.add_argument("--common-model-marker", required=True)
    parser.add_argument("--output", default="outputs/run_equivalence.json")
    args = parser.parse_args()
    def load_config(path: str) -> dict[str, Any]:
        config_path = Path(path)
        with config_path.open("r", encoding="utf-8") as handle:
            if config_path.suffix in {".yaml", ".yml"}:
                try:
                    import yaml
                except ImportError as exc:
                    raise RuntimeError("PyYAML is required to compare Hydra YAML configs") from exc
                return yaml.safe_load(handle)
            return json.load(handle)

    outcome = load_config(args.outcome_config)
    rubric = load_config(args.rubric_config)
    result = compare_configs(outcome, rubric)
    result["train_parquet_sha256"] = sha256_file(args.train_parquet)
    result["common_model_marker_sha256"] = sha256_file(args.common_model_marker)
    write_json(args.output, result)
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
