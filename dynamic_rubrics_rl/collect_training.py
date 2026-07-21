from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from .io_utils import write_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate parseable reward components from VERL rollout JSONL files")
    parser.add_argument("--rollout-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    by_step: dict[int, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    files = sorted(Path(args.rollout_dir).rglob("*.jsonl"))
    for file_path in files:
        for line in file_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            step = int(row.get("step", 0))
            for key, value in row.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    by_step[step][key].append(float(value))
    rows: list[dict[str, Any]] = []
    for step in sorted(by_step):
        result: dict[str, Any] = {"step": step}
        for key, values in sorted(by_step[step].items()):
            result[f"{key}_mean"] = statistics.fmean(values)
        rows.append(result)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if rows:
        fields = sorted({key for row in rows for key in row}, key=lambda key: (key != "step", key))
        with (output / "training_components.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    write_json(output / "training_components.json", {"files": [str(path) for path in files], "steps": rows})


if __name__ == "__main__":
    main()
