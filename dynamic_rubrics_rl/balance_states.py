"""Build a deterministic accept/reject-balanced RL state Parquet."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Sequence

from .io_utils import sha256_file, to_builtin, write_json


def build_class_conditioned_rows(
    rows: Sequence[dict[str, Any]],
    *,
    batch_size: int,
    seed: int = 42,
    steps: int | None = None,
) -> list[dict[str, Any]]:
    """Arrange rows so every complete batch has equal accept/reject states.

    Rows are not duplicated. If ``steps`` is supplied, only the required prefix
    is emitted; otherwise all possible complete balanced batches are emitted.
    """
    if batch_size <= 0 or batch_size % 2:
        raise ValueError("batch_size must be a positive even number")
    if steps is not None and steps <= 0:
        raise ValueError("steps must be positive when supplied")

    accept = [to_builtin(row) for row in rows if bool(row["extra_info"]["should_accept"])]
    reject = [to_builtin(row) for row in rows if not bool(row["extra_info"]["should_accept"])]
    rng = random.Random(seed)
    rng.shuffle(accept)
    rng.shuffle(reject)

    pairs_per_batch = batch_size // 2
    max_batches = min(len(accept), len(reject)) // pairs_per_batch
    if steps is not None and steps > max_batches:
        raise ValueError(
            f"need {steps} balanced batches but only {max_batches} are available "
            f"from accept={len(accept)}, reject={len(reject)}"
        )
    batch_count = steps if steps is not None else max_batches

    output: list[dict[str, Any]] = []
    for batch_index in range(batch_count):
        start = batch_index * pairs_per_batch
        batch = accept[start : start + pairs_per_batch] + reject[start : start + pairs_per_batch]
        rng.shuffle(batch)
        output.extend(batch)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Source state Parquet")
    parser.add_argument("--output", required=True, help="Balanced state Parquet")
    parser.add_argument("--metadata", required=True, help="Output metadata JSON")
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import pandas as pd

    source = Path(args.input)
    rows = [to_builtin(row) for row in pd.read_parquet(source).to_dict(orient="records")]
    balanced = build_class_conditioned_rows(
        rows, batch_size=args.batch_size, seed=args.seed, steps=args.steps
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(balanced).to_parquet(output, index=False)
    counts = {
        "rows": len(balanced),
        "accept": sum(bool(row["extra_info"]["should_accept"]) for row in balanced),
        "reject": sum(not bool(row["extra_info"]["should_accept"]) for row in balanced),
    }
    write_json(
        args.metadata,
        {
            "source": str(source.resolve()),
            "source_sha256": sha256_file(source),
            "output": str(output.resolve()),
            "output_sha256": sha256_file(output),
            "batch_size": args.batch_size,
            "steps": args.steps,
            "seed": args.seed,
            "counts": counts,
        },
    )
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
