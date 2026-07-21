#!/usr/bin/env python3
"""Audit Rubric-vs-Outcome group signal and attribute headroom."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

from dynamic_rubrics_rl.rewards import normalized_rank_change, score_action


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _zscores(values: list[float]) -> list[float]:
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    if variance == 0.0:
        return [0.0] * len(values)
    std = math.sqrt(variance)
    return [(value - mean) / std for value in values]


def _accepted_subsets(rows: list[dict[str, Any]], output_key: str) -> set[tuple[str, ...]]:
    subsets: set[tuple[str, ...]] = set()
    for row in rows:
        try:
            action = json.loads(str(row[output_key]).strip())
        except (json.JSONDecodeError, TypeError):
            continue
        attributes = action.get("attributes")
        if action.get("decision") == "accept" and isinstance(attributes, list):
            subsets.add(tuple(sorted(str(attribute) for attribute in attributes)))
    return subsets


def audit_gate(path: Path, tolerance: float) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in _read_jsonl(path):
        groups[str(row["state_id"])].append(row)

    pair_count = 0
    same_order_count = 0
    nonzero_groups = 0
    same_advantage_groups = 0
    diverse_attribute_groups = 0
    for rows in groups.values():
        outcome = [score_action(row["solution"], row["extra_info"], "outcome").score for row in rows]
        rubric = [score_action(row["solution"], row["extra_info"], "rubric").score for row in rows]
        for left in range(len(rows)):
            for right in range(left + 1, len(rows)):
                outcome_order = (outcome[left] > outcome[right]) - (outcome[left] < outcome[right])
                rubric_order = (rubric[left] > rubric[right]) - (rubric[left] < rubric[right])
                pair_count += 1
                same_order_count += outcome_order == rubric_order

        if max(outcome) - min(outcome) > tolerance and max(rubric) - min(rubric) > tolerance:
            nonzero_groups += 1
            outcome_z = _zscores(outcome)
            rubric_z = _zscores(rubric)
            max_difference = max(abs(left - right) for left, right in zip(outcome_z, rubric_z))
            same_advantage_groups += max_difference <= tolerance
        diverse_attribute_groups += len(_accepted_subsets(rows, "solution")) >= 2

    return {
        "source": str(path),
        "samples": sum(len(rows) for rows in groups.values()),
        "groups": len(groups),
        "sampled_action_pairs": pair_count,
        "same_pairwise_order": same_order_count,
        "nonzero_groups": nonzero_groups,
        "same_normalized_advantage_groups": same_advantage_groups,
        "accepted_attribute_subset_diverse_groups": diverse_attribute_groups,
        "normalization": "population z-score within each state group",
        "pair_ties": "tie is an explicit third ordering class",
        "tolerance": tolerance,
    }


def audit_validation(output_root: Path) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for mode in ("outcome", "rubric"):
        result[mode] = {}
        for step in (0, 10, 20):
            path = output_root / f"calibrated_pilot_v1/validation/rstp_{mode}_grpo/{step}.jsonl"
            rows = _read_jsonl(path)
            result[mode][str(step)] = {
                name: sum(float(row[name]) for row in rows) / len(rows)
                for name in ("score", "ret", "anchor", "attr", "format", "eff")
            }
    return result


def audit_training_diversity(output_root: Path) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for mode in ("outcome", "rubric"):
        directory = output_root / f"calibrated_pilot_v1/rollouts/rstp_{mode}_grpo"
        total_groups = 0
        diverse_groups = 0
        for path in sorted(directory.glob("*.jsonl"), key=lambda item: int(item.stem)):
            groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for row in _read_jsonl(path):
                groups[str(row["input"])].append(row)
            total_groups += len(groups)
            diverse_groups += sum(len(_accepted_subsets(rows, "output")) >= 2 for rows in groups.values())
        result[mode] = {
            "groups": total_groups,
            "accepted_attribute_subset_diverse_groups": diverse_groups,
        }
    return result


def audit_headroom(states_path: Path) -> dict[str, Any]:
    rows = pd.read_parquet(states_path).to_dict(orient="records")
    positive_count = 0
    any_improvement = 0
    rank_variation = 0
    exact_optimal_target = 0
    oracle_gains: list[float] = []
    max_jaccards: list[float] = []
    for row in rows:
        extra = row["extra_info"]
        if not bool(extra["should_accept"]):
            continue
        positive_count += 1
        lookup = list(extra["reward_lookup"])
        nonempty = [item for item in lookup if len(item["attributes"]) > 0]
        gains = [
            normalized_rank_change(
                int(extra["rank_before"]), int(item["rank_after"]), int(extra["gallery_size"])
            )
            for item in nonempty
        ]
        best_gain = max(gains) if gains else 0.0
        best_sets = [
            set(item["attributes"].tolist() if hasattr(item["attributes"], "tolist") else item["attributes"])
            for item, gain in zip(nonempty, gains)
            if abs(gain - best_gain) <= 1e-12
        ]
        target = {item["category"] for item in extra["dynamic_rubrics"]}
        max_jaccard = max(
            (len(target & candidate) / len(target | candidate) if target | candidate else 1.0)
            for candidate in best_sets
        )
        any_improvement += any(gain > 0.0 for gain in gains)
        rank_variation += len({int(item["rank_after"]) for item in lookup}) >= 2
        exact_optimal_target += any(target == candidate for candidate in best_sets)
        oracle_gains.append(best_gain)
        max_jaccards.append(max_jaccard)

    return {
        "source": str(states_path),
        "positive_states": positive_count,
        "states_with_improving_subset": any_improvement,
        "states_with_improving_subset_rate": any_improvement / positive_count,
        "mean_oracle_normalized_rank_gain": sum(oracle_gains) / positive_count,
        "states_with_rank_variation": rank_variation,
        "states_with_rank_variation_rate": rank_variation / positive_count,
        "mean_best_target_to_optimal_jaccard": sum(max_jaccards) / positive_count,
        "states_where_target_is_retrieval_optimal": exact_optimal_target,
        "states_where_target_is_retrieval_optimal_rate": exact_optimal_target / positive_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root", type=Path, default=Path("outputs")
    )
    parser.add_argument(
        "--val-states",
        type=Path,
        default=Path("artifacts/states/val.parquet"),
    )
    parser.add_argument("--tolerance", type=float, default=1e-9)
    args = parser.parse_args()
    report = {
        "gate_signal": audit_gate(
            args.output_root / "calibrated_gates/reward_generations.jsonl", args.tolerance
        ),
        "validation_components": audit_validation(args.output_root),
        "training_attribute_diversity": audit_training_diversity(args.output_root),
        "attribute_headroom": audit_headroom(args.val_states),
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
