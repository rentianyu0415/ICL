from __future__ import annotations

import argparse
import json
import statistics
from itertools import combinations
from pathlib import Path
from typing import Any, Sequence

from .actions import parse_action
from .constants import DEFAULT_REWARD_WEIGHTS, EXPLORATION_THRESHOLDS, FORMAT_THRESHOLDS
from .io_utils import fingerprint_path, sha256_file, to_builtin, write_json, write_jsonl
from .metrics import spearman_correlation
from .policy import VLLMPolicy
from .rewards import score_action


def analyze_format(outputs: Sequence[str], extras: Sequence[dict[str, Any]]) -> dict[str, Any]:
    parsed = [parse_action(output, extra.get("allowed_attributes", [])) for output, extra in zip(outputs, extras)]
    independent = []
    for output, extra in zip(outputs, extras):
        try:
            payload = json.loads(output.strip())
            json_valid = isinstance(payload, dict)
        except (json.JSONDecodeError, AttributeError):
            payload = {}
            json_valid = False
        decision_valid = json_valid and payload.get("decision") in {"accept", "reject"}
        attributes = payload.get("attributes") if json_valid else None
        allowed = set(extra.get("allowed_attributes", []))
        attribute_valid = (
            isinstance(attributes, list)
            and all(isinstance(item, str) for item in attributes)
            and len(attributes) <= 3
            and len(set(attributes)) == len(attributes)
            and set(attributes).issubset(allowed)
            and not (payload.get("decision") == "reject" and attributes)
        )
        independent.append((json_valid, decision_valid, attribute_valid))
    count = len(parsed) or 1
    rates = {
        "json_valid_rate": sum(item[0] for item in independent) / count,
        "decision_valid_rate": sum(item[1] for item in independent) / count,
        "attribute_valid_rate": sum(item[2] for item in independent) / count,
        "schema_valid_rate": sum(item.schema_valid for item in parsed) / count,
    }
    rates["passed"] = all(rates[name] >= threshold for name, threshold in FORMAT_THRESHOLDS.items())
    rates["thresholds"] = FORMAT_THRESHOLDS
    rates["samples"] = len(parsed)
    return rates


def _variance(values: Sequence[float]) -> float:
    return statistics.pvariance(values) if len(values) > 1 else 0.0


def analyze_decision_semantics(extras: Sequence[dict[str, Any]], mode: str = "rubric") -> dict[str, Any]:
    margins = []
    violations = []
    seen = set()
    for extra in extras:
        state_id = str(extra.get("state_id", len(seen)))
        if state_id in seen:
            continue
        seen.add(state_id)
        allowed = tuple(extra.get("allowed_attributes", []))
        reject = score_action('{"decision":"reject","attributes":[]}', extra, mode).score
        accept_scores = []
        for size in range(min(3, len(allowed)) + 1):
            for selected in combinations(allowed, size):
                solution = json.dumps({"decision": "accept", "attributes": selected})
                accept_scores.append(score_action(solution, extra, mode).score)
        best_accept = max(accept_scores)
        should_accept = bool(extra["should_accept"])
        margin = best_accept - reject if should_accept else reject - best_accept
        margins.append(margin)
        if margin <= 0:
            violations.append(
                {
                    "state_id": state_id,
                    "should_accept": should_accept,
                    "best_accept_score": best_accept,
                    "reject_score": reject,
                }
            )
    return {
        "states": len(margins),
        "minimum_correct_decision_margin": min(margins) if margins else 0.0,
        "decision_semantic_violations": violations[:20],
        "decision_semantics_passed": bool(margins) and not violations,
    }


def analyze_exploration(
    outputs: Sequence[str], extras: Sequence[dict[str, Any]], mode: str = "rubric"
) -> dict[str, Any]:
    groups: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for output, extra in zip(outputs, extras):
        groups.setdefault(str(extra["state_id"]), []).append((output, extra))

    decision_diverse = 0
    reward_nonzero_variance = 0
    negative_groups = 0
    negative_with_reject = 0
    positive_groups = 0
    positive_with_reject = 0
    positive_decision_diverse = 0
    negative_decision_diverse = 0
    group_sizes = []
    for samples in groups.values():
        group_sizes.append(len(samples))
        decisions = set()
        scores = []
        for output, extra in samples:
            component = score_action(output, extra, mode)
            scores.append(component.score)
            parsed = parse_action(output, extra.get("allowed_attributes", []))
            decisions.add(parsed.action.decision if parsed.action else "invalid")
        is_diverse = len(decisions) > 1
        decision_diverse += is_diverse
        reward_nonzero_variance += _variance(scores) > 0
        if bool(samples[0][1]["should_accept"]):
            positive_groups += 1
            positive_with_reject += "reject" in decisions
            positive_decision_diverse += is_diverse
        else:
            negative_groups += 1
            negative_with_reject += "reject" in decisions
            negative_decision_diverse += is_diverse

    count = len(groups) or 1
    result = {
        "exploration_groups": len(groups),
        "samples_per_group_min": min(group_sizes) if group_sizes else 0,
        "samples_per_group_max": max(group_sizes) if group_sizes else 0,
        "decision_diverse_group_rate": decision_diverse / count,
        "reward_nonzero_variance_group_rate": reward_nonzero_variance / count,
        "negative_reject_coverage_rate": negative_with_reject / max(negative_groups, 1),
        "positive_decision_diverse_group_rate": positive_decision_diverse / max(positive_groups, 1),
        "negative_decision_diverse_group_rate": negative_decision_diverse / max(negative_groups, 1),
        "positive_reject_coverage_rate": positive_with_reject / max(positive_groups, 1),
        "exploration_thresholds": EXPLORATION_THRESHOLDS,
    }
    result["exploration_passed"] = all(
        result[name] >= threshold for name, threshold in EXPLORATION_THRESHOLDS.items()
    )
    return result


def analyze_reward(outputs: Sequence[str], extras: Sequence[dict[str, Any]]) -> dict[str, Any]:
    components = [score_action(output, extra, "rubric") for output, extra in zip(outputs, extras)]
    rubric_scores = [item.score for item in components]
    retrieval_gains = [item.ret for item in components]
    rho = spearman_correlation(rubric_scores, retrieval_gains)
    order = sorted(range(len(rubric_scores)), key=rubric_scores.__getitem__)
    quartile = max(1, len(order) // 4)
    low = statistics.fmean(retrieval_gains[index] for index in order[:quartile])
    high = statistics.fmean(retrieval_gains[index] for index in order[-quartile:])
    weights = DEFAULT_REWARD_WEIGHTS["rubric"]
    contribution_variance = {
        name: _variance([weights[name] * getattr(item, name) for item in components]) for name in weights
    }
    format_dominates = contribution_variance["format"] >= max(
        value for name, value in contribution_variance.items() if name != "format"
    ) and contribution_variance["format"] > 0
    result = {
        "samples": len(components),
        "spearman": rho,
        "low_quartile_mean_retrieval_gain": low,
        "high_quartile_mean_retrieval_gain": high,
        "weighted_component_variance": contribution_variance,
        "format_dominates": format_dominates,
    }
    result.update(analyze_decision_semantics(extras))
    result.update(analyze_exploration(outputs, extras))
    result["passed"] = (
        rho > 0
        and high > low
        and not format_dominates
        and result["decision_semantics_passed"]
        and result["exploration_passed"]
    )
    return result


def _read_rows(path: str, limit: int) -> list[dict[str, Any]]:
    try:
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError("pandas and pyarrow are required to read state Parquet files") from exc
    frame = pd.read_parquet(path).head(limit)
    return [to_builtin(row) for row in frame.to_dict(orient="records")]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the format or reward gate before GRPO")
    parser.add_argument("gate", choices=["format", "reward"])
    parser.add_argument("--states", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--lora")
    parser.add_argument("--output-dir", default="outputs/gates")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.55)
    parser.add_argument("--reward-samples-per-state", type=int, default=8)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    limit = 100 if args.gate == "format" else 300
    n = 1 if args.gate == "format" else args.reward_samples_per_state
    temperature = 0.0 if args.gate == "format" else 0.8
    rows = _read_rows(args.states, limit)
    policy = VLLMPolicy(
        args.model,
        lora_path=args.lora,
        gpu_memory_utilization=args.gpu_memory_utilization,
        seed=args.seed,
    )
    generations = policy.generate(
        [row["prompt"] for row in rows],
        [row["images"][0] for row in rows],
        n=n,
        temperature=temperature,
    )
    flat_outputs: list[str] = []
    flat_extras: list[dict[str, Any]] = []
    generation_rows = []
    for row, samples in zip(rows, generations):
        for sample_index, output in enumerate(samples):
            extra = row["extra_info"]
            flat_outputs.append(output)
            flat_extras.append(extra)
            generation_rows.append(
                {"state_id": extra["state_id"], "sample": sample_index, "solution": output, "extra_info": extra}
            )
    result = analyze_format(flat_outputs, flat_extras) if args.gate == "format" else analyze_reward(flat_outputs, flat_extras)
    result["bindings"] = {
        "model_fingerprint": fingerprint_path(args.model),
        "lora_fingerprint": fingerprint_path(args.lora) if args.lora else None,
        "states_sha256": sha256_file(args.states),
    }
    if args.gate == "reward":
        result["bindings"]["reward_implementation_sha256"] = sha256_file(Path(__file__).with_name("rewards.py"))
        result["bindings"]["exploration_samples_per_state"] = n
    output_dir = Path(args.output_dir)
    write_jsonl(output_dir / f"{args.gate}_generations.jsonl", generation_rows)
    write_json(output_dir / f"{args.gate}_gate.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
