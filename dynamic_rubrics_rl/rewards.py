from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Iterable, Mapping, Sequence

from .actions import Action, ActionParseResult, parse_action
from .constants import DEFAULT_REWARD_WEIGHTS


@dataclass(frozen=True)
class RewardComponents:
    score: float
    ret: float
    anchor: float
    attr: float
    format: float
    eff: float
    json_valid: bool
    decision_valid: bool
    attributes_valid: bool
    schema_valid: bool
    decision_correct: bool

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["acc"] = self.decision_correct
        return result


def normalized_rank_change(rank_before: int, rank_after: int, gallery_size: int) -> float:
    if gallery_size <= 0 or not (1 <= rank_before <= gallery_size) or not (1 <= rank_after <= gallery_size):
        raise ValueError("ranks must be within the gallery")
    return (rank_before - rank_after) / max(rank_before, rank_after)


def anchor_reward(decision: str, should_accept: bool) -> float:
    return 1.0 if (decision == "accept") == should_accept else -1.0


def decision_reward(decision: str, should_accept: bool, extra_info: Mapping[str, Any]) -> float:
    weight = float(extra_info.get("decision_weight", 1.0))
    if weight <= 0:
        raise ValueError("decision_weight must be positive")
    return weight * anchor_reward(decision, should_accept)


def _lookup_key(attributes: Iterable[str]) -> str:
    return "|".join(sorted(attributes))


def _lookup_table(extra_info: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    rows = extra_info.get("reward_lookup", [])
    return {_lookup_key(row.get("attributes", [])): row for row in rows}


def retrieval_reward(action: Action, extra_info: Mapping[str, Any]) -> float:
    if action.decision == "reject":
        return 0.0
    if not bool(extra_info["should_accept"]):
        return -1.0
    table = _lookup_table(extra_info)
    row = table.get(_lookup_key(action.attributes))
    if row is None:
        return -1.0
    return normalized_rank_change(
        int(extra_info["rank_before"]),
        int(row["rank_after"]),
        int(extra_info["gallery_size"]),
    )


def attribute_reward(action: Action, rubrics: Sequence[Mapping[str, Any]], should_accept: bool) -> float:
    if action.decision == "reject":
        return 0.0
    if not should_accept:
        return -1.0
    targets = {str(item["category"]): float(item.get("weight", 1.0)) for item in rubrics}
    selected = set(action.attributes)
    if not targets:
        return 1.0 if not selected else 0.0
    if not selected:
        return -1.0
    target_weight = sum(targets.values()) or 1.0
    true_weight = sum(weight for category, weight in targets.items() if category in selected)
    precision = true_weight / max(sum(targets.get(category, 1.0) for category in selected), 1e-12)
    recall = true_weight / target_weight
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return 2.0 * f1 - 1.0


def efficiency_reward(action: Action, extra_info: Mapping[str, Any], epsilon: float = 0.02) -> float:
    rubrics = extra_info.get("dynamic_rubrics", [])
    if action.decision == "reject":
        return 1.0 if not bool(extra_info["should_accept"]) and not action.attributes else -1.0
    if not bool(extra_info["should_accept"]):
        return -1.0
    if not action.attributes:
        return 1.0 if len(rubrics) == 0 else -1.0
    full = retrieval_reward(action, extra_info)
    redundant = 0
    for attribute in action.attributes:
        reduced = Action("accept", tuple(item for item in action.attributes if item != attribute))
        marginal = full - retrieval_reward(reduced, extra_info)
        if marginal <= epsilon:
            redundant += 1
    return max(-1.0, min(1.0, 1.0 - 2.0 * redundant / len(action.attributes)))


def _invalid_components(parsed: ActionParseResult, mode: str) -> RewardComponents:
    weights = DEFAULT_REWARD_WEIGHTS[mode]
    anchor = -1.0
    attr = -1.0
    format_score = -1.0
    eff = -1.0
    total = weights.get("anchor", 0.0) * anchor
    total += weights.get("attr", 0.0) * attr
    total += weights.get("format", 0.0) * format_score
    total += weights.get("eff", 0.0) * eff
    return RewardComponents(
        score=total,
        ret=0.0,
        anchor=anchor,
        attr=attr,
        format=format_score,
        eff=eff,
        json_valid=parsed.json_valid,
        decision_valid=parsed.decision_valid,
        attributes_valid=parsed.attributes_valid,
        schema_valid=False,
        decision_correct=False,
    )


def score_action(solution_str: str, extra_info: Mapping[str, Any], mode: str) -> RewardComponents:
    if mode not in DEFAULT_REWARD_WEIGHTS:
        raise ValueError(f"unknown reward mode: {mode}")
    allowed = extra_info.get("allowed_attributes", [])
    parsed = parse_action(solution_str, allowed)
    if not parsed.schema_valid or parsed.action is None:
        return _invalid_components(parsed, mode)
    action = parsed.action
    should_accept = bool(extra_info["should_accept"])
    ret = retrieval_reward(action, extra_info)
    anchor = decision_reward(action.decision, should_accept, extra_info)
    attr = attribute_reward(action, extra_info.get("dynamic_rubrics", []), should_accept)
    format_score = 1.0
    eff = efficiency_reward(action, extra_info)
    components = {"ret": ret, "anchor": anchor, "attr": attr, "format": format_score, "eff": eff}
    weights = DEFAULT_REWARD_WEIGHTS[mode]
    total = sum(weights[name] * components[name] for name in weights)
    return RewardComponents(
        score=max(-1.0, min(1.0, total)),
        ret=ret,
        anchor=anchor,
        attr=attr,
        format=format_score,
        eff=eff,
        json_valid=True,
        decision_valid=True,
        attributes_valid=True,
        schema_valid=True,
        decision_correct=(action.decision == "accept") == should_accept,
    )


def _compute_batched(
    solution_strs: Sequence[str],
    extra_infos: Sequence[Mapping[str, Any] | None],
    mode: str,
) -> list[dict[str, Any]]:
    if len(solution_strs) != len(extra_infos):
        raise ValueError("solution_strs and extra_infos must have the same length")
    output = []
    for solution, extra in zip(solution_strs, extra_infos):
        if extra is None:
            raise ValueError("extra_info is required for RSTPReid rewards")
        output.append(score_action(solution, extra, mode).to_dict())
    return output


def compute_outcome_scores(
    data_sources: Sequence[str],
    solution_strs: Sequence[str],
    ground_truths: Sequence[Any],
    extra_infos: Sequence[Mapping[str, Any] | None],
    **_: Any,
) -> list[dict[str, Any]]:
    del data_sources, ground_truths
    return _compute_batched(solution_strs, extra_infos, "outcome")


def compute_rubric_scores(
    data_sources: Sequence[str],
    solution_strs: Sequence[str],
    ground_truths: Sequence[Any],
    extra_infos: Sequence[Mapping[str, Any] | None],
    **_: Any,
) -> list[dict[str, Any]]:
    del data_sources, ground_truths
    return _compute_batched(solution_strs, extra_infos, "rubric")
