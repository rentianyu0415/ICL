from __future__ import annotations

ATTRIBUTE_CATEGORIES = (
    "gender",
    "hair",
    "upper_body",
    "lower_body",
    "clothing_pattern",
    "shoes",
    "glasses",
    "scarf",
    "carried_object",
    "backpack",
    "hat",
    "belt",
    "action",
)

QA_LINE_TO_CATEGORY = {index + 1: name for index, name in enumerate(ATTRIBUTE_CATEGORIES)}

ATTRIBUTE_LABELS = {
    "gender": "gender",
    "hair": "hair",
    "upper_body": "upper-body clothing",
    "lower_body": "lower-body clothing",
    "clothing_pattern": "clothing pattern",
    "shoes": "shoes",
    "glasses": "glasses",
    "scarf": "scarf",
    "carried_object": "carried object",
    "backpack": "backpack",
    "hat": "hat",
    "belt": "belt",
    "action": "action",
}

IMAGE_MIN_PIXELS = 50176
IMAGE_MAX_PIXELS = 50176

DEFAULT_REWARD_WEIGHTS = {
    "outcome": {"ret": 0.65, "anchor": 0.35},
    "rubric": {"ret": 0.45, "anchor": 0.25, "attr": 0.20, "format": 0.05, "eff": 0.05},
}

FORMAT_THRESHOLDS = {
    "json_valid_rate": 0.95,
    "decision_valid_rate": 0.98,
    "attribute_valid_rate": 0.90,
}

EXPLORATION_THRESHOLDS = {
    "decision_diverse_group_rate": 0.55,
    "reward_nonzero_variance_group_rate": 0.60,
    "positive_decision_diverse_group_rate": 0.50,
    "negative_decision_diverse_group_rate": 0.60,
    "positive_reject_coverage_rate": 0.40,
    "negative_reject_coverage_rate": 0.60,
}

SYSTEM_PROMPT = (
    "You are a pedestrian retrieval policy. Inspect the candidate image and the retrieval state. "
    "Return exactly one JSON object with keys decision and attributes. decision must be accept or reject. "
    "attributes must contain at most three allowed attribute category names. If decision is reject, "
    "attributes must be an empty list. Do not output markdown or explanations."
)
