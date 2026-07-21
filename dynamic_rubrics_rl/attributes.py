from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any, Iterable, Mapping

from .constants import ATTRIBUTE_CATEGORIES, QA_LINE_TO_CATEGORY

TOKEN_RE = re.compile(r"[a-z0-9]+")
NUMBERED_LINE_RE = re.compile(r"^\s*(\d{1,2})[.)]\s*(.*?)\s*$")

UNCERTAIN_MARKERS = (
    "appears",
    "seems",
    "possibly",
    "probably",
    "may be",
    "might be",
)
UNKNOWN_MARKERS = (
    "not clearly visible",
    "not visible",
    "cannot be seen",
    "cannot determine",
    "unable to determine",
    "unclear",
    "unknown",
)

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "body", "can", "does", "has", "have", "he",
    "her", "his", "in", "is", "it", "of", "on", "person", "she", "the", "their", "they", "this",
    "to", "wearing", "wears", "with", "visible", "clearly", "appears", "seems",
}

CATEGORY_KEYWORDS = {
    "gender": {"man", "male", "woman", "female", "boy", "girl"},
    "hair": {"hair", "bald", "ponytail"},
    "upper_body": {"shirt", "jacket", "coat", "hoodie", "sweater", "top", "blouse", "tshirt", "vest"},
    "lower_body": {"pants", "trousers", "jeans", "shorts", "skirt", "dress", "leggings"},
    "clothing_pattern": {"pattern", "striped", "plaid", "printed", "logo", "solid"},
    "shoes": {"shoe", "shoes", "sneaker", "sneakers", "boot", "boots", "sandals", "footwear"},
    "glasses": {"glasses", "sunglasses", "spectacles"},
    "scarf": {"scarf"},
    "carried_object": {"holding", "carrying", "hand", "phone", "umbrella", "bag", "object", "suitcase"},
    "backpack": {"backpack", "rucksack"},
    "hat": {"hat", "cap", "beanie"},
    "belt": {"belt", "waistband"},
    "action": {"walking", "running", "standing", "sitting", "riding", "talking", "looking"},
}

COLOR_TOKENS = {
    "black", "white", "gray", "grey", "red", "blue", "green", "yellow", "brown", "orange", "pink",
    "purple", "beige", "tan", "navy", "maroon", "gold", "silver",
}


@dataclass(frozen=True)
class AttributeValue:
    category: str
    raw: str
    normalized_tokens: tuple[str, ...]
    confidence: float
    visible: bool
    negative: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_tokens(text: str) -> tuple[str, ...]:
    tokens = [token for token in TOKEN_RE.findall(text.lower()) if token not in STOPWORDS]
    return tuple(sorted(set(tokens)))


def _is_negative(text: str) -> bool:
    lowered = text.lower()
    return bool(re.search(r"\b(no|not|without|none|nothing)\b", lowered))


def parse_qa_captions(qa_text: str) -> dict[str, AttributeValue]:
    """Convert the 15-line ICL QA output into the 13 allowed identity attributes."""
    values: dict[str, AttributeValue] = {}
    for line in qa_text.splitlines():
        match = NUMBERED_LINE_RE.match(line)
        if not match:
            continue
        category = QA_LINE_TO_CATEGORY.get(int(match.group(1)))
        if category is None:
            continue
        raw = match.group(2).strip()
        lowered = raw.lower()
        unknown = any(marker in lowered for marker in UNKNOWN_MARKERS)
        uncertain = any(marker in lowered for marker in UNCERTAIN_MARKERS)
        negative = _is_negative(raw)
        confidence = 0.0 if unknown else (0.6 if uncertain else (0.9 if negative else 1.0))
        values[category] = AttributeValue(
            category=category,
            raw=raw,
            normalized_tokens=normalize_tokens(raw),
            confidence=confidence,
            visible=not unknown,
            negative=negative,
        )
    return values


def restore_attribute_values(raw: Mapping[str, Any]) -> dict[str, AttributeValue]:
    return {
        category: AttributeValue(
            category=value["category"],
            raw=value["raw"],
            normalized_tokens=tuple(value["normalized_tokens"]),
            confidence=float(value["confidence"]),
            visible=bool(value["visible"]),
            negative=bool(value["negative"]),
        )
        for category, value in raw.items()
    }


def extract_query_attributes(query: str) -> dict[str, tuple[str, ...]]:
    tokens = set(TOKEN_RE.findall(query.lower()))
    output: dict[str, tuple[str, ...]] = {}
    for category, keywords in CATEGORY_KEYWORDS.items():
        if tokens.intersection(keywords):
            output[category] = normalize_tokens(query)
    return output


def token_jaccard(left: Iterable[str], right: Iterable[str]) -> float:
    lhs, rhs = set(left), set(right)
    if not lhs and not rhs:
        return 1.0
    if not lhs or not rhs:
        return 0.0
    return len(lhs & rhs) / len(lhs | rhs)


def attribute_relation(
    query_tokens: Mapping[str, tuple[str, ...]],
    value: AttributeValue,
) -> tuple[bool, bool]:
    """Return (duplicate, conflict) using deterministic token overlap rules."""
    existing = query_tokens.get(value.category)
    if existing is None:
        return False, False
    existing_set = set(existing)
    candidate_set = set(value.normalized_tokens)
    query_negative = bool(existing_set.intersection({"no", "not", "without", "none", "nothing"}))
    if query_negative != value.negative:
        return False, True
    query_colors = existing_set & COLOR_TOKENS
    candidate_colors = candidate_set & COLOR_TOKENS
    if query_colors and candidate_colors and query_colors.isdisjoint(candidate_colors):
        return False, True
    overlap = len(existing_set & candidate_set)
    candidate_coverage = overlap / len(candidate_set) if candidate_set else 0.0
    duplicate = candidate_coverage >= 0.5
    conflict = overlap == 0 and bool(candidate_set)
    return duplicate, conflict


def difference_score(
    candidate: AttributeValue,
    peers: Iterable[AttributeValue | None],
) -> float:
    comparable = [peer for peer in peers if peer is not None and peer.visible]
    if not candidate.visible or candidate.confidence <= 0 or not comparable:
        return 0.0
    differences = [1.0 - token_jaccard(candidate.normalized_tokens, peer.normalized_tokens) for peer in comparable]
    return max(0.0, min(1.0, candidate.confidence * sum(differences) / len(differences)))


def select_dynamic_attributes(
    query: str,
    candidate_attributes: Mapping[str, AttributeValue],
    top5_attributes: Iterable[Mapping[str, AttributeValue]],
    *,
    max_allowed: int = 6,
    max_rubric: int = 3,
    min_confidence: float = 0.6,
    min_difference: float = 0.20,
) -> tuple[list[str], list[dict[str, Any]]]:
    query_attributes = extract_query_attributes(query)
    top5 = list(top5_attributes)
    ranked: list[tuple[float, str, AttributeValue]] = []
    for category in ATTRIBUTE_CATEGORIES:
        value = candidate_attributes.get(category)
        if value is None or not value.visible or value.confidence < min_confidence:
            continue
        duplicate, conflict = attribute_relation(query_attributes, value)
        if duplicate or conflict:
            continue
        peers = [item.get(category) for item in top5]
        score = difference_score(value, peers)
        if score >= min_difference:
            ranked.append((score, category, value))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    allowed = [category for _, category, _ in ranked[:max_allowed]]
    rubric_source = ranked[:max_rubric]
    if not rubric_source and ranked:
        rubric_source = ranked[:1]
    total = sum(score for score, _, _ in rubric_source) or 1.0
    rubrics = [
        {
            "category": category,
            "weight": score / total,
            "confidence": value.confidence,
            "criterion": f"Select {category} when it is useful for distinguishing the current Top-5 candidates.",
        }
        for score, category, value in rubric_source
    ]
    return allowed, rubrics


def summarize_top5_differences(rubrics: Iterable[Mapping[str, Any]]) -> str:
    parts = [f"{item['category']}={float(item['weight']):.2f}" for item in rubrics]
    return ", ".join(parts) if parts else "no reliable non-duplicate attribute difference"


def attribute_cache_statistics(cache: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    coverage = Counter()
    visible = Counter()
    for attributes in cache.values():
        for category in ATTRIBUTE_CATEGORIES:
            if category in attributes:
                coverage[category] += 1
                if attributes[category].get("visible"):
                    visible[category] += 1
    return {
        "images": len(cache),
        "coverage": dict(coverage),
        "visible": dict(visible),
        "mean_visible_categories": (
            sum(visible.values()) / len(cache) if cache else math.nan
        ),
    }
