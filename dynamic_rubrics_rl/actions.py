from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Iterable

from .constants import ATTRIBUTE_CATEGORIES


@dataclass(frozen=True)
class Action:
    decision: str
    attributes: tuple[str, ...]


@dataclass(frozen=True)
class ActionParseResult:
    action: Action | None
    json_valid: bool
    decision_valid: bool
    attributes_valid: bool
    schema_valid: bool
    error: str | None = None


def _invalid(
    error: str,
    *,
    json_valid: bool = False,
    decision_valid: bool = False,
    attributes_valid: bool = False,
) -> ActionParseResult:
    return ActionParseResult(None, json_valid, decision_valid, attributes_valid, False, error)


def parse_action(
    text: str,
    allowed_attributes: Iterable[str] | None = None,
    max_attributes: int = 3,
) -> ActionParseResult:
    """Parse a strict action JSON object without markdown or trailing text."""
    if not isinstance(text, str) or not text.strip():
        return _invalid("empty response")
    stripped = text.strip()
    if not (stripped.startswith("{") and stripped.endswith("}")):
        return _invalid("response must contain only one JSON object")
    try:
        payload: Any = json.loads(stripped)
    except json.JSONDecodeError as exc:
        return _invalid(f"invalid JSON: {exc.msg}")
    if not isinstance(payload, dict):
        return _invalid("top-level JSON must be an object", json_valid=True)
    if set(payload) != {"decision", "attributes"}:
        return _invalid("JSON keys must be exactly decision and attributes", json_valid=True)

    decision = payload.get("decision")
    decision_valid = decision in {"accept", "reject"}
    if not decision_valid:
        return _invalid("decision must be accept or reject", json_valid=True)

    attributes = payload.get("attributes")
    if not isinstance(attributes, list) or any(not isinstance(item, str) for item in attributes):
        return _invalid(
            "attributes must be a list of strings",
            json_valid=True,
            decision_valid=True,
        )

    normalized = tuple(attributes)
    global_allowed = set(ATTRIBUTE_CATEGORIES)
    state_allowed = global_allowed if allowed_attributes is None else set(allowed_attributes)
    valid = (
        len(normalized) <= max_attributes
        and len(set(normalized)) == len(normalized)
        and set(normalized).issubset(global_allowed)
        and set(normalized).issubset(state_allowed)
        and not (decision == "reject" and normalized)
    )
    if not valid:
        return _invalid(
            "attributes contain duplicates, invalid categories, disallowed categories, too many items, or reject is non-empty",
            json_valid=True,
            decision_valid=True,
        )
    return ActionParseResult(Action(decision, normalized), True, True, True, True, None)
