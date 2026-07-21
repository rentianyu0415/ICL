from __future__ import annotations

import itertools
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .actions import Action
from .attributes import AttributeValue, restore_attribute_values, select_dynamic_attributes, summarize_top5_differences
from .constants import IMAGE_MAX_PIXELS, IMAGE_MIN_PIXELS, SYSTEM_PROMPT
from .retrieval import batch_best_positive_ranks
from .rewards import normalized_rank_change


@dataclass
class StateDraft:
    state_id: str
    state_type: str
    query: dict[str, Any]
    top5: list[int]
    candidate_position: int
    should_accept: bool


def _balanced_positions(total: int) -> list[int]:
    if total % 5:
        raise ValueError("state count must be divisible by five for balanced positions")
    return [position for position in range(5) for _ in range(total // 5)]


def _pick_distinct_queries(
    pool: Sequence[dict[str, Any]],
    count: int,
    rng: random.Random,
    used: set[str],
) -> list[dict[str, Any]]:
    candidates = [query for query in pool if query["query_id"] not in used]
    if len(candidates) < count:
        raise ValueError(f"not enough distinct queries: need {count}, found {len(candidates)}")
    selected = rng.sample(candidates, count)
    used.update(query["query_id"] for query in selected)
    return selected


def build_state_drafts(
    queries: Sequence[dict[str, Any]],
    retrieval_summaries: Sequence[Mapping[str, Any]],
    gallery_pids: Sequence[int],
    *,
    natural_count: int,
    injected_count: int,
    hard_negative_count: int,
    seed: int,
) -> list[StateDraft]:
    if len(queries) != len(retrieval_summaries):
        raise ValueError("queries and retrieval summaries must align")
    rng = random.Random(seed)
    split_prefix = str(queries[0]["query_id"]).split(":", 1)[0] if queries else "split"
    indexed_queries = [dict(query, retrieval=dict(retrieval_summaries[index])) for index, query in enumerate(queries)]
    natural_top5 = [list(summary["top5"]) for summary in retrieval_summaries]
    used: set[str] = set()
    drafts: list[StateDraft] = []

    natural = _pick_distinct_queries(indexed_queries, natural_count, rng, used)
    positions = _balanced_positions(natural_count)
    rng.shuffle(positions)
    for ordinal, (query, position) in enumerate(zip(natural, positions)):
        top5 = list(query["retrieval"]["top5"])
        candidate = top5[position]
        drafts.append(
            StateDraft(
                state_id=f"{split_prefix}-natural-{ordinal:04d}",
                state_type="natural_top5",
                query=query,
                top5=top5,
                candidate_position=position,
                should_accept=int(gallery_pids[candidate]) == int(query["pid"]),
            )
        )

    positive_capable = [
        query for query in indexed_queries if any(int(pid) == int(query["pid"]) for pid in gallery_pids)
    ]
    injected = _pick_distinct_queries(positive_capable, injected_count, rng, used)
    positions = _balanced_positions(injected_count)
    rng.shuffle(positions)
    for ordinal, (query, position) in enumerate(zip(injected, positions)):
        top5 = list(query["retrieval"]["top5"])
        injected_index = int(query["retrieval"]["best_positive_index"])
        top5 = [index for index in top5 if index != injected_index]
        top5.insert(position, injected_index)
        top5 = top5[:5]
        drafts.append(
            StateDraft(
                state_id=f"{split_prefix}-injected-{ordinal:04d}",
                state_type="positive_injected",
                query=query,
                top5=top5,
                candidate_position=position,
                should_accept=True,
            )
        )

    hard_pool = [
        query
        for query in indexed_queries
        if all(int(gallery_pids[index]) != int(query["pid"]) for index in query["retrieval"]["top5"])
    ]
    hard = _pick_distinct_queries(hard_pool, hard_negative_count, rng, used)
    positions = _balanced_positions(hard_negative_count)
    rng.shuffle(positions)
    for ordinal, (query, position) in enumerate(zip(hard, positions)):
        drafts.append(
            StateDraft(
                state_id=f"{split_prefix}-hard-negative-{ordinal:04d}",
                state_type="hard_negative",
                query=query,
                top5=list(query["retrieval"]["top5"]),
                candidate_position=position,
                should_accept=False,
            )
        )
    rng.shuffle(drafts)
    return drafts


def action_combinations(allowed: Sequence[str]) -> list[tuple[str, ...]]:
    output = [tuple()]
    for size in range(1, min(3, len(allowed)) + 1):
        output.extend(itertools.combinations(allowed, size))
    return output


def augment_query(query: str, attributes: Iterable[str], candidate_attributes: Mapping[str, AttributeValue]) -> str:
    statements = [candidate_attributes[category].raw.strip() for category in attributes]
    if not statements:
        return query
    suffix = " ".join(statement if statement.endswith(".") else statement + "." for statement in statements)
    return f"{query.strip()} Additional visual evidence: {suffix}"


def build_policy_prompt(
    query: str,
    position: int,
    similarity: float,
    rubrics: Sequence[Mapping[str, Any]],
    allowed: Sequence[str],
) -> str:
    return (
        "<image>\n"
        f"Original text query: {query}\n"
        f"Current candidate position in Top-5: {position + 1}\n"
        f"Frozen retriever similarity: {similarity:.6f}\n"
        f"Top-5 attribute differences: {summarize_top5_differences(rubrics)}\n"
        f"Allowed attribute categories: {json.dumps(list(allowed), ensure_ascii=False)}\n"
        "Return the action JSON now."
    )


def materialize_states(
    drafts: Sequence[StateDraft],
    gallery: Sequence[Mapping[str, Any]],
    attribute_cache: Mapping[str, Mapping[str, Any]],
    retriever: Any,
    *,
    score_batch_size: int = 256,
) -> list[dict[str, Any]]:
    accept_rate = sum(bool(draft.should_accept) for draft in drafts) / max(len(drafts), 1)
    if not 0.0 < accept_rate < 1.0:
        raise ValueError("state drafts must contain both accept and reject decisions")
    decision_weights = {
        True: 1.0 / (2.0 * accept_rate),
        False: 1.0 / (2.0 * (1.0 - accept_rate)),
    }
    gallery_pids = [int(item["pid"]) for item in gallery]
    state_contexts: list[dict[str, Any]] = []
    pending_texts: list[str] = []
    pending_refs: list[tuple[int, tuple[str, ...]]] = []
    for state_index, draft in enumerate(drafts):
        candidate_index = draft.top5[draft.candidate_position]
        candidate_record = gallery[candidate_index]
        candidate_attributes = restore_attribute_values(attribute_cache[candidate_record["image_name"]])
        top5_attributes = [
            restore_attribute_values(attribute_cache[gallery[index]["image_name"]]) for index in draft.top5
        ]
        allowed, rubrics = select_dynamic_attributes(
            draft.query["caption"], candidate_attributes, top5_attributes
        )
        rank_before = int(draft.query["retrieval"]["rank_before"])
        top5_score_map = dict(zip(draft.query["retrieval"]["top5"], draft.query["retrieval"]["top5_scores"]))
        candidate_similarity = float(
            top5_score_map.get(candidate_index, draft.query["retrieval"]["best_positive_score"])
        )
        combinations = action_combinations(allowed)
        context = {
            "draft": draft,
            "candidate_index": candidate_index,
            "candidate_record": candidate_record,
            "candidate_attributes": candidate_attributes,
            "allowed": allowed,
            "rubrics": rubrics,
            "rank_before": rank_before,
            "candidate_similarity": candidate_similarity,
            "lookup": {},
        }
        state_contexts.append(context)
        for combination in combinations:
            if not combination:
                context["lookup"][combination] = {
                    "attributes": [],
                    "rank_after": rank_before,
                    "ret_reward": 0.0,
                }
                continue
            pending_refs.append((state_index, combination))
            pending_texts.append(augment_query(draft.query["caption"], combination, candidate_attributes))

    for start in range(0, len(pending_texts), score_batch_size):
        texts = pending_texts[start : start + score_batch_size]
        scores = retriever.score_texts(texts)
        batch_query_pids = [
            int(state_contexts[pending_refs[start + offset][0]]["draft"].query["pid"])
            for offset in range(len(texts))
        ]
        ranks_after = batch_best_positive_ranks(scores, batch_query_pids, gallery_pids)
        for offset, rank_after in enumerate(ranks_after):
            state_index, combination = pending_refs[start + offset]
            context = state_contexts[state_index]
            context["lookup"][combination] = {
                "attributes": list(combination),
                "rank_after": rank_after,
                "ret_reward": normalized_rank_change(context["rank_before"], rank_after, len(gallery)),
            }

    rows: list[dict[str, Any]] = []
    for context in state_contexts:
        draft: StateDraft = context["draft"]
        candidate = context["candidate_record"]
        target_attributes = [item["category"] for item in context["rubrics"]] if draft.should_accept else []
        target = {"decision": "accept" if draft.should_accept else "reject", "attributes": target_attributes}
        similarity = context["candidate_similarity"]
        extra_info = {
            "state_id": draft.state_id,
            "state_type": draft.state_type,
            "query_id": draft.query["query_id"],
            "query_pid": int(draft.query["pid"]),
            "candidate_pid": int(candidate["pid"]),
            "candidate_index": int(context["candidate_index"]),
            "candidate_position": draft.candidate_position + 1,
            "should_accept": draft.should_accept,
            "decision_weight": decision_weights[draft.should_accept],
            "allowed_attributes": context["allowed"],
            "dynamic_rubrics": context["rubrics"],
            "rank_before": context["rank_before"],
            "gallery_size": len(gallery),
            "reward_lookup": [context["lookup"][key] for key in sorted(context["lookup"], key=lambda x: (len(x), x))],
            "sft_target": json.dumps(target, ensure_ascii=False, separators=(",", ":")),
            "index": len(rows),
        }
        rows.append(
            {
                "data_source": "rstpreid_dynamic_rubrics",
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": build_policy_prompt(
                            draft.query["caption"],
                            draft.candidate_position,
                            similarity,
                            context["rubrics"],
                            context["allowed"],
                        ),
                    },
                ],
                "images": [
                    {
                        "image": candidate["image_path"],
                        "min_pixels": IMAGE_MIN_PIXELS,
                        "max_pixels": IMAGE_MAX_PIXELS,
                    }
                ],
                "ability": "person_retrieval_policy",
                "reward_model": {"style": "rule", "ground_truth": target},
                "extra_info": extra_info,
            }
        )
    return rows


def write_parquet(rows: Sequence[dict[str, Any]], output_path: str | Path) -> None:
    try:
        import pandas as pd
    except ImportError as exc:
        raise RuntimeError("pandas and pyarrow are required to write training Parquet files") from exc
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(output, index=False)
