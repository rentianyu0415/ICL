from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

from .actions import parse_action
from .attributes import restore_attribute_values, select_dynamic_attributes
from .constants import SYSTEM_PROMPT
from .data import gallery_records, iter_queries, load_rstp_annotations
from .io_utils import fingerprint_path, read_json, sha256_file, write_json
from .metrics import binary_metrics, rank_metrics
from .policy import VLLMPolicy
from .retrieval import ICLRDERetriever, best_positive_rank, topk_indices
from .states import augment_query, build_policy_prompt


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate a structured RSTPReid policy with common Top-3 inference")
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--attribute-cache", required=True)
    parser.add_argument("--icl-repo", required=True, help="Path to the official ICL retrieval code")
    parser.add_argument("--retriever-config", required=True)
    parser.add_argument("--retriever-checkpoint", required=True)
    parser.add_argument("--policy-model", required=True)
    parser.add_argument("--policy-lora")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--lambda-base", type=float, default=0.8)
    parser.add_argument("--max-candidates", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.50)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if not 0 <= args.lambda_base <= 1:
        raise ValueError("--lambda-base must be within [0,1]")
    records = load_rstp_annotations(args.dataset_root)
    queries = iter_queries(records, "test")
    gallery = gallery_records(records, "test", args.dataset_root)
    gallery_pids = [item["pid"] for item in gallery]
    cache = read_json(args.attribute_cache)["attributes"]

    retriever = ICLRDERetriever(
        args.icl_repo,
        args.retriever_config,
        args.retriever_checkpoint,
        device="cuda",
        batch_size=args.batch_size,
        num_classes=3701,
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    retriever.set_gallery(
        [item["image_path"] for item in gallery],
        gallery_pids,
        output_dir / "test_gallery.pt",
    )
    base_scores = retriever.score_texts([query["caption"] for query in queries])
    base_top5 = [topk_indices(row, 5) for row in base_scores]
    policy = VLLMPolicy(
        args.policy_model,
        lora_path=args.policy_lora,
        gpu_memory_utilization=args.gpu_memory_utilization,
        seed=args.seed,
    )

    actions_by_query: dict[int, list[dict[str, Any]]] = {index: [] for index in range(len(queries))}
    fixed_labels: list[bool] = []
    fixed_predictions: list[bool] = []
    fixed_action_rows: list[dict[str, Any]] = []
    valid_actions = 0
    total_actions = 0
    start_time = time.perf_counter()
    for position in range(args.max_candidates):
        batch_indices, prompts, images, contexts = [], [], [], []
        for query_index in range(len(queries)):
            query = queries[query_index]
            candidate_index = base_top5[query_index][position]
            candidate = gallery[candidate_index]
            candidate_attributes = restore_attribute_values(cache[candidate["image_name"]])
            top5_attributes = [restore_attribute_values(cache[gallery[index]["image_name"]]) for index in base_top5[query_index]]
            allowed, rubrics = select_dynamic_attributes(query["caption"], candidate_attributes, top5_attributes)
            prompt = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": build_policy_prompt(
                        query["caption"], position, float(base_scores[query_index][candidate_index]), rubrics, allowed
                    ),
                },
            ]
            batch_indices.append(query_index)
            prompts.append(prompt)
            images.append(candidate["image_path"])
            contexts.append((candidate_index, candidate_attributes, allowed, candidate))
        outputs = policy.generate(prompts, images, n=1, temperature=0.0)
        for query_index, samples, context in zip(batch_indices, outputs, contexts):
            candidate_index, candidate_attributes, allowed, candidate = context
            total_actions += 1
            parsed = parse_action(samples[0], allowed)
            valid_actions += int(parsed.schema_valid)
            prediction = bool(parsed.action and parsed.action.decision == "accept")
            label = int(candidate["pid"]) == int(queries[query_index]["pid"])
            fixed_labels.append(label)
            fixed_predictions.append(prediction)
            fixed_action_rows.append(
                {
                    "query_id": queries[query_index]["query_id"],
                    "candidate_position": position + 1,
                    "candidate_index": candidate_index,
                    "label": label,
                    "prediction": prediction,
                    "schema_valid": parsed.schema_valid,
                    "action": samples[0],
                }
            )
            actions_by_query[query_index].append(
                {
                    "candidate_index": candidate_index,
                    "attributes": parsed.action.attributes,
                    "enhanced_query": augment_query(queries[query_index]["caption"], parsed.action.attributes, candidate_attributes),
                    "raw_action": samples[0],
                    "position": position + 1,
                    "prediction": prediction,
                    "label": label,
                    "schema_valid": parsed.schema_valid,
                }
                if parsed.action is not None
                else {
                    "candidate_index": candidate_index,
                    "attributes": tuple(),
                    "enhanced_query": queries[query_index]["caption"],
                    "raw_action": samples[0],
                    "position": position + 1,
                    "prediction": False,
                    "label": label,
                    "schema_valid": False,
                }
            )

    accepted: dict[int, dict[str, Any]] = {}
    sequential_labels: list[bool] = []
    sequential_predictions: list[bool] = []
    for query_index, query_actions in actions_by_query.items():
        for item in query_actions:
            sequential_labels.append(item["label"])
            sequential_predictions.append(item["prediction"])
            if item["prediction"]:
                accepted[query_index] = item
                break

    enhanced_queries = [accepted.get(index, {}).get("enhanced_query", query["caption"]) for index, query in enumerate(queries)]
    enhanced_scores = retriever.score_texts(enhanced_queries)
    for query_index, item in accepted.items():
        enhanced_scores[query_index][item["candidate_index"]] = 1.0
    final_scores = base_scores * args.lambda_base + enhanced_scores * (1.0 - args.lambda_base)
    elapsed = time.perf_counter() - start_time

    query_pids = [query["pid"] for query in queries]
    base_metrics = rank_metrics(base_scores.tolist(), query_pids, gallery_pids)
    final_metrics = rank_metrics(final_scores.tolist(), query_pids, gallery_pids)
    anchor_fixed = binary_metrics(fixed_labels, fixed_predictions)
    anchor_sequential = binary_metrics(sequential_labels, sequential_predictions)
    up = down = unchanged = 0
    per_query = []
    for index, query in enumerate(queries):
        before = best_positive_rank(base_scores[index], query["pid"], gallery_pids)
        after = best_positive_rank(final_scores[index], query["pid"], gallery_pids)
        if after < before:
            up += 1
        elif after > before:
            down += 1
        else:
            unchanged += 1
        selected = accepted.get(index, {})
        per_query.append(
            {
                "query_id": query["query_id"],
                "pid": query["pid"],
                "rank_before": before,
                "rank_after": after,
                "accepted": bool(selected),
                "candidate_position": selected.get("position"),
                "attribute_count": len(selected.get("attributes", [])),
                "attributes": "|".join(selected.get("attributes", [])),
                "action": selected.get("raw_action", ""),
            }
        )
    n_queries = len(queries)
    metrics = {
        "base_retriever": base_metrics,
        "structured_policy": final_metrics,
        "anchor_fixed_top3": anchor_fixed,
        "anchor_sequential": anchor_sequential,
        "rank_change": {"up": up / n_queries, "down": down / n_queries, "unchanged": unchanged / n_queries},
        "average_attributes": sum(row["attribute_count"] for row in per_query) / n_queries,
        "json_valid_rate": valid_actions / total_actions if total_actions else 0.0,
        "accepted_queries": len(accepted),
        "queries": n_queries,
        "mean_inference_seconds_per_query": elapsed / n_queries,
        "lambda_base": args.lambda_base,
        "max_candidates": args.max_candidates,
        "bindings": {
            "policy_model_fingerprint": fingerprint_path(args.policy_model),
            "policy_lora_fingerprint": fingerprint_path(args.policy_lora) if args.policy_lora else None,
            "retriever": retriever.cache_signature,
            "attribute_cache_sha256": sha256_file(args.attribute_cache),
        },
    }
    write_json(output_dir / "metrics.json", metrics)
    with (output_dir / "per_query.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_query[0]))
        writer.writeheader()
        writer.writerows(per_query)
    with (output_dir / "anchor_actions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fixed_action_rows[0]))
        writer.writeheader()
        writer.writerows(fixed_action_rows)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
