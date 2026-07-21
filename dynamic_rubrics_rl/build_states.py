from __future__ import annotations

import argparse
from pathlib import Path

from .data import gallery_records, iter_queries, load_rstp_annotations
from .io_utils import read_json, sha256_file, stable_hash, write_json
from .retrieval import ICLRDERetriever
from .states import build_state_drafts, materialize_states, write_parquet


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build deterministic RSTPReid GRPO states and reward lookup tables")
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--attribute-cache", required=True)
    parser.add_argument("--icl-repo", required=True, help="Path to the official ICL retrieval code")
    parser.add_argument("--retriever-config", required=True)
    parser.add_argument("--retriever-checkpoint", required=True)
    parser.add_argument("--output-dir", default="artifacts/states")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--score-batch-size", type=int, default=256)
    return parser


def _build_split(
    split: str,
    counts: tuple[int, int, int],
    records,
    dataset_root: str,
    cache,
    retriever: ICLRDERetriever,
    output_dir: Path,
    seed: int,
    score_batch_size: int,
) -> dict:
    queries = iter_queries(records, split)
    gallery = gallery_records(records, split, dataset_root)
    retriever.set_gallery(
        [item["image_path"] for item in gallery],
        [item["pid"] for item in gallery],
        output_dir / f"{split}_gallery.pt",
    )
    retrieval_summaries = retriever.summarize_queries(
        [item["caption"] for item in queries],
        [item["pid"] for item in queries],
    )
    natural, injected, hard = counts
    drafts = build_state_drafts(
        queries,
        retrieval_summaries,
        [item["pid"] for item in gallery],
        natural_count=natural,
        injected_count=injected,
        hard_negative_count=hard,
        seed=seed,
    )
    rows = materialize_states(
        drafts,
        gallery,
        cache["attributes"],
        retriever,
        score_batch_size=score_batch_size,
    )
    parquet = output_dir / f"{split}.parquet"
    write_parquet(rows, parquet)
    metadata = {
        "split": split,
        "rows": len(rows),
        "counts": {"natural_top5": natural, "positive_injected": injected, "hard_negative": hard},
        "seed": seed,
        "state_hash": stable_hash([row["extra_info"] for row in rows]),
        "parquet": str(parquet.resolve()),
        "retriever": retriever.cache_signature,
        "attribute_cache_sha256": sha256_file(Path(output_dir).parent / "attribute_cache.json")
        if (Path(output_dir).parent / "attribute_cache.json").exists()
        else None,
    }
    write_json(output_dir / f"{split}_metadata.json", metadata)
    return metadata


def main() -> None:
    args = build_parser().parse_args()
    records = load_rstp_annotations(args.dataset_root)
    cache = read_json(args.attribute_cache)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    retriever = ICLRDERetriever(
        args.icl_repo,
        args.retriever_config,
        args.retriever_checkpoint,
        device=args.device,
        batch_size=args.batch_size,
    )
    train = _build_split(
        "train", (750, 375, 375), records, args.dataset_root, cache, retriever, output_dir, args.seed, args.score_batch_size
    )
    validation = _build_split(
        "val", (150, 75, 75), records, args.dataset_root, cache, retriever, output_dir, args.seed + 1, args.score_batch_size
    )
    manifest = {
        "train": train,
        "val": validation,
        "retriever": retriever.cache_signature,
        "attribute_cache_sha256": sha256_file(args.attribute_cache),
    }
    write_json(output_dir / "manifest.json", manifest)
    print(f"Wrote {train['rows']} training states and {validation['rows']} validation states to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
