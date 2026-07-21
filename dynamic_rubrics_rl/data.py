from __future__ import annotations

import json
import os
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from .attributes import attribute_cache_statistics, parse_qa_captions
from .io_utils import require_paths, write_json


EXPECTED_SPLITS = {"train": 18505, "val": 1000, "test": 1000}


def safe_extract_zip(archive_path: str | os.PathLike[str], destination: str | os.PathLike[str]) -> None:
    archive = Path(archive_path).resolve()
    output = Path(destination).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as handle:
        for member in handle.infolist():
            target = (output / member.filename).resolve()
            if output != target and output not in target.parents:
                raise ValueError(f"unsafe zip member: {member.filename}")
        handle.extractall(output)


def locate_rstp_root(extract_dir: str | os.PathLike[str]) -> Path:
    root = Path(extract_dir)
    candidates = [root, root / "RSTPReid"]
    for candidate in candidates:
        if (candidate / "data_captions.json").is_file() and (candidate / "imgs").is_dir():
            return candidate
    raise FileNotFoundError(f"could not locate RSTPReid under {root}")


def load_rstp_annotations(dataset_root: str | os.PathLike[str]) -> list[dict[str, Any]]:
    root = Path(dataset_root)
    with (root / "data_captions.json").open("r", encoding="utf-8") as handle:
        records = json.load(handle)
    counts = Counter(record["split"] for record in records)
    if dict(counts) != EXPECTED_SPLITS:
        raise ValueError(f"unexpected RSTPReid split counts: {dict(counts)}")
    missing = [record["img_path"] for record in records if not (root / "imgs" / record["img_path"]).is_file()]
    if missing:
        raise FileNotFoundError(f"missing {len(missing)} dataset images; first missing: {missing[0]}")
    return records


def _find_rda_member(handle: zipfile.ZipFile) -> str:
    matches = [
        name
        for name in handle.namelist()
        if name.endswith("r_rstp_1110_dec_1110.json") and "__MACOSX" not in name and not Path(name).name.startswith("._")
    ]
    if len(matches) != 1:
        raise FileNotFoundError(f"expected one RSTP RDA annotation, found {matches}")
    return matches[0]


def build_attribute_cache(
    rda_zip: str | os.PathLike[str],
    output_path: str | os.PathLike[str],
) -> dict[str, Any]:
    require_paths(rda_zip=rda_zip)
    with zipfile.ZipFile(rda_zip) as handle:
        with handle.open(_find_rda_member(handle)) as raw:
            records = json.load(raw)
    cache: dict[str, dict[str, Any]] = {}
    split_by_image: dict[str, str] = {}
    for record in records:
        image_name = record["img_path"]
        attributes = parse_qa_captions(record.get("qa_captions", ""))
        cache[image_name] = {category: value.to_dict() for category, value in attributes.items()}
        split_by_image[image_name] = record["split"]
    if len(cache) != 20505:
        raise ValueError(f"expected 20505 cached images, found {len(cache)}")
    output = {
        "schema_version": 1,
        "source": str(Path(rda_zip).resolve()),
        "attributes": cache,
        "split_by_image": split_by_image,
        "statistics": attribute_cache_statistics(cache),
    }
    write_json(output_path, output)
    return output


def prepare_dataset(
    rstp_zip: str | os.PathLike[str],
    rda_zip: str | os.PathLike[str],
    extract_dir: str | os.PathLike[str],
    cache_path: str | os.PathLike[str],
) -> dict[str, Any]:
    require_paths(rstp_zip=rstp_zip, rda_zip=rda_zip)
    destination = Path(extract_dir)
    if not destination.exists() or not any(destination.iterdir()):
        safe_extract_zip(rstp_zip, destination)
    root = locate_rstp_root(destination)
    records = load_rstp_annotations(root)
    cache = build_attribute_cache(rda_zip, cache_path)
    source_splits = {record["img_path"]: record["split"] for record in records}
    if set(source_splits) != set(cache["attributes"]):
        missing = sorted(set(source_splits) - set(cache["attributes"]))
        extra = sorted(set(cache["attributes"]) - set(source_splits))
        raise ValueError(f"RDA/RSTP image mismatch: missing={missing[:3]}, extra={extra[:3]}")
    split_mismatches = [
        image_name
        for image_name, split in source_splits.items()
        if cache["split_by_image"].get(image_name) != split
    ]
    if split_mismatches:
        raise ValueError(f"RDA/RSTP split mismatch; first image: {split_mismatches[0]}")
    summary = {
        "dataset_root": str(root.resolve()),
        "records": len(records),
        "images": len({record["img_path"] for record in records}),
        "splits": dict(Counter(record["split"] for record in records)),
        "attribute_cache": str(Path(cache_path).resolve()),
        "attribute_statistics": cache["statistics"],
    }
    return summary


def iter_queries(records: Iterable[dict[str, Any]], split: str) -> list[dict[str, Any]]:
    queries: list[dict[str, Any]] = []
    image_index = 0
    for record in records:
        if record["split"] != split:
            continue
        for caption_index, caption in enumerate(record["captions"]):
            queries.append(
                {
                    "query_id": f"{split}:{image_index}:{caption_index}",
                    "pid": int(record["id"]),
                    "caption": caption,
                    "source_image": record["img_path"],
                }
            )
        image_index += 1
    return queries


def gallery_records(records: Iterable[dict[str, Any]], split: str, dataset_root: str | os.PathLike[str]) -> list[dict[str, Any]]:
    root = Path(dataset_root)
    return [
        {
            "gallery_index": index,
            "pid": int(record["id"]),
            "image_name": record["img_path"],
            "image_path": str((root / "imgs" / record["img_path"]).resolve()),
        }
        for index, record in enumerate(record for record in records if record["split"] == split)
    ]
