from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable


def ensure_parent(path: str | os.PathLike[str]) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    return output


def read_json(path: str | os.PathLike[str]) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: str | os.PathLike[str], value: Any) -> None:
    output = ensure_parent(path)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)


def write_jsonl(path: str | os.PathLike[str], rows: Iterable[dict[str, Any]]) -> None:
    output = ensure_parent(path)
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def sha256_file(path: str | os.PathLike[str], chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint_path(path: str | os.PathLike[str]) -> str:
    """Fingerprint a file or model directory without hashing multi-GB weight shards in full."""
    target = Path(path)
    if target.is_file():
        return sha256_file(target)
    if not target.is_dir():
        raise FileNotFoundError(target)
    entries = []
    metadata_names = {
        "config.json",
        "adapter_config.json",
        "generation_config.json",
        "model.safetensors.index.json",
        "pytorch_model.bin.index.json",
        "processor_config.json",
        "preprocessor_config.json",
        "tokenizer_config.json",
    }
    for file_path in sorted(item for item in target.rglob("*") if item.is_file()):
        stat = file_path.stat()
        entry = {
            "path": str(file_path.relative_to(target)),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }
        if file_path.name in metadata_names or stat.st_size <= 1024 * 1024:
            entry["sha256"] = sha256_file(file_path)
        entries.append(entry)
    return stable_hash(entries)


def stable_hash(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def to_builtin(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: to_builtin(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_builtin(child) for child in value]
    if hasattr(value, "tolist") and not isinstance(value, (str, bytes)):
        return to_builtin(value.tolist())
    return value


def require_paths(**paths: str | os.PathLike[str] | None) -> None:
    missing = [f"{name}={path}" for name, path in paths.items() if path is None or not Path(path).exists()]
    if missing:
        raise FileNotFoundError("Missing required inputs:\n- " + "\n- ".join(missing))
