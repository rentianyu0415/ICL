from __future__ import annotations

import importlib
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from .io_utils import sha256_file, stable_hash, require_paths


@dataclass
class GalleryCache:
    paths: list[str]
    pids: list[int]
    bge: Any
    tse: Any


class ICLRDERetriever:
    """Thin, configurable adapter around the frozen ICL RDE retrieval model."""

    def __init__(
        self,
        icl_repo: str | os.PathLike[str],
        config_path: str | os.PathLike[str],
        checkpoint_path: str | os.PathLike[str],
        *,
        device: str = "cuda",
        batch_size: int = 128,
        num_classes: int = 3701,
    ) -> None:
        require_paths(icl_repo=icl_repo, config_path=config_path, checkpoint_path=checkpoint_path)
        self.icl_repo = Path(icl_repo).resolve()
        self.config_path = Path(config_path).resolve()
        self.checkpoint_path = Path(checkpoint_path).resolve()
        self.device = device
        self.batch_size = batch_size
        self._install_icl_import_path()
        try:
            import torch
            import torch.nn.functional as functional
            from easydict import EasyDict
        except ImportError as exc:
            raise RuntimeError("Install the retrieval extras before using ICLRDERetriever") from exc
        self.torch = torch
        self.functional = functional
        self.args = EasyDict(self._load_yaml(config_path))
        model_module = importlib.import_module("model")
        checkpoint_module = importlib.import_module("utils.checkpoint")
        self.model = model_module.build_model(self.args, num_classes)
        checkpoint_module.Checkpointer(self.model).load(str(checkpoint_path))
        self.model = self.model.to(device).eval()
        bases = importlib.import_module("datasets.bases")
        self.tokenize = bases.tokenize
        self.tokenizer = bases.SimpleTokenizer()
        self.transform = self._build_transform()
        self.cache_signature = {
            "config_sha256": sha256_file(self.config_path),
            "checkpoint_sha256": sha256_file(self.checkpoint_path),
            "model_type": "ICL-RDE",
            "img_size": list(self.args.img_size),
            "text_length": int(self.args.text_length),
            "preprocess": {
                "mean": [0.48145466, 0.4578275, 0.40821073],
                "std": [0.26862954, 0.26130258, 0.27577711],
            },
        }
        self.cache_signature["signature"] = stable_hash(self.cache_signature)
        self.gallery: GalleryCache | None = None
        self._gallery_bge_device = None
        self._gallery_tse_device = None
        self._gallery_pids_device = None

    def _install_icl_import_path(self) -> None:
        path = str(self.icl_repo)
        if path not in sys.path:
            sys.path.insert(0, path)

    @staticmethod
    def _load_yaml(path: str | os.PathLike[str]) -> dict[str, Any]:
        try:
            import yaml
        except ImportError as exc:
            raise RuntimeError("PyYAML is required for the ICL config") from exc

        class RDEConfigLoader(yaml.SafeLoader):
            pass

        RDEConfigLoader.add_constructor(
            "tag:yaml.org,2002:python/tuple",
            lambda loader, node: tuple(loader.construct_sequence(node)),
        )
        with Path(path).open("r", encoding="utf-8") as handle:
            return yaml.load(handle, Loader=RDEConfigLoader)

    def _build_transform(self):
        try:
            import torchvision.transforms as transforms
        except ImportError as exc:
            raise RuntimeError("torchvision is required for image retrieval") from exc
        height, width = self.args.img_size
        return transforms.Compose(
            [
                transforms.Resize((height, width)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.48145466, 0.4578275, 0.40821073],
                    std=[0.26862954, 0.26130258, 0.27577711],
                ),
            ]
        )

    def encode_images(self, paths: Sequence[str]):
        from PIL import Image

        bge_batches, tse_batches = [], []
        for start in range(0, len(paths), self.batch_size):
            images = [self.transform(Image.open(path).convert("RGB")) for path in paths[start : start + self.batch_size]]
            tensor = self.torch.stack(images).to(self.device)
            with self.torch.inference_mode():
                bge, tse = self.model.encode_image_full(tensor)
            bge_batches.append(bge.float().cpu())
            tse_batches.append(tse.float().cpu())
        bge = self.functional.normalize(self.torch.cat(bge_batches), p=2, dim=1)
        tse = self.functional.normalize(self.torch.cat(tse_batches), p=2, dim=1)
        return bge, tse

    def encode_texts(self, texts: Sequence[str]):
        bge_batches, tse_batches = [], []
        for start in range(0, len(texts), self.batch_size):
            tokens = [
                self.tokenize(text, self.tokenizer, text_length=int(self.args.text_length))
                for text in texts[start : start + self.batch_size]
            ]
            tensor = self.torch.stack(tokens).to(self.device)
            with self.torch.inference_mode():
                bge, tse = self.model.encode_text_full(tensor)
            bge_batches.append(bge.float().cpu())
            tse_batches.append(tse.float().cpu())
        bge = self.functional.normalize(self.torch.cat(bge_batches), p=2, dim=1)
        tse = self.functional.normalize(self.torch.cat(tse_batches), p=2, dim=1)
        return bge, tse

    def set_gallery(self, paths: Sequence[str], pids: Sequence[int], cache_path: str | os.PathLike[str] | None = None) -> None:
        if len(paths) != len(pids):
            raise ValueError("gallery paths and PIDs must align")
        cache = Path(cache_path) if cache_path else None
        if cache is not None and cache.exists():
            payload = self.torch.load(cache, map_location="cpu")
            if payload["paths"] != list(paths) or payload["pids"] != list(pids):
                raise ValueError(f"gallery cache metadata mismatch: {cache}")
            if payload.get("retriever_signature") != self.cache_signature:
                raise ValueError(f"gallery cache was built by a different retriever/config: {cache}")
            bge, tse = payload["bge"], payload["tse"]
        else:
            bge, tse = self.encode_images(paths)
            if cache is not None:
                cache.parent.mkdir(parents=True, exist_ok=True)
                self.torch.save(
                    {
                        "paths": list(paths),
                        "pids": list(pids),
                        "bge": bge,
                        "tse": tse,
                        "retriever_signature": self.cache_signature,
                    },
                    cache,
                )
        self.gallery = GalleryCache(list(paths), list(pids), bge, tse)
        self._gallery_bge_device = bge.to(self.device)
        self._gallery_tse_device = tse.to(self.device)
        self._gallery_pids_device = self.torch.tensor(list(pids), device=self.device)

    def iter_score_texts(self, texts: Sequence[str], batch_size: int | None = None):
        if self.gallery is None:
            raise RuntimeError("call set_gallery before scoring queries")
        size = batch_size or self.batch_size
        for start in range(0, len(texts), size):
            bge, tse = self.encode_texts(texts[start : start + size])
            bge = bge.to(self.device)
            tse = tse.to(self.device)
            with self.torch.inference_mode():
                scores = (bge @ self._gallery_bge_device.T + tse @ self._gallery_tse_device.T) / 2.0
            yield scores.cpu()

    def score_texts(self, texts: Sequence[str]):
        batches = list(self.iter_score_texts(texts))
        if not batches:
            return self.torch.empty((0, len(self.gallery.paths if self.gallery else [])))
        return self.torch.cat(batches, dim=0)

    def summarize_queries(self, texts: Sequence[str], query_pids: Sequence[int]) -> list[dict[str, Any]]:
        """Compute compact Top-5 and ground-truth rank summaries without materializing an all-query score matrix."""
        if len(texts) != len(query_pids):
            raise ValueError("query texts and PIDs must align")
        summaries: list[dict[str, Any]] = []
        cursor = 0
        for score_batch in self.iter_score_texts(texts):
            scores_device = score_batch.to(self.device)
            for row_offset in range(scores_device.shape[0]):
                query_pid = int(query_pids[cursor + row_offset])
                row = scores_device[row_offset]
                positive_mask = self._gallery_pids_device == query_pid
                if not bool(positive_mask.any()):
                    raise ValueError(f"query PID {query_pid} has no positive gallery image")
                positive_indices = self.torch.nonzero(positive_mask, as_tuple=False).flatten()
                positive_scores = row[positive_indices]
                local_best = int(self.torch.argmax(positive_scores))
                best_positive_index = int(positive_indices[local_best])
                best_positive_score = float(positive_scores[local_best])
                rank_before = int((row > best_positive_score).sum().item()) + 1
                top_scores, top_indices = self.torch.topk(row, k=min(5, row.shape[0]), largest=True, sorted=True)
                summaries.append(
                    {
                        "top5": [int(index) for index in top_indices.cpu().tolist()],
                        "top5_scores": [float(value) for value in top_scores.cpu().tolist()],
                        "rank_before": rank_before,
                        "best_positive_index": best_positive_index,
                        "best_positive_score": best_positive_score,
                    }
                )
            cursor += score_batch.shape[0]
        return summaries


def best_positive_rank(scores: Sequence[float], query_pid: int, gallery_pids: Sequence[int]) -> int:
    order = sorted(range(len(scores)), key=lambda index: float(scores[index]), reverse=True)
    for rank, index in enumerate(order, start=1):
        if int(gallery_pids[index]) == int(query_pid):
            return rank
    raise ValueError(f"query PID {query_pid} has no positive gallery image")


def batch_best_positive_ranks(scores: Any, query_pids: Sequence[int], gallery_pids: Sequence[int]) -> list[int]:
    """Vectorized best-positive ranks for a score batch, using dataset PID ground truth."""
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("torch is required for vectorized rank computation") from exc
    tensor = scores if isinstance(scores, torch.Tensor) else torch.as_tensor(scores)
    if tensor.ndim != 2 or tensor.shape[0] != len(query_pids) or tensor.shape[1] != len(gallery_pids):
        raise ValueError("score matrix shape does not match query/gallery PID arrays")
    query_tensor = torch.as_tensor(query_pids, device=tensor.device).view(-1, 1)
    gallery_tensor = torch.as_tensor(gallery_pids, device=tensor.device).view(1, -1)
    positive_mask = query_tensor.eq(gallery_tensor)
    if not bool(positive_mask.any(dim=1).all()):
        raise ValueError("at least one query PID has no positive gallery image")
    negative_infinity = torch.finfo(tensor.dtype).min
    best_positive_scores = tensor.masked_fill(~positive_mask, negative_infinity).max(dim=1).values
    ranks = tensor.gt(best_positive_scores[:, None]).sum(dim=1) + 1
    return [int(value) for value in ranks.cpu().tolist()]


def topk_indices(scores: Sequence[float], k: int = 5) -> list[int]:
    return sorted(range(len(scores)), key=lambda index: float(scores[index]), reverse=True)[:k]
