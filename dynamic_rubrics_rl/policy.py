from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from .constants import IMAGE_MAX_PIXELS, IMAGE_MIN_PIXELS


def image_path_from_spec(image: str | dict[str, Any]) -> str:
    if isinstance(image, str):
        return image
    if isinstance(image, dict) and isinstance(image.get("image"), str):
        return image["image"]
    raise TypeError(f"unsupported image specification: {image!r}")


class VLLMPolicy:
    def __init__(
        self,
        model_path: str,
        *,
        lora_path: str | None = None,
        gpu_memory_utilization: float = 0.55,
        max_model_len: int = 640,
        seed: int = 42,
    ) -> None:
        try:
            from transformers import AutoProcessor
            from vllm import LLM
        except ImportError as exc:
            raise RuntimeError("Install transformers, vllm, and qwen-vl-utils to run policy inference") from exc
        self.model_path = model_path
        self.lora_path = lora_path
        self.processor = AutoProcessor.from_pretrained(model_path)
        kwargs: dict[str, Any] = {}
        if lora_path:
            kwargs.update(enable_lora=True, max_loras=1, max_lora_rank=8)
        self.llm = LLM(
            model=model_path,
            tensor_parallel_size=1,
            dtype="bfloat16",
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            trust_remote_code=False,
            seed=seed,
            **kwargs,
        )

    @staticmethod
    def _multimodal_messages(messages: Sequence[dict[str, str]], image_spec: str | dict[str, Any]) -> list[dict[str, Any]]:
        image_path = image_path_from_spec(image_spec)
        min_pixels = int(image_spec.get("min_pixels", IMAGE_MIN_PIXELS)) if isinstance(image_spec, dict) else IMAGE_MIN_PIXELS
        max_pixels = int(image_spec.get("max_pixels", IMAGE_MAX_PIXELS)) if isinstance(image_spec, dict) else IMAGE_MAX_PIXELS
        output: list[dict[str, Any]] = []
        image_inserted = False
        for message in messages:
            content = message["content"]
            if message["role"] == "user" and "<image>" in content:
                before, after = content.split("<image>", 1)
                items: list[dict[str, Any]] = []
                if before.strip():
                    items.append({"type": "text", "text": before.strip()})
                items.append({"type": "image", "image": image_path, "min_pixels": min_pixels, "max_pixels": max_pixels})
                if after.strip():
                    items.append({"type": "text", "text": after.strip()})
                output.append({"role": "user", "content": items})
                image_inserted = True
            else:
                output.append({"role": message["role"], "content": content})
        if not image_inserted:
            raise ValueError("user prompt must contain exactly one <image> placeholder")
        return output

    def generate(
        self,
        messages_batch: Sequence[Sequence[dict[str, str]]],
        image_paths: Sequence[str | dict[str, Any]],
        *,
        n: int = 1,
        temperature: float = 0.0,
        top_p: float = 0.95,
        max_tokens: int = 48,
    ) -> list[list[str]]:
        if len(messages_batch) != len(image_paths):
            raise ValueError("messages and image paths must align")
        from qwen_vl_utils import process_vision_info
        from vllm import SamplingParams

        inputs = []
        for messages, image_path in zip(messages_batch, image_paths):
            normalized = self._multimodal_messages(messages, image_path)
            prompt = self.processor.apply_chat_template(normalized, tokenize=False, add_generation_prompt=True)
            images, _ = process_vision_info(normalized)
            inputs.append({"prompt": prompt, "multi_modal_data": {"image": images}})
        params = SamplingParams(
            n=n,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            skip_special_tokens=True,
        )
        lora_request = None
        if self.lora_path:
            from vllm.lora.request import LoRARequest

            lora_request = LoRARequest("rstp_policy", 1, str(Path(self.lora_path).resolve()))
        outputs = self.llm.generate(inputs, params, lora_request=lora_request)
        return [[candidate.text for candidate in output.outputs] for output in outputs]
