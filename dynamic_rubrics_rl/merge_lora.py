from __future__ import annotations

import argparse
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Merge an ICL or Continued-SFT LoRA into a Qwen2-VL base model")
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForVision2Seq, AutoProcessor
    except ImportError as exc:
        raise RuntimeError("Install torch, transformers, and peft before merging LoRA weights") from exc
    dtype = getattr(torch, args.dtype)
    model = AutoModelForVision2Seq.from_pretrained(
        args.base_model,
        torch_dtype=dtype,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )
    model = PeftModel.from_pretrained(model, args.adapter)
    merged = model.merge_and_unload(safe_merge=True)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(output, safe_serialization=True, max_shard_size="5GB")
    AutoProcessor.from_pretrained(args.base_model).save_pretrained(output)
    print(f"Merged adapter into {output.resolve()}")


if __name__ == "__main__":
    main()
