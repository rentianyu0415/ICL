from __future__ import annotations

import argparse
import hashlib
import json
import os
import random

from .io_utils import write_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify deterministic rank-8 LoRA initialization for the common model")
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="outputs/sanity/initialization.json")
    args = parser.parse_args()
    try:
        import numpy as np
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForVision2Seq
    except ImportError as exc:
        raise RuntimeError("Install torch, transformers, and peft before the initialization check") from exc
    os.environ["DYNAMIC_RUBRICS_SEED"] = str(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    model = AutoModelForVision2Seq.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )
    model = get_peft_model(
        model,
        LoraConfig(
            task_type="CAUSAL_LM",
            r=8,
            lora_alpha=16,
            target_modules="all-linear",
            exclude_modules=r".*visual.*",
            bias="none",
        ),
    )
    digest = hashlib.sha256()
    trainable = []
    b_zero = True
    visual_trainable = []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            trainable.append(name)
            if ".visual." in name or name.startswith("visual."):
                visual_trainable.append(name)
            tensor = parameter.detach().cpu().contiguous()
            digest.update(name.encode("utf-8"))
            digest.update(tensor.view(torch.uint8).numpy().tobytes())
            if "lora_B" in name and bool(torch.count_nonzero(tensor)):
                b_zero = False
    only_lora = bool(trainable) and all("lora_" in name for name in trainable)
    report = {
        "passed": only_lora and b_zero and not visual_trainable,
        "seed": args.seed,
        "adapter_sha256": digest.hexdigest(),
        "trainable_parameter_tensors": len(trainable),
        "only_lora_trainable": only_lora,
        "all_lora_B_zero": b_zero,
        "step0_equals_common_model": b_zero,
        "visual_trainable": visual_trainable,
    }
    write_json(args.output, report)
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
