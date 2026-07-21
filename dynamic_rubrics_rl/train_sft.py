from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Sequence


class StructuredSFTDataset:
    def __init__(self, parquet_path: str) -> None:
        try:
            import pandas as pd
        except ImportError as exc:
            raise RuntimeError("pandas and pyarrow are required for Continued-SFT") from exc
        from .io_utils import to_builtin

        self.rows = [to_builtin(row) for row in pd.read_parquet(parquet_path).to_dict(orient="records")]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        return {"prompt": row["prompt"], "image": row["images"][0], "target": row["extra_info"]["sft_target"]}


class QwenVLCollator:
    def __init__(self, processor, max_length: int = 560) -> None:
        self.processor = processor
        self.max_length = max_length

    @staticmethod
    def _messages(prompt: Sequence[dict[str, str]], image_path: str | dict[str, Any], target: str | None = None):
        from .policy import VLLMPolicy

        messages = VLLMPolicy._multimodal_messages(prompt, image_path)
        if target is not None:
            messages.append({"role": "assistant", "content": target})
        return messages

    def __call__(self, features: Sequence[dict[str, Any]]) -> dict[str, Any]:
        import torch
        from qwen_vl_utils import process_vision_info

        full_texts, prompt_texts, all_images = [], [], []
        for feature in features:
            prompt_messages = self._messages(feature["prompt"], feature["image"])
            full_messages = self._messages(feature["prompt"], feature["image"], feature["target"])
            prompt_texts.append(self.processor.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True))
            full_texts.append(self.processor.apply_chat_template(full_messages, tokenize=False, add_generation_prompt=False))
            images, _ = process_vision_info(full_messages)
            all_images.append(images[0])
        batch = self.processor(
            text=full_texts,
            images=all_images,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        prompt_batch = self.processor(
            text=prompt_texts,
            images=all_images,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        labels = batch["input_ids"].clone()
        labels[batch["attention_mask"] == 0] = -100
        for index in range(len(features)):
            prompt_len = int(prompt_batch["attention_mask"][index].sum())
            labels[index, :prompt_len] = -100
        batch["labels"] = labels
        return batch


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Optional one-epoch multimodal Continued-SFT for structured actions")
    parser.add_argument("--model", required=True, help="Merged ICL Qwen2-VL model")
    parser.add_argument("--train-parquet", required=True)
    parser.add_argument("--val-parquet", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForVision2Seq, AutoProcessor, Trainer, TrainingArguments, set_seed
    except ImportError as exc:
        raise RuntimeError("Install the training extras before Continued-SFT") from exc
    set_seed(args.seed)
    processor = AutoProcessor.from_pretrained(args.model)
    processor.tokenizer.padding_side = "right"
    model = AutoModelForVision2Seq.from_pretrained(args.model, torch_dtype="auto", attn_implementation="flash_attention_2")
    model.enable_input_require_grads()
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
    output = Path(args.output)
    training_args = TrainingArguments(
        output_dir=str(output),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        learning_rate=args.learning_rate,
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=5,
        save_strategy="epoch",
        eval_strategy="epoch",
        report_to="none",
        remove_unused_columns=False,
        seed=args.seed,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=StructuredSFTDataset(args.train_parquet),
        eval_dataset=StructuredSFTDataset(args.val_parquet),
        data_collator=QwenVLCollator(processor),
    )
    trainer.train()
    adapter_dir = output / "adapter"
    trainer.model.save_pretrained(adapter_dir, safe_serialization=True)
    processor.save_pretrained(adapter_dir)
    print(f"Saved Continued-SFT adapter to {adapter_dir.resolve()}")


if __name__ == "__main__":
    main()
