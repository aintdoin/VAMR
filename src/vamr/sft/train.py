"""Train a Qwen policy LoRA from prepared, single-turn VAMR SFT JSONL."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

from ..config import SFTConfig, config_dict, config_from_mapping, read_mapping
from .data import CompletionCollator, load_sft_examples, tokenize_example


class _ListDataset:
    def __init__(self, rows: Sequence[dict[str, list[int]]]) -> None:
        self.rows = list(rows)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        return self.rows[index]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(config: SFTConfig) -> Path:
    config.validate()
    try:
        import torch
        from peft import LoraConfig, TaskType, get_peft_model
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:
        raise RuntimeError(
            "SFT requires the vamr[train] dependencies: torch, transformers, and peft"
        ) from exc

    source = Path(config.train_jsonl).resolve()
    output = Path(config.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(
        config.model_name_or_path,
        trust_remote_code=config.trust_remote_code,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    examples = load_sft_examples(source)
    rows = [
        tokenize_example(
            tokenizer, example,
            max_sequence_tokens=config.max_sequence_tokens,
        )
        for example in examples
    ]

    dtype = torch.bfloat16 if config.bf16 else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        config.model_name_or_path,
        trust_remote_code=config.trust_remote_code,
        torch_dtype=dtype,
        attn_implementation=config.attention_implementation,
    )
    model.config.use_cache = False
    if config.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=config.lora_rank,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules="all-linear",
        bias="none",
    ))

    arguments = TrainingArguments(
        output_dir=str(output),
        per_device_train_batch_size=config.per_device_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        num_train_epochs=config.epochs,
        learning_rate=config.learning_rate,
        warmup_ratio=config.warmup_ratio,
        weight_decay=config.weight_decay,
        logging_steps=config.logging_steps,
        save_steps=config.save_steps,
        save_strategy="steps",
        bf16=config.bf16,
        gradient_checkpointing=config.gradient_checkpointing,
        remove_unused_columns=False,
        report_to=[],
        optim="adamw_torch",
    )
    trainer = Trainer(
        model=model,
        args=arguments,
        train_dataset=_ListDataset(rows),
        data_collator=CompletionCollator(tokenizer.pad_token_id),
    )
    trainer.train()
    trainer.save_model(str(output / "final_adapter"))
    tokenizer.save_pretrained(str(output / "final_adapter"))
    if config.save_merged_model:
        merged = trainer.model.merge_and_unload()
        merged.save_pretrained(str(output / "merged_model"), safe_serialization=True)
        tokenizer.save_pretrained(str(output / "merged_model"))
    manifest = {
        "schema_version": "vamr_sft_v1",
        "algorithm": "completion_only_lora_sft",
        "config": config_dict(config),
        "train_rows": len(rows),
        "train_jsonl": str(source),
        "train_jsonl_sha256": _sha256(source),
        "merged_model": str(output / "merged_model") if config.save_merged_model else None,
    }
    (output / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = config_from_mapping(SFTConfig, read_mapping(args.config))
    output = run(config)
    print(f"SFT artifacts: {output}")


if __name__ == "__main__":
    main()
