"""Validation and completion-only tokenization for prepared SFT JSONL."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..io import read_jsonl


@dataclass(frozen=True)
class SFTExample:
    messages: tuple[dict[str, str], ...]

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "SFTExample":
        raw = value.get("messages")
        if not isinstance(raw, list) or len(raw) < 2:
            raise ValueError("SFT row needs a messages list with at least two turns")
        messages: list[dict[str, str]] = []
        for message in raw:
            if not isinstance(message, Mapping):
                raise ValueError("SFT message must be an object")
            role = str(message.get("role") or "")
            content = str(message.get("content") or "")
            if role not in {"system", "user", "assistant"} or not content:
                raise ValueError("SFT messages need a valid role and non-empty content")
            messages.append({"role": role, "content": content})
        if messages[-1]["role"] != "assistant":
            raise ValueError("the final SFT message must be the assistant target")
        if any(message["role"] == "assistant" for message in messages[:-1]):
            raise ValueError("VAMR SFT rows represent exactly one policy turn")
        return cls(tuple(messages))


def load_sft_examples(path: str | Path) -> list[SFTExample]:
    examples = [SFTExample.from_dict(row) for row in read_jsonl(path)]
    if not examples:
        raise ValueError(f"SFT dataset is empty: {path}")
    return examples


def _token_ids(tokenizer: Any, messages: Sequence[Mapping[str, str]], **kwargs: Any) -> list[int]:
    value = tokenizer.apply_chat_template(
        list(messages), tokenize=True, **kwargs,
    )
    if hasattr(value, "tolist"):
        value = value.tolist()
    return [int(token) for token in value]


def tokenize_example(
    tokenizer: Any,
    example: SFTExample,
    *,
    max_sequence_tokens: int,
) -> dict[str, list[int]]:
    """Mask the complete prompt and train only on the final assistant turn."""
    prompt = example.messages[:-1]
    full_ids = _token_ids(
        tokenizer, example.messages, add_generation_prompt=False,
    )
    prompt_ids = _token_ids(
        tokenizer, prompt, add_generation_prompt=True,
    )
    common = 0
    for left, right in zip(prompt_ids, full_ids):
        if left != right:
            break
        common += 1
    if common == 0 or common >= len(full_ids):
        raise ValueError("chat template did not expose a trainable assistant suffix")

    trim = max(0, len(full_ids) - int(max_sequence_tokens))
    input_ids = full_ids[trim:]
    prompt_length = max(0, common - trim)
    labels = [-100] * prompt_length + input_ids[prompt_length:]
    if not any(label != -100 for label in labels):
        raise ValueError("assistant target was fully truncated")
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
    }


class CompletionCollator:
    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = int(pad_token_id)

    def __call__(self, rows: Sequence[Mapping[str, Sequence[int]]]) -> dict[str, Any]:
        import torch

        width = max(len(row["input_ids"]) for row in rows)
        input_ids: list[list[int]] = []
        attention_masks: list[list[int]] = []
        labels: list[list[int]] = []
        for row in rows:
            padding = width - len(row["input_ids"])
            input_ids.append(list(row["input_ids"]) + [self.pad_token_id] * padding)
            attention_masks.append(list(row["attention_mask"]) + [0] * padding)
            labels.append(list(row["labels"]) + [-100] * padding)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_masks, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

