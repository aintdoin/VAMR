from __future__ import annotations

import json

import pytest

from vamr.sft.data import SFTExample, load_sft_examples, tokenize_example


class FakeTokenizer:
    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert tokenize
        if add_generation_prompt:
            return [1, 2, 3]
        return [1, 2, 3, 4, 5]


def test_sft_masks_prompt_and_trains_only_assistant_completion() -> None:
    example = SFTExample.from_dict({
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "state"},
            {"role": "assistant", "content": "action"},
        ]
    })
    row = tokenize_example(FakeTokenizer(), example, max_sequence_tokens=10)
    assert row["input_ids"] == [1, 2, 3, 4, 5]
    assert row["labels"] == [-100, -100, -100, 4, 5]


def test_sft_rejects_multi_turn_or_non_assistant_targets() -> None:
    with pytest.raises(ValueError):
        SFTExample.from_dict({"messages": [
            {"role": "user", "content": "state"},
            {"role": "user", "content": "not a target"},
        ]})
    with pytest.raises(ValueError):
        SFTExample.from_dict({"messages": [
            {"role": "user", "content": "one"},
            {"role": "assistant", "content": "old"},
            {"role": "user", "content": "two"},
            {"role": "assistant", "content": "new"},
        ]})


def test_sft_jsonl_loader_only_reads_prepared_messages(tmp_path) -> None:
    path = tmp_path / "sft.jsonl"
    path.write_text(json.dumps({"messages": [
        {"role": "user", "content": "state"},
        {"role": "assistant", "content": "action"},
    ]}) + "\n", encoding="utf-8")
    assert len(load_sft_examples(path)) == 1

