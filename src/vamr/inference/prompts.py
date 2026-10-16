"""Controller prompt for the public VAMR action interface."""

from __future__ import annotations

import json
from typing import Any, Mapping, Sequence


SYSTEM_PROMPT = """You are the policy for a shared multi-question video agent.
Reason from the public memory, then emit exactly one <action> JSON object.
The action has two lists:
{"answers":[{"qid":"...","option":"exact listed option"}],"tool_calls":[...]}
Visual calls use tool=qa_inspector or fine_grained_qa, start_s, end_s,
target_qids, and frame_count for qa_inspector. ASR calls use tool=asr,
start_s, and end_s only. You may answer several questions and issue several
tool calls in the same round. Never target or answer a question outside the
active window. Do not emit an answer and a tool call for the same question in
one action. Copy answer options exactly."""


def controller_messages(state: Mapping[str, Any]) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": json.dumps(state, ensure_ascii=False, separators=(",", ":")),
        },
    ]


def messages_to_dicts(messages: Sequence[Mapping[str, str]]) -> list[dict[str, str]]:
    return [
        {"role": str(item["role"]), "content": str(item["content"])}
        for item in messages
    ]

