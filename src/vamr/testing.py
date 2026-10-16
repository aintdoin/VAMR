"""Deterministic test doubles used by examples and contract tests."""

from __future__ import annotations

from collections import deque
from typing import Mapping, Sequence

from .inference.protocol import parse_policy_response
from .types import (
    PolicyAction,
    PolicyDecision,
    Question,
    Task,
    ToolCall,
    ToolName,
    ToolObservation,
)


class ScriptedPolicy:
    def __init__(self, actions: Sequence[PolicyAction | str]) -> None:
        self.actions = deque(actions)
        self.calls = 0

    def act(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        active_qids: Sequence[str],
    ) -> PolicyDecision:
        del messages, active_qids
        self.calls += 1
        if not self.actions:
            action = PolicyAction(reasoning="No scripted action remains.")
            raw = '<action>{"answers":[],"tool_calls":[]}</action>'
        else:
            item = self.actions.popleft()
            if isinstance(item, str):
                raw = item
                action = parse_policy_response(raw)
            else:
                action = item
                raw = "<action>{}</action>"
        return PolicyDecision(action=action, raw_response=raw)


class DeterministicTools:
    def __init__(self, *, fail_tools: Sequence[ToolName] = ()) -> None:
        self.fail_tools = set(fail_tools)
        self.calls: list[ToolCall] = []

    def execute(
        self,
        task: Task,
        call: ToolCall,
        questions: Sequence[Question],
    ) -> ToolObservation:
        del task
        self.calls.append(call)
        if call.tool in self.fail_tools:
            return ToolObservation(call=call, error="scripted tool failure")
        if call.tool == ToolName.ASR:
            return ToolObservation(call=call, transcript="scripted transcript")
        return ToolObservation(
            call=call,
            story=f"Observed {call.start_s:.1f}-{call.end_s:.1f}s.",
            per_question={
                question.qid: f"Evidence for {question.qid}."
                for question in questions
            },
        )

