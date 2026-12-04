"""Parsing and validation for one joint VAMR action."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from ..config import InferenceConfig
from ..types import PolicyAction, Question, ToolCall, ToolName


@dataclass(frozen=True)
class ValidatedAction:
    answers: Mapping[str, str]
    calls: tuple[ToolCall, ...]
    violations: tuple[str, ...]


def _action_json(text: str) -> tuple[str, str]:
    start_tag = "<action>"
    end_tag = "</action>"
    if start_tag in text and end_tag in text:
        start = text.rfind(start_tag)
        end = text.find(end_tag, start)
        return text[:start].strip(), text[start + len(start_tag):end].strip()
    stripped = text.strip()
    if stripped.startswith("```json") and stripped.endswith("```"):
        return "", stripped[7:-3].strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        return "", stripped
    raise ValueError("policy response must contain <action>...</action> JSON")


def parse_policy_response(text: str) -> PolicyAction:
    reasoning, payload = _action_json(text)
    value = json.loads(payload)
    if not isinstance(value, dict):
        raise ValueError("action payload must be a JSON object")
    return PolicyAction.from_dict(value, reasoning=reasoning)


class ActionProtocol:
    def __init__(
        self,
        questions: Sequence[Question],
        *,
        duration_s: float,
        config: InferenceConfig,
    ) -> None:
        self.questions = {question.qid: question for question in questions}
        self.duration_s = float(duration_s)
        self.config = config.validate()
        self._attempted: set[tuple[Any, ...]] = set()
        self._visual_history: dict[str, list[tuple[float, float]]] = {
            qid: [] for qid in self.questions
        }

    def validate(
        self,
        action: PolicyAction,
        *,
        active_qids: Sequence[str],
    ) -> ValidatedAction:
        active = set(active_qids)
        violations: list[str] = []
        answers: dict[str, str] = {}
        for qid, option in action.answers:
            if qid not in active:
                violations.append(f"answer qid is not active: {qid}")
            elif qid in answers:
                violations.append(f"duplicate answer: {qid}")
            elif option not in self.questions[qid].options:
                violations.append(f"answer option is not listed: {qid}")
            else:
                answers[qid] = option

        accepted_calls: list[ToolCall] = []
        seen_this_action: set[tuple[Any, ...]] = set()
        for call in action.tool_calls[: self.config.max_tool_calls]:
            reason = self._call_error(call, active=active, answered=set(answers))
            fingerprint = call.fingerprint()
            if not reason and (
                fingerprint in self._attempted or fingerprint in seen_this_action
            ):
                reason = "duplicate tool call"
            if reason:
                violations.append(f"{call.tool.value}: {reason}")
                continue
            seen_this_action.add(fingerprint)
            accepted_calls.append(call)
        if len(action.tool_calls) > self.config.max_tool_calls:
            violations.append("tool call limit exceeded")
        return ValidatedAction(answers, tuple(accepted_calls), tuple(violations))

    def record_execution(self, call: ToolCall, *, successful: bool = True) -> None:
        if successful:
            self._attempted.add(call.fingerprint())
        if successful and call.tool != ToolName.ASR:
            for qid in call.target_qids:
                self._visual_history[qid].append((call.start_s, call.end_s))

    def _call_error(
        self,
        call: ToolCall,
        *,
        active: set[str],
        answered: set[str],
    ) -> str:
        if call.start_s < 0 or call.end_s <= call.start_s:
            return "invalid time interval"
        if call.end_s > self.duration_s + 1e-6:
            return "time interval exceeds video duration"
        span = call.end_s - call.start_s
        if call.tool == ToolName.ASR:
            if call.target_qids or call.frame_count is not None:
                return "ASR accepts only start_s and end_s"
            if span > self.config.asr_max_span_s:
                return "ASR interval is too long"
            return ""

        if not call.target_qids:
            return "visual call requires target_qids"
        if len(set(call.target_qids)) != len(call.target_qids):
            return "duplicate target_qids"
        if any(qid not in active for qid in call.target_qids):
            return "visual target is not active"
        if any(qid in answered for qid in call.target_qids):
            return "cannot answer and retrieve the same question"
        if call.tool == ToolName.QA_INSPECTOR:
            if call.frame_count not in self.config.visual_frame_counts:
                return "invalid frame_count"
            return ""
        if call.frame_count is not None:
            return "fine_grained_qa does not accept frame_count"
        if span > self.config.fine_grained_max_span_s:
            return "fine-grained interval is too long"
        for qid in call.target_qids:
            if not any(
                start <= call.start_s + 1e-6 and end >= call.end_s - 1e-6
                for start, end in self._visual_history[qid]
            ):
                return f"fine-grained interval was not previously inspected for {qid}"
        return ""
