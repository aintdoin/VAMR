"""Dependency-free public schemas shared by inference, SFT, and QHPO."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Sequence


class ToolName(str, Enum):
    QA_INSPECTOR = "qa_inspector"
    FINE_GRAINED_QA = "fine_grained_qa"
    ASR = "asr"


@dataclass(frozen=True)
class Question:
    qid: str
    text: str
    options: tuple[str, ...]
    gold: str | None = None

    def __post_init__(self) -> None:
        if not self.qid or not self.text:
            raise ValueError("question qid and text are required")
        if len(self.options) < 2 or len(set(self.options)) != len(self.options):
            raise ValueError(f"question {self.qid} needs distinct answer options")
        if self.gold is not None and self.gold not in self.options:
            raise ValueError(f"gold answer for {self.qid} is not a listed option")

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "Question":
        return cls(
            qid=str(value.get("qid") or ""),
            text=str(value.get("text") or ""),
            options=tuple(str(item) for item in value.get("options") or ()),
            gold=None if value.get("gold") is None else str(value["gold"]),
        )


@dataclass(frozen=True)
class Task:
    video_id: str
    video_path: str
    duration_s: float
    questions: tuple[Question, ...]

    def __post_init__(self) -> None:
        if not self.video_id or not self.video_path:
            raise ValueError("video_id and video_path are required")
        if self.duration_s <= 0:
            raise ValueError("duration_s must be positive")
        qids = [question.qid for question in self.questions]
        if not qids or len(set(qids)) != len(qids):
            raise ValueError("task must contain questions with unique qids")

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "Task":
        return cls(
            video_id=str(value.get("video_id") or ""),
            video_path=str(value.get("video_path") or ""),
            duration_s=float(value.get("duration_s") or 0),
            questions=tuple(
                Question.from_dict(item) for item in value.get("questions") or ()
            ),
        )


@dataclass(frozen=True)
class ToolCall:
    tool: ToolName
    start_s: float
    end_s: float
    target_qids: tuple[str, ...] = ()
    frame_count: int | None = None

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ToolCall":
        try:
            tool = ToolName(str(value.get("tool") or ""))
        except ValueError as exc:
            raise ValueError(f"unknown tool: {value.get('tool')!r}") from exc
        return cls(
            tool=tool,
            start_s=float(value.get("start_s")),
            end_s=float(value.get("end_s")),
            target_qids=tuple(str(item) for item in value.get("target_qids") or ()),
            frame_count=(
                None if value.get("frame_count") is None
                else int(value["frame_count"])
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        value: dict[str, Any] = {
            "tool": self.tool.value,
            "start_s": self.start_s,
            "end_s": self.end_s,
        }
        if self.target_qids:
            value["target_qids"] = list(self.target_qids)
        if self.frame_count is not None:
            value["frame_count"] = self.frame_count
        return value

    def fingerprint(self) -> tuple[Any, ...]:
        return (
            self.tool.value,
            round(self.start_s, 3),
            round(self.end_s, 3),
            self.target_qids,
            self.frame_count,
        )


@dataclass(frozen=True)
class PolicyAction:
    reasoning: str = ""
    answers: tuple[tuple[str, str], ...] = ()
    tool_calls: tuple[ToolCall, ...] = ()

    @classmethod
    def from_dict(cls, value: Mapping[str, Any], *, reasoning: str = "") -> "PolicyAction":
        answers = []
        for item in value.get("answers") or ():
            if isinstance(item, Mapping):
                answers.append((
                    str(item.get("qid") or ""),
                    str(item.get("option") or ""),
                ))
        calls = []
        for item in value.get("tool_calls") or ():
            if not isinstance(item, Mapping):
                continue
            try:
                calls.append(ToolCall.from_dict(item))
            except (TypeError, ValueError):
                continue
        return cls(reasoning=reasoning, answers=tuple(answers), tool_calls=tuple(calls))

    def to_dict(self) -> dict[str, Any]:
        return {
            "reasoning": self.reasoning,
            "answers": [
                {"qid": qid, "option": option} for qid, option in self.answers
            ],
            "tool_calls": [call.to_dict() for call in self.tool_calls],
        }


@dataclass(frozen=True)
class PolicyDecision:
    action: PolicyAction
    raw_response: str
    prompt_ids: tuple[int, ...] = ()
    response_ids: tuple[int, ...] = ()
    old_logprobs: tuple[float, ...] = ()
    format_error: str = ""


@dataclass(frozen=True)
class ToolObservation:
    call: ToolCall
    story: str = ""
    per_question: Mapping[str, str] = field(default_factory=dict)
    transcript: str = ""
    processed_frames: int = 0
    error: str = ""
    duplicate: bool = False

    def __post_init__(self) -> None:
        if self.processed_frames < 0:
            raise ValueError("processed_frames must be non-negative")

    @property
    def successful(self) -> bool:
        return not self.error and not self.duplicate

    def to_dict(self) -> dict[str, Any]:
        return {
            "call": self.call.to_dict(),
            "story": self.story,
            "per_question": dict(self.per_question),
            "transcript": self.transcript,
            "processed_frames": self.processed_frames,
            "error": self.error,
            "duplicate": self.duplicate,
            "successful": self.successful,
        }


@dataclass(frozen=True)
class RoundTrace:
    round_index: int
    active_qids: tuple[str, ...]
    decision: PolicyDecision
    accepted_answers: Mapping[str, str]
    executed_calls: tuple[ToolCall, ...]
    observations: tuple[ToolObservation, ...]
    served_qids: tuple[str, ...]
    violations: tuple[str, ...] = ()
    valid_round: bool = True
    format_retry: bool = False
    service_retry: bool = False

    @property
    def counts_toward_rounds(self) -> bool:
        return self.valid_round

    @property
    def has_service_failure(self) -> bool:
        return any(not observation.successful for observation in self.observations)

    def to_dict(self) -> dict[str, Any]:
        return {
            "round_index": self.round_index,
            "active_qids": list(self.active_qids),
            "action": self.decision.action.to_dict(),
            "raw_response": self.decision.raw_response,
            "format_error": self.decision.format_error,
            "accepted_answers": dict(self.accepted_answers),
            "executed_calls": [call.to_dict() for call in self.executed_calls],
            "observations": [item.to_dict() for item in self.observations],
            "served_qids": list(self.served_qids),
            "violations": list(self.violations),
            "counts_toward_rounds": self.counts_toward_rounds,
            "has_service_failure": self.has_service_failure,
            "format_retry": self.format_retry,
            "service_retry": self.service_retry,
        }


@dataclass(frozen=True)
class EpisodeResult:
    video_id: str
    final_answers: Mapping[str, str]
    unresolved_qids: tuple[str, ...]
    traces: tuple[RoundTrace, ...]
    opening_survey_used: bool = False
    visual_frames: int = 0

    @property
    def reasoning_rounds(self) -> int:
        return sum(trace.counts_toward_rounds for trace in self.traces)

    @property
    def format_retries(self) -> int:
        return sum(trace.format_retry for trace in self.traces)

    @property
    def service_retries(self) -> int:
        return sum(trace.service_retry for trace in self.traces)

    def rewards(self, questions: Sequence[Question]) -> dict[str, float]:
        return {
            question.qid: float(
                question.gold is not None
                and self.final_answers.get(question.qid) == question.gold
            )
            for question in questions
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "video_id": self.video_id,
            "final_answers": dict(self.final_answers),
            "unresolved_qids": list(self.unresolved_qids),
            "opening_survey_used": self.opening_survey_used,
            "visual_frames": self.visual_frames,
            "rounds": self.reasoning_rounds,
            "valid_rounds": self.reasoning_rounds,
            "policy_attempts": len(self.traces),
            "format_retries": self.format_retries,
            "service_retries": self.service_retries,
            "excluded_round_attempts": self.format_retries + self.service_retries,
            "traces": [trace.to_dict() for trace in self.traces],
        }
