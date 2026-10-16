"""Narrow integration interfaces for controller and perception implementations."""

from __future__ import annotations

from typing import Mapping, Protocol, Sequence

from ..types import PolicyDecision, Question, Task, ToolCall, ToolObservation


class Policy(Protocol):
    def act(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        active_qids: Sequence[str],
    ) -> PolicyDecision:
        """Generate one reasoning trace and one joint action."""


class ToolExecutor(Protocol):
    def execute(
        self,
        task: Task,
        call: ToolCall,
        questions: Sequence[Question],
    ) -> ToolObservation:
        """Execute one already validated tool call."""

