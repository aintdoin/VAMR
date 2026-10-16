"""Layered memory with event-driven deterministic consolidation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from ..types import Question, ToolObservation


@dataclass
class QuestionState:
    question: Question
    active: bool = False
    answer: str | None = None


class LayeredMemory:
    """Shared story, per-question clues, and a temporary observation buffer."""

    def __init__(self, questions: Sequence[Question], *, active_window: int) -> None:
        if active_window < 1:
            raise ValueError("active_window must be positive")
        self.active_window = active_window
        self.order = tuple(question.qid for question in questions)
        self.states = {question.qid: QuestionState(question) for question in questions}
        self.story: list[str] = []
        self.clues: dict[str, list[str]] = {qid: [] for qid in self.order}
        self.temp: list[ToolObservation] = []
        self._activate_from_backlog()

    def active_qids(self) -> tuple[str, ...]:
        return tuple(
            qid for qid in self.order
            if self.states[qid].active and self.states[qid].answer is None
        )

    def backlog_qids(self) -> tuple[str, ...]:
        return tuple(
            qid for qid in self.order
            if not self.states[qid].active and self.states[qid].answer is None
        )

    def unresolved_qids(self) -> tuple[str, ...]:
        return tuple(qid for qid in self.order if self.states[qid].answer is None)

    def final_answers(self) -> dict[str, str]:
        return {
            qid: state.answer
            for qid, state in self.states.items()
            if state.answer is not None
        }

    def append(self, observation: ToolObservation) -> None:
        if observation.successful:
            self.temp.append(observation)

    def commit_and_rotate(self, answers: Mapping[str, str]) -> tuple[str, ...]:
        """Accept answers, consolidate once, then refill slots in input order."""
        accepted: list[str] = []
        for qid, option in answers.items():
            state = self.states.get(qid)
            if state is None or not state.active or state.answer is not None:
                continue
            if option not in state.question.options:
                continue
            state.answer = option
            accepted.append(qid)
        if not accepted:
            return ()

        self.consolidate(completed_qids=accepted)
        for qid in accepted:
            self.states[qid].active = False
            self.clues.pop(qid, None)
        return self._activate_from_backlog()

    def consolidate(self, *, completed_qids: Sequence[str] = ()) -> None:
        """Deterministically fold the temporary suffix into persistent layers."""
        completed = set(completed_qids)
        for observation in self.temp:
            shared = observation.story.strip() or observation.transcript.strip()
            if shared and shared not in self.story:
                self.story.append(shared)
            for qid, clue in observation.per_question.items():
                text = str(clue).strip()
                if qid in completed or qid not in self.clues or not text:
                    continue
                if text not in self.clues[qid]:
                    self.clues[qid].append(text)
        self.temp.clear()

    def public_state(self, *, duration_s: float) -> dict[str, Any]:
        active = self.active_qids()
        return {
            "video_duration_s": duration_s,
            "active_questions": [
                {
                    "qid": qid,
                    "text": self.states[qid].question.text,
                    "options": list(self.states[qid].question.options),
                    "clues": list(self.clues.get(qid, ())),
                }
                for qid in active
            ],
            "shared_story": list(self.story),
            "temporary_observations": [item.to_dict() for item in self.temp],
        }

    def _activate_from_backlog(self) -> tuple[str, ...]:
        free = self.active_window - len(self.active_qids())
        promoted: list[str] = []
        if free <= 0:
            return ()
        for qid in self.order:
            state = self.states[qid]
            if state.answer is None and not state.active:
                state.active = True
                promoted.append(qid)
                if len(promoted) == free:
                    break
        return tuple(promoted)

