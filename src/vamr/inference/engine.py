"""The canonical shared VAMR inference loop."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Sequence

from ..config import InferenceConfig
from ..types import (
    EpisodeResult,
    PolicyDecision,
    Question,
    RoundTrace,
    Task,
    ToolCall,
    ToolName,
    ToolObservation,
)
from .interfaces import Policy, ToolExecutor
from .memory import LayeredMemory
from .prompts import controller_messages
from .protocol import ActionProtocol


class VAMRAgent:
    def __init__(
        self,
        policy: Policy,
        tools: ToolExecutor,
        config: InferenceConfig | None = None,
    ) -> None:
        self.policy = policy
        self.tools = tools
        self.config = (config or InferenceConfig()).validate()

    def run(self, task: Task) -> EpisodeResult:
        memory = LayeredMemory(task.questions, active_window=self.config.active_window)
        protocol = ActionProtocol(
            task.questions, duration_s=task.duration_s, config=self.config,
        )
        traces: list[RoundTrace] = []
        visual_frames = 0

        if self.config.opening_survey:
            survey = ToolCall(
                tool=ToolName.QA_INSPECTOR,
                start_s=0.0,
                end_s=task.duration_s,
                target_qids=(),
                frame_count=self.config.survey_frames,
            )
            observation = self.tools.execute(task, survey, ())
            memory.append(observation)
            if observation.successful:
                visual_frames += self.config.survey_frames

        budget = self.config.rounds_for(len(task.questions))
        for round_index in range(budget):
            active = memory.active_qids()
            if not active:
                break
            state = memory.public_state(duration_s=task.duration_s)
            decision = self.policy.act(
                controller_messages(state), active_qids=active,
            )
            validated = protocol.validate(decision.action, active_qids=active)
            observations = self._execute_calls(task, validated.calls)
            for call, observation in zip(validated.calls, observations):
                protocol.record_execution(call, successful=observation.successful)
                memory.append(observation)
                if observation.successful and call.tool != ToolName.ASR:
                    visual_frames += int(call.frame_count or 0)

            accepted = dict(validated.answers)
            served = set(accepted)
            for call, observation in zip(validated.calls, observations):
                if not observation.successful:
                    continue
                if call.tool == ToolName.ASR:
                    served.update(active)
                else:
                    served.update(call.target_qids)

            memory.commit_and_rotate(accepted)
            traces.append(RoundTrace(
                round_index=round_index,
                active_qids=tuple(active),
                decision=decision,
                accepted_answers=accepted,
                executed_calls=validated.calls,
                observations=tuple(observations),
                served_qids=tuple(qid for qid in active if qid in served),
                violations=validated.violations,
            ))
            if not memory.unresolved_qids():
                break

        return EpisodeResult(
            video_id=task.video_id,
            final_answers=memory.final_answers(),
            unresolved_qids=memory.unresolved_qids(),
            traces=tuple(traces),
            opening_survey_used=self.config.opening_survey,
            visual_frames=visual_frames,
        )

    def _execute_calls(
        self,
        task: Task,
        calls: Sequence[ToolCall],
    ) -> list[ToolObservation]:
        if not calls:
            return []
        by_qid = {question.qid: question for question in task.questions}

        def execute(call: ToolCall) -> ToolObservation:
            questions: tuple[Question, ...] = tuple(
                by_qid[qid] for qid in call.target_qids
            )
            try:
                result = self.tools.execute(task, call, questions)
            except Exception as exc:  # tool failure must not abort the trajectory
                return ToolObservation(
                    call=call, error=f"{type(exc).__name__}: {exc}",
                )
            if result.call != call:
                return ToolObservation(call=call, error="tool returned a mismatched call")
            return result

        workers = min(self.config.max_tool_calls, len(calls))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            return list(executor.map(execute, calls))
