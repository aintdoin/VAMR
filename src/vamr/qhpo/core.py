"""Pure QHPO reward, question-level GAE, and round-alignment logic."""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import Mapping, Sequence

from ..types import EpisodeResult, RoundTrace, Task


ValueKey = tuple[str, int, str]


@dataclass(frozen=True)
class CriticExample:
    video_id: str
    round_index: int
    qid: str
    prompt_ids: tuple[int, ...]
    target: float


@dataclass(frozen=True)
class ActorSample:
    video_id: str
    trace: RoundTrace
    advantage: float
    reference_logprobs: tuple[float, ...] = ()


def terminal_rewards(task: Task, result: EpisodeResult) -> dict[str, float]:
    """Final correctness only; unresolved questions necessarily receive zero."""
    return result.rewards(task.questions)


def build_critic_examples(task: Task, result: EpisodeResult) -> list[CriticExample]:
    """Every active question state is supervised directly with terminal R_i."""
    rewards = terminal_rewards(task, result)
    examples: list[CriticExample] = []
    for trace in result.traces:
        if not trace.valid_round or not trace.decision.prompt_ids:
            continue
        for qid in trace.active_qids:
            examples.append(CriticExample(
                video_id=result.video_id,
                round_index=trace.round_index,
                qid=qid,
                prompt_ids=trace.decision.prompt_ids,
                target=float(rewards[qid]),
            ))
    return examples


def compute_question_advantages(
    task: Task,
    result: EpisodeResult,
    values: Mapping[ValueKey, float],
    *,
    gamma: float = 1.0,
    gae_lambda: float = 0.95,
) -> dict[ValueKey, float]:
    """Compute sparse-terminal GAE independently for every question horizon."""
    rewards = terminal_rewards(task, result)
    by_qid: dict[str, list[RoundTrace]] = {}
    for trace in result.traces:
        if not trace.valid_round:
            continue
        for qid in trace.active_qids:
            by_qid.setdefault(qid, []).append(trace)

    advantages: dict[ValueKey, float] = {}
    for qid, traces in by_qid.items():
        gae = 0.0
        for index in range(len(traces) - 1, -1, -1):
            trace = traces[index]
            key = (result.video_id, trace.round_index, qid)
            value = float(values[key])
            terminal = index == len(traces) - 1
            reward = float(rewards[qid]) if terminal else 0.0
            next_value = 0.0 if terminal else float(values[
                (result.video_id, traces[index + 1].round_index, qid)
            ])
            delta = reward + gamma * next_value - value
            gae = delta + gamma * gae_lambda * (0.0 if terminal else gae)
            advantages[key] = gae
    return advantages


def normalize_advantages(
    advantages: Sequence[Mapping[ValueKey, float]],
    *,
    epsilon: float = 1e-8,
) -> list[dict[ValueKey, float]]:
    flat = [float(value) for mapping in advantages for value in mapping.values()]
    if not flat:
        return [dict(mapping) for mapping in advantages]
    mean = sum(flat) / len(flat)
    variance = sum((value - mean) ** 2 for value in flat) / len(flat)
    std = sqrt(variance)
    if std <= epsilon:
        return [dict(mapping) for mapping in advantages]
    return [
        {key: (float(value) - mean) / (std + epsilon) for key, value in mapping.items()}
        for mapping in advantages
    ]


def aggregate_round_advantages(
    result: EpisodeResult,
    question_advantages: Mapping[ValueKey, float],
    *,
    epsilon: float = 1e-12,
) -> list[ActorSample]:
    """Average served question advantages into one scalar for the full response."""
    samples: list[ActorSample] = []
    for trace in result.traces:
        if not trace.valid_round:
            continue
        served_values = [
            float(question_advantages[(result.video_id, trace.round_index, qid)])
            for qid in trace.served_qids
            if (result.video_id, trace.round_index, qid) in question_advantages
            and abs(question_advantages[(result.video_id, trace.round_index, qid)]) > epsilon
        ]
        if not served_values or not trace.decision.response_ids:
            continue
        samples.append(ActorSample(
            video_id=result.video_id,
            trace=trace,
            advantage=sum(served_values) / len(served_values),
        ))
    return samples


def has_tool_failure(result: EpisodeResult) -> bool:
    return any(trace.has_service_failure for trace in result.traces)
