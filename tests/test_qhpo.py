from __future__ import annotations

import pytest

from vamr.config import QHPOConfig
from vamr.qhpo.core import (
    aggregate_round_advantages,
    build_critic_examples,
    compute_question_advantages,
    has_tool_failure,
)
from vamr.types import (
    EpisodeResult,
    PolicyAction,
    PolicyDecision,
    Question,
    RoundTrace,
    Task,
    ToolCall,
    ToolName,
    ToolObservation,
)


def fixture() -> tuple[Task, EpisodeResult]:
    question = Question("q", "Question?", ("A", "B"), "A")
    task = Task("v", "/v.mp4", 10, (question,))
    traces = (
        RoundTrace(
            0, ("q",),
            PolicyDecision(PolicyAction(), "r0", (1,), (2, 3), (-0.2, -0.3)),
            {}, (), (), ("q",),
        ),
        RoundTrace(
            1, ("q",),
            PolicyDecision(
                PolicyAction(answers=(("q", "A"),)),
                "r1", (4,), (5, 6), (-0.4, -0.5),
            ),
            {"q": "A"}, (), (), ("q",),
        ),
    )
    result = EpisodeResult("v", {"q": "A"}, (), traces)
    return task, result


def test_question_gae_uses_terminal_reward_and_state_values() -> None:
    task, result = fixture()
    values = {("v", 0, "q"): 0.2, ("v", 1, "q"): 0.6}
    advantages = compute_question_advantages(task, result, values)
    assert advantages[("v", 1, "q")] == pytest.approx(0.4)
    assert advantages[("v", 0, "q")] == pytest.approx(0.78)


def test_critic_targets_direct_terminal_reward_at_every_active_state() -> None:
    task, result = fixture()
    examples = build_critic_examples(task, result)
    assert [example.target for example in examples] == [1.0, 1.0]


def test_round_alignment_uses_one_advantage_for_the_complete_response() -> None:
    _task, result = fixture()
    advantages = {("v", 0, "q"): 0.25, ("v", 1, "q"): 0.75}
    samples = aggregate_round_advantages(result, advantages)
    assert [sample.advantage for sample in samples] == [0.25, 0.75]
    assert samples[1].trace.decision.response_ids == (5, 6)


def test_unresolved_question_has_zero_critic_target() -> None:
    task, result = fixture()
    unresolved = EpisodeResult("v", {}, ("q",), result.traces[:1])
    assert [row.target for row in build_critic_examples(task, unresolved)] == [0.0]


def test_paper_qhpo_defaults_are_frozen() -> None:
    config = QHPOConfig("model", "tasks.jsonl", "out").validate()
    assert config.trajectories_per_update == 8
    assert config.minibatch_videos == 4
    assert config.ppo_epochs == 3
    assert config.actor_learning_rate == pytest.approx(1e-6)
    assert config.max_sequence_tokens == 40960
    assert config.normalize_advantages is False
    with pytest.raises(ValueError):
        QHPOConfig("model", "tasks.jsonl", "out", ppo_epochs=4).validate()
    with pytest.raises(ValueError):
        QHPOConfig("model", "tasks.jsonl", "out", gae_lambda=0.9).validate()
    with pytest.raises(ValueError):
        QHPOConfig(
            "model", "tasks.jsonl", "out", normalize_advantages=True,
        ).validate()


def test_duplicate_tool_observation_excludes_qhpo_trajectory() -> None:
    task, result = fixture()
    call = ToolCall(ToolName.ASR, 0, 5)
    trace = result.traces[0]
    failed = RoundTrace(
        trace.round_index,
        trace.active_qids,
        trace.decision,
        trace.accepted_answers,
        (call,),
        (ToolObservation(call=call, duplicate=True),),
        (),
    )
    assert has_tool_failure(EpisodeResult("v", {}, ("q",), (failed,)))


def test_qhpo_runtime_defaults_enable_memory_saving() -> None:
    config = QHPOConfig("model", "tasks.jsonl", "out").validate()
    assert config.gradient_checkpointing
    assert config.attention_implementation == "sdpa"
    assert config.distributed_backend == "ddp"
    assert config.gradient_accumulation_steps == 1
    assert config.resume_from_checkpoint is None
    with pytest.raises(ValueError):
        QHPOConfig(
            "model", "tasks.jsonl", "out", gradient_accumulation_steps=2,
        ).validate()


def test_format_retries_do_not_enter_qhpo_credit_sequences() -> None:
    task, result = fixture()
    retry = RoundTrace(
        0,
        ("q",),
        PolicyDecision(
            PolicyAction(), "bad", (9,), (10,), (-0.1,), format_error="invalid",
        ),
        {},
        (),
        (),
        (),
        valid_round=False,
        format_retry=True,
    )
    retried = EpisodeResult(
        result.video_id,
        result.final_answers,
        result.unresolved_qids,
        (retry, *result.traces),
    )
    examples = build_critic_examples(task, retried)
    assert [example.prompt_ids for example in examples] == [(1,), (4,)]
    values = {("v", 0, "q"): 0.2, ("v", 1, "q"): 0.6}
    advantages = compute_question_advantages(task, retried, values)
    assert advantages[("v", 0, "q")] == pytest.approx(0.78)
