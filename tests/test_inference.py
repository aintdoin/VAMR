from __future__ import annotations

import io
import json
import urllib.error

import pytest

from vamr.config import InferenceConfig
from vamr.inference import adapters
from vamr.inference.adapters import HTTPToolExecutor
from vamr.inference.engine import VAMRAgent
from vamr.inference.memory import LayeredMemory
from vamr.inference.protocol import ActionProtocol, parse_policy_response
from vamr.io import episode_row
from vamr.testing import DeterministicTools, ScriptedPolicy
from vamr.types import PolicyAction, Question, Task, ToolCall, ToolName, ToolObservation


def questions(count: int = 3) -> tuple[Question, ...]:
    return tuple(
        Question(f"q{index}", f"Question {index}?", ("A", "B", "C"), "A")
        for index in range(count)
    )


def task(count: int = 3) -> Task:
    return Task("video", "/video.mp4", 120.0, questions(count))


def test_shared_loop_refills_slots_in_input_order() -> None:
    actions = [
        PolicyAction(tool_calls=(ToolCall(
            ToolName.QA_INSPECTOR, 0, 30, ("q0", "q1"), 30,
        ),)),
        PolicyAction(answers=(("q0", "A"), ("q1", "A"))),
        PolicyAction(answers=(("q2", "A"),)),
    ]
    result = VAMRAgent(
        ScriptedPolicy(actions),
        DeterministicTools(),
        InferenceConfig(active_window=2),
    ).run(task())

    assert result.final_answers == {"q0": "A", "q1": "A", "q2": "A"}
    assert result.unresolved_qids == ()
    assert [trace.active_qids for trace in result.traces] == [
        ("q0", "q1"), ("q0", "q1"), ("q2",),
    ]
    assert result.traces[0].served_qids == ("q0", "q1")


def test_unsubmitted_question_is_unresolved_and_zero_reward() -> None:
    config = InferenceConfig(
        active_window=1, max_rounds_floor=1, rounds_per_question=1,
    )
    result = VAMRAgent(
        ScriptedPolicy([PolicyAction()]), DeterministicTools(), config,
    ).run(task(1))

    assert result.final_answers == {}
    assert result.unresolved_qids == ("q0",)
    assert result.rewards(task(1).questions) == {"q0": 0.0}
    assert len(result.traces) == 1


def test_successful_asr_is_attributed_to_every_active_question() -> None:
    config = InferenceConfig(
        active_window=2, max_rounds_floor=1, rounds_per_question=1,
    )
    actions = [
        PolicyAction(tool_calls=(ToolCall(ToolName.ASR, 0, 30),)),
        PolicyAction(answers=(("q0", "A"), ("q1", "A"))),
    ]
    result = VAMRAgent(
        ScriptedPolicy(actions), DeterministicTools(), config,
    ).run(task(2))
    assert result.traces[0].served_qids == ("q0", "q1")


def test_failed_tool_is_not_attributed() -> None:
    config = InferenceConfig(
        active_window=1, max_rounds_floor=1, rounds_per_question=1,
    )
    action = PolicyAction(tool_calls=(ToolCall(
        ToolName.QA_INSPECTOR, 0, 30, ("q0",), 30,
    ),))
    result = VAMRAgent(
        ScriptedPolicy([action]),
        DeterministicTools(fail_tools=[ToolName.QA_INSPECTOR]),
        config,
    ).run(task(1))
    assert result.traces[0].served_qids == ()
    assert result.traces[0].observations[0].error


def test_opening_survey_is_off_by_default_and_never_adds_a_round() -> None:
    direct = PolicyAction(answers=(("q0", "A"),))
    tools_off = DeterministicTools()
    off = VAMRAgent(
        ScriptedPolicy([direct]), tools_off, InferenceConfig(active_window=1),
    ).run(task(1))
    tools_on = DeterministicTools()
    on = VAMRAgent(
        ScriptedPolicy([direct]), tools_on,
        InferenceConfig(active_window=1, opening_survey=True),
    ).run(task(1))

    assert not off.opening_survey_used and tools_off.calls == []
    assert on.opening_survey_used and len(tools_on.calls) == 1
    assert len(off.traces) == len(on.traces) == 1
    assert on.visual_frames == 150


def test_memory_consolidates_only_when_an_answer_is_accepted() -> None:
    memory = LayeredMemory(questions(2), active_window=1)
    call = ToolCall(ToolName.QA_INSPECTOR, 0, 30, ("q0",), 30)
    memory.append(ToolObservation(
        call=call, story="shared", per_question={"q0": "clue"},
    ))
    assert memory.story == [] and len(memory.temp) == 1
    promoted = memory.commit_and_rotate({"q0": "A"})
    assert memory.story == ["shared"] and memory.temp == []
    assert promoted == ("q1",) and memory.active_qids() == ("q1",)


def test_protocol_filters_invalid_components_and_keeps_valid_siblings() -> None:
    qs = questions(2)
    protocol = ActionProtocol(qs, duration_s=120, config=InferenceConfig())
    action = PolicyAction(
        answers=(("q0", "A"), ("missing", "A")),
        tool_calls=(
            ToolCall(ToolName.QA_INSPECTOR, 0, 30, ("q1",), 30),
            ToolCall(ToolName.ASR, 0, 100),
        ),
    )
    verdict = protocol.validate(action, active_qids=("q0", "q1"))
    assert verdict.answers == {"q0": "A"}
    assert len(verdict.calls) == 1 and verdict.calls[0].target_qids == ("q1",)
    assert len(verdict.violations) == 2


def test_fine_grained_call_requires_a_previously_inspected_parent_window() -> None:
    protocol = ActionProtocol(questions(1), duration_s=120, config=InferenceConfig())
    fine = ToolCall(ToolName.FINE_GRAINED_QA, 10, 20, ("q0",))
    assert not protocol.validate(
        PolicyAction(tool_calls=(fine,)), active_qids=("q0",),
    ).calls
    broad = ToolCall(ToolName.QA_INSPECTOR, 0, 30, ("q0",), 30)
    protocol.record_execution(broad)
    assert protocol.validate(
        PolicyAction(tool_calls=(fine,)), active_qids=("q0",),
    ).calls == (fine,)


def test_failed_visual_call_does_not_unlock_fine_grained_retrieval() -> None:
    protocol = ActionProtocol(questions(1), duration_s=120, config=InferenceConfig())
    broad = ToolCall(ToolName.QA_INSPECTOR, 0, 30, ("q0",), 30)
    fine = ToolCall(ToolName.FINE_GRAINED_QA, 10, 20, ("q0",))
    protocol.record_execution(broad, successful=False)
    verdict = protocol.validate(
        PolicyAction(tool_calls=(fine,)), active_qids=("q0",),
    )
    assert verdict.calls == ()
    assert "not previously inspected" in verdict.violations[0]


def test_parser_keeps_valid_components_when_one_tool_is_malformed() -> None:
    action = parse_policy_response(
        '<think>reason</think><action>{"answers":[{"qid":"q0","option":"A"}],'
        '"tool_calls":[{"tool":"bad"},{"tool":"asr","start_s":0,"end_s":5}]}'
        '</action>'
    )
    assert action.reasoning == "<think>reason</think>"
    assert action.answers == (("q0", "A"),)
    assert len(action.tool_calls) == 1 and action.tool_calls[0].tool == ToolName.ASR


def test_visual_frames_come_from_tool_observations() -> None:
    config = InferenceConfig(
        active_window=1, max_rounds_floor=3, rounds_per_question=1,
    )
    actions = [
        PolicyAction(tool_calls=(ToolCall(
            ToolName.QA_INSPECTOR, 0, 30, ("q0",), 30,
        ),)),
        PolicyAction(tool_calls=(ToolCall(
            ToolName.FINE_GRAINED_QA, 10, 20, ("q0",),
        ),)),
        PolicyAction(answers=(("q0", "A"),)),
    ]
    result = VAMRAgent(
        ScriptedPolicy(actions), DeterministicTools(), config,
    ).run(task(1))
    assert result.visual_frames == 46


@pytest.mark.parametrize(
    ("call", "observation", "message"),
    [
        (
            ToolCall(ToolName.QA_INSPECTOR, 0, 30, ("q0",), 30),
            ToolObservation(
                ToolCall(ToolName.QA_INSPECTOR, 0, 30, ("q0",), 30),
                processed_frames=30,
            ),
            "missing=['q0']",
        ),
        (
            ToolCall(ToolName.QA_INSPECTOR, 0, 30, ("q0",), 30),
            ToolObservation(
                ToolCall(ToolName.QA_INSPECTOR, 0, 30, ("q0",), 30),
                story="content", per_question={"q1": "foreign"},
                processed_frames=30,
            ),
            "unexpected=['q1']",
        ),
        (
            ToolCall(ToolName.ASR, 0, 30),
            ToolObservation(ToolCall(ToolName.ASR, 0, 30)),
            "empty transcript",
        ),
    ],
)
def test_tool_result_validation_rejects_invalid_payloads(
    call: ToolCall,
    observation: ToolObservation,
    message: str,
) -> None:
    validated = VAMRAgent._validated_observation(call, observation)
    assert not validated.successful
    assert message in validated.error


def test_visual_result_requires_exact_nonempty_target_clues() -> None:
    call = ToolCall(ToolName.QA_INSPECTOR, 0, 30, ("q0", "q1"), 30)
    missing = VAMRAgent._validated_observation(call, ToolObservation(
        call=call, story="shared", per_question={"q0": "clue"},
        processed_frames=30,
    ))
    empty = VAMRAgent._validated_observation(call, ToolObservation(
        call=call, story="shared", per_question={"q0": "clue", "q1": ""},
        processed_frames=30,
    ))
    assert "missing=['q1']" in missing.error
    assert "empty clues" in empty.error


def test_http_tool_executor_reads_processed_frames(monkeypatch) -> None:
    monkeypatch.setattr(adapters, "_post_json", lambda *args, **kwargs: {
        "story": "content",
        "per_question": {"q0": "clue"},
        "processed_frames": 47,
    })
    call = ToolCall(ToolName.QA_INSPECTOR, 0, 30, ("q0",), 30)
    result = HTTPToolExecutor(base_url="http://tools").execute(
        task(1), call, questions(1),
    )
    assert result.processed_frames == 47


def test_round_budget_uses_valid_rounds_with_bounded_retries() -> None:
    config = InferenceConfig(
        active_window=1, max_rounds_floor=1, rounds_per_question=1,
        max_format_retries=2, max_service_retries=2,
    )
    malformed = "not an action"
    failed_call = PolicyAction(tool_calls=(ToolCall(
        ToolName.QA_INSPECTOR, 0, 30, ("q0",), 30,
    ),))
    result = VAMRAgent(
        ScriptedPolicy([
            malformed,
            failed_call,
            PolicyAction(answers=(("q0", "A"),)),
        ]),
        DeterministicTools(fail_tools=[ToolName.QA_INSPECTOR]),
        config,
    ).run(task(1))
    row = result.to_dict()
    assert row["policy_attempts"] == 3
    assert row["rounds"] == 1
    assert row["valid_rounds"] == 1
    assert row["format_retries"] == 1
    assert row["service_retries"] == 1
    assert row["excluded_round_attempts"] == 2
    assert [trace["counts_toward_rounds"] for trace in row["traces"]] == [
        False, False, True,
    ]
    assert [trace["has_service_failure"] for trace in row["traces"]] == [
        False, True, False,
    ]


def test_answer_round_remains_valid_when_a_sibling_tool_fails() -> None:
    action = PolicyAction(
        answers=(("q0", "A"),),
        tool_calls=(ToolCall(
            ToolName.QA_INSPECTOR, 0, 30, ("q1",), 30,
        ),),
    )
    result = VAMRAgent(
        ScriptedPolicy([action]),
        DeterministicTools(fail_tools=[ToolName.QA_INSPECTOR]),
        InferenceConfig(
            active_window=2, max_rounds_floor=1, rounds_per_question=1,
        ),
    ).run(task(2))
    assert result.final_answers == {"q0": "A"}
    assert result.traces[0].counts_toward_rounds
    assert result.service_retries == 0
    assert result.traces[0].has_service_failure


def test_retry_limit_stops_an_episode_without_consuming_round_budget() -> None:
    failed = PolicyAction(tool_calls=(ToolCall(
        ToolName.QA_INSPECTOR, 0, 30, ("q0",), 30,
    ),))
    result = VAMRAgent(
        ScriptedPolicy([failed, failed, PolicyAction(answers=(("q0", "A"),))]),
        DeterministicTools(fail_tools=[ToolName.QA_INSPECTOR]),
        InferenceConfig(
            active_window=1, max_rounds_floor=1, rounds_per_question=1,
            max_service_retries=2,
        ),
    ).run(task(1))
    assert result.reasoning_rounds == 0
    assert result.service_retries == 2
    assert len(result.traces) == 2


def test_unlabelled_inference_has_null_accuracy_and_no_rewards() -> None:
    question = Question("q", "Question?", ("A", "B"))
    unlabeled = Task("v", "/v.mp4", 10, (question,))
    result = VAMRAgent(
        ScriptedPolicy([PolicyAction(answers=(("q", "A"),))]),
        DeterministicTools(),
        InferenceConfig(active_window=1, max_rounds_floor=1),
    ).run(unlabeled)
    row = episode_row(unlabeled, result)
    assert row["accuracy"] is None
    assert row["scored_questions"] == 0
    assert row["rewards"] == {}


def test_http_retry_uses_exponential_backoff(monkeypatch) -> None:
    attempts = 0
    sleeps: list[float] = []

    def urlopen(_request, *, timeout):
        nonlocal attempts
        del timeout
        attempts += 1
        if attempts < 3:
            raise urllib.error.URLError("temporary")
        return io.BytesIO(json.dumps({"ok": True}).encode())

    monkeypatch.setattr(adapters.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(adapters.time, "sleep", sleeps.append)
    result = adapters._post_json(
        "http://service", {}, max_retries=3,
        retry_initial_delay_s=0.5, retry_max_delay_s=10,
    )
    assert result == {"ok": True}
    assert attempts == 3
    assert sleeps == [0.5, 1.0]


def test_http_retry_does_not_retry_nontransient_4xx(monkeypatch) -> None:
    attempts = 0

    def urlopen(request, *, timeout):
        nonlocal attempts
        del timeout
        attempts += 1
        raise urllib.error.HTTPError(
            request.full_url, 400, "bad request", {}, io.BytesIO(b"bad"),
        )

    monkeypatch.setattr(adapters.urllib.request, "urlopen", urlopen)
    with pytest.raises(RuntimeError, match="HTTP 400"):
        adapters._post_json(
            "http://service", {}, max_retries=3,
            retry_initial_delay_s=0, retry_max_delay_s=0,
        )
    assert attempts == 1
