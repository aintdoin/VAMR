from __future__ import annotations

from vamr.config import InferenceConfig
from vamr.inference.engine import VAMRAgent
from vamr.inference.memory import LayeredMemory
from vamr.inference.protocol import ActionProtocol, parse_policy_response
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
