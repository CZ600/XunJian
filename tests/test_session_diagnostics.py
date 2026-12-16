"""会话终止诊断(diagnose_session / observe_session_outcome)的单元测试。"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

from agentscope.message import (
    AssistantMsg,
    Msg,
    TextBlock,
    ToolCallBlock,
    ToolResultBlock,
    ToolResultState,
)
from agentscope.types import ReplyFinishedReason

from xunjianagent.runtime_observation import RuntimeObservation
from xunjianagent.session_diagnostics import (
    diagnose_session,
    observe_session_outcome,
    retry_guidance,
)

VERIFICATION_SUBMISSION_TOOLS = {"submit_risk_point"}
HYPOTHESIS_SUBMISSION_TOOLS = {"submit_risk_hypothesis"}


def _tool_message(
    name: str,
    *,
    ok: bool,
    call_id: str = "call-1",
    output_text: str = "完成",
    entry_id: str | None = None,
    entry_ids: list[str] | None = None,
) -> Msg:
    state = ToolResultState.SUCCESS if ok else ToolResultState.ERROR
    arguments: dict[str, Any] = {}
    if entry_id is not None:
        arguments["entry_id"] = entry_id
    if entry_ids is not None:
        arguments["entry_ids"] = entry_ids
    return Msg(
        name="assistant",
        role="assistant",
        content=[
            ToolCallBlock(
                id=call_id,
                name=name,
                input=json.dumps(arguments),
            ),
            ToolResultBlock(
                id=call_id,
                name=name,
                output=[TextBlock(text=output_text)],
                state=state,
            ),
        ],
    )


def _reply(finished: ReplyFinishedReason | None) -> Msg:
    return Msg(
        name="assistant",
        role="assistant",
        content=[TextBlock(text="总结文本")],
        finished_reason=finished,
    )


def _state(*messages: Msg) -> AgentStateLike:
    from agentscope.state import AgentState

    state = AgentState(context=list(messages))
    state.reply_context.cur_iter = max(len(messages), 1)
    return state


AgentStateLike = Any


def test_diagnose_reply_error_takes_priority() -> None:
    state = _state(_tool_message("submit_risk_point", ok=False))
    diagnostics = diagnose_session(
        _reply(ReplyFinishedReason.ERROR),
        state,
        VERIFICATION_SUBMISSION_TOOLS,
    )
    assert diagnostics.cause == "reply_error"


def test_diagnose_interrupted() -> None:
    diagnostics = diagnose_session(
        _reply(ReplyFinishedReason.INTERRUPTED),
        _state(),
        VERIFICATION_SUBMISSION_TOOLS,
    )
    assert diagnostics.cause == "interrupted"


def test_diagnose_submission_rejected_on_error_state() -> None:
    state = _state(
        _tool_message("submit_risk_point", ok=False, call_id="c1"),
        _tool_message("submit_risk_point", ok=False, call_id="c2"),
    )
    diagnostics = diagnose_session(
        _reply(ReplyFinishedReason.COMPLETED),
        state,
        VERIFICATION_SUBMISSION_TOOLS,
    )
    assert diagnostics.cause == "submission_rejected"
    assert diagnostics.details["submission_attempts"] == 2
    assert diagnostics.details["submission_rejections"] == 2


def test_diagnose_does_not_infer_rejection_from_success_text() -> None:
    """正式成功状态不能被正文中的“提交失败”覆盖。"""

    state = _state(
        _tool_message(
            "submit_risk_hypothesis",
            ok=True,
            output_text="提交失败：风险类型不符合目录约束。",
        ),
    )
    diagnostics = diagnose_session(
        _reply(ReplyFinishedReason.COMPLETED),
        state,
        HYPOTHESIS_SUBMISSION_TOOLS,
    )
    assert diagnostics.cause == "text_escape_early"
    assert diagnostics.details["tool_errors_total"] == 0


def test_diagnose_tool_argument_errors() -> None:
    state = _state(
        _tool_message("read_section_text", ok=False, call_id="c1"),
        _tool_message("read_section_text", ok=False, call_id="c2"),
        _tool_message("search_toc", ok=False, call_id="c3"),
        _tool_message("search_toc", ok=True, call_id="c4"),
    )
    diagnostics = diagnose_session(
        _reply(ReplyFinishedReason.COMPLETED),
        state,
        VERIFICATION_SUBMISSION_TOOLS,
    )
    assert diagnostics.cause == "tool_argument_errors"
    assert diagnostics.details["tool_errors_total"] == 3


def test_diagnose_read_loop_by_repetition() -> None:
    state = _state(
        *(
            _tool_message("browse_toc", ok=True, call_id=f"c{index}")
            for index in range(6)
        ),
    )
    diagnostics = diagnose_session(
        _reply(ReplyFinishedReason.EXCEED_MAX_ITERS),
        state,
        VERIFICATION_SUBMISSION_TOOLS,
    )
    assert diagnostics.cause == "read_loop"
    assert diagnostics.details["max_repeat_per_tool"] == 6


def test_diagnose_read_loop_by_volume_without_errors() -> None:
    names = [
        "browse_toc",
        "search_toc",
        "read_section_text",
        "list_doc_types",
        "get_risk_type_details",
        "browse_toc",
        "search_toc",
        "read_section_text",
        "browse_toc",
    ]
    state = _state(
        *(
            _tool_message(name, ok=True, call_id=f"c{index}")
            for index, name in enumerate(names)
        ),
    )
    diagnostics = diagnose_session(
        _reply(ReplyFinishedReason.EXCEED_MAX_ITERS),
        state,
        VERIFICATION_SUBMISSION_TOOLS,
    )
    assert diagnostics.cause == "read_loop"


def test_diagnose_exhausted_unclassified() -> None:
    state = _state(
        _tool_message("read_section_text", ok=False, call_id="c1"),
        _tool_message("search_toc", ok=True, call_id="c2"),
    )
    diagnostics = diagnose_session(
        _reply(ReplyFinishedReason.EXCEED_MAX_ITERS),
        state,
        VERIFICATION_SUBMISSION_TOOLS,
    )
    assert diagnostics.cause == "exhausted_unclassified"


def test_diagnose_text_escape_early() -> None:
    diagnostics = diagnose_session(
        _reply(ReplyFinishedReason.COMPLETED),
        _state(),
        VERIFICATION_SUBMISSION_TOOLS,
    )
    assert diagnostics.cause == "text_escape_early"
    assert diagnostics.details["tool_calls_total"] == 0


def test_diagnose_text_escape_after_work() -> None:
    state = _state(
        *(
            _tool_message(name, ok=True, call_id=f"c{index}")
            for index, name in enumerate(
                [
                    "browse_toc",
                    "search_toc",
                    "read_section_text",
                    "list_doc_types",
                    "get_risk_type_details",
                ],
            )
        ),
    )
    diagnostics = diagnose_session(
        _reply(ReplyFinishedReason.COMPLETED),
        state,
        VERIFICATION_SUBMISSION_TOOLS,
    )
    assert diagnostics.cause == "text_escape"


def test_diagnose_tolerates_fake_state_and_reply() -> None:
    diagnostics = diagnose_session(
        AssistantMsg(name="fake", content="脚本回复"),
        SimpleNamespace(),
        VERIFICATION_SUBMISSION_TOOLS,
    )
    assert diagnostics.cause == "text_escape_early"
    assert diagnostics.details["finished_reason"] is None


def _collect(observations: list[RuntimeObservation]) -> Any:
    def emit(
        category: str,
        name: str,
        summary: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        observations.append(
            RuntimeObservation(category, name, summary, details or {}),
        )

    return emit


def test_observe_emits_termination_only_when_submitted() -> None:
    observations: list[RuntimeObservation] = []
    observe_session_outcome(
        _reply(ReplyFinishedReason.EXCEED_MAX_ITERS),
        _state(),
        had_submissions=True,
        submission_tool_names=VERIFICATION_SUBMISSION_TOOLS,
        agent_name="风险验证主 Agent",
        emit=_collect(observations),
    )
    assert [(event.category, event.name) for event in observations] == [
        ("agent", "风险验证主 Agent"),
    ]
    assert observations[0].details["finished_reason"] == "exceed_max_iters"


def test_observe_emits_diagnostics_on_zero_submission() -> None:
    observations: list[RuntimeObservation] = []
    observe_session_outcome(
        _reply(ReplyFinishedReason.COMPLETED),
        _state(),
        had_submissions=False,
        submission_tool_names=VERIFICATION_SUBMISSION_TOOLS,
        agent_name="风险验证主 Agent",
        emit=_collect(observations),
    )
    assert [(event.category, event.name) for event in observations] == [
        ("diagnostics", "zero_submission"),
    ]
    assert observations[0].details["cause"] == "text_escape_early"
    assert "不固化 Agent 状态快照" in observations[0].summary


def test_observe_silent_on_normal_completed_session() -> None:
    observations: list[RuntimeObservation] = []
    result = observe_session_outcome(
        _reply(ReplyFinishedReason.COMPLETED),
        _state(),
        had_submissions=True,
        submission_tool_names=VERIFICATION_SUBMISSION_TOOLS,
        agent_name="风险验证主 Agent",
        emit=_collect(observations),
    )
    assert observations == []
    assert result is None


def test_persist_state_when_submission_attempted() -> None:
    """提交尝试全被打回的会话保留现场(跨轮自愈路径)。"""

    state = _state(
        _tool_message("submit_risk_point", ok=False, call_id="c1"),
    )
    diagnostics = diagnose_session(
        _reply(ReplyFinishedReason.COMPLETED),
        state,
        VERIFICATION_SUBMISSION_TOOLS,
    )
    assert diagnostics.cause == "submission_rejected"
    assert diagnostics.should_persist_state is True


def test_persist_state_when_reading_distinct_sources() -> None:
    """读取足量不同来源的零提交会话保留现场(实质阅读进展)。"""

    state = _state(
        *(
            _tool_message(
                "read_section_text",
                ok=True,
                call_id=f"c{index}",
                entry_id=f"toc:000036.SZ:P{index}",
            )
            for index in range(9)
        ),
    )
    diagnostics = diagnose_session(
        _reply(ReplyFinishedReason.EXCEED_MAX_ITERS),
        state,
        VERIFICATION_SUBMISSION_TOOLS,
    )
    assert diagnostics.details["distinct_read_sources"] == 9
    assert diagnostics.should_persist_state is True


def test_batch_reading_counts_each_distinct_source() -> None:
    state = _state(
        _tool_message(
            "read_section_text",
            ok=True,
            entry_ids=[
                *[f"toc:000036.SZ:P{index}" for index in range(9)],
                "toc:000036.SZ:P0",
            ],
        ),
    )

    diagnostics = diagnose_session(
        _reply(ReplyFinishedReason.EXCEED_MAX_ITERS),
        state,
        VERIFICATION_SUBMISSION_TOOLS,
    )

    assert diagnostics.details["distinct_read_sources"] == 9
    assert diagnostics.should_persist_state is True


def test_skip_persist_state_on_repetitive_read_loop() -> None:
    """重复读同一来源的死循环不保留现场。"""

    state = _state(
        *(
            _tool_message(
                "read_section_text",
                ok=True,
                call_id=f"c{index}",
                entry_id="toc:000036.SZ:P18",
            )
            for index in range(12)
        ),
    )
    diagnostics = diagnose_session(
        _reply(ReplyFinishedReason.EXCEED_MAX_ITERS),
        state,
        VERIFICATION_SUBMISSION_TOOLS,
    )
    assert diagnostics.cause == "read_loop"
    assert diagnostics.details["distinct_read_sources"] == 1
    assert diagnostics.should_persist_state is False


def test_observe_returns_diagnostics_for_snapshot_decision() -> None:
    observations: list[RuntimeObservation] = []
    state = _state(_tool_message("submit_risk_point", ok=False))
    result = observe_session_outcome(
        _reply(ReplyFinishedReason.COMPLETED),
        state,
        had_submissions=False,
        submission_tool_names=VERIFICATION_SUBMISSION_TOOLS,
        agent_name="风险验证主 Agent",
        emit=_collect(observations),
    )
    assert result is not None
    assert result.should_persist_state is True
    assert "保留会话现场" in observations[0].summary


def test_retry_guidance_covers_behavioral_causes() -> None:
    for cause in (
        "submission_rejected",
        "read_loop",
        "text_escape",
        "text_escape_early",
        "tool_argument_errors",
        "exhausted_unclassified",
    ):
        guidance = retry_guidance(cause)
        assert isinstance(guidance, str) and len(guidance) > 20, cause


def test_retry_guidance_absent_for_non_behavioral_causes() -> None:
    assert retry_guidance(None) is None
    assert retry_guidance("reply_error") is None
    assert retry_guidance("interrupted") is None
    assert retry_guidance("unclassified") is None
