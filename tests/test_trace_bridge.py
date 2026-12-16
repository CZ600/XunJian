"""运行追踪摘要桥接（trace_bridge）的单元测试。"""

from __future__ import annotations

from agentscope.message import ToolCallBlock

from xunjianagent.api.trace_bridge import TraceEventBridgeSink


def _record(
    kind_value: object,
    *,
    name: str = "风险验证主 Agent",
    session: str = "session-1",
    call: int = 1,
    duration: float | None = None,
    status: str | None = None,
) -> dict[str, object]:
    record: dict[str, object] = {
        "agent": {"name": name, "session_id": session},
        "value": kind_value,
        "call": call,
    }
    if duration is not None:
        record["duration_seconds"] = duration
    if status is not None:
        record["status"] = status
    return record


def test_tool_input_output_publishes_started_then_finished() -> None:
    published: list[tuple[str, dict]] = []
    bridge = TraceEventBridgeSink(
        lambda event_type, data: published.append((event_type, data)),
    )

    bridge(
        "tool_call.input",
        _record({"tool_call": {"name": "browse_toc", "input": "{}"}}),
    )
    bridge(
        "tool_call.output",
        _record({"state": "success"}, call=1, duration=1.5, status="success"),
    )

    assert published[0][0] == "trace.call_started"
    assert published[0][1] == {
        "kind": "tool",
        "agent": "风险验证主 Agent",
        "session": "session-1",
        "name": "browse_toc",
        "call": 1,
    }
    assert published[1][0] == "trace.call_finished"
    assert published[1][1] == {
        "kind": "tool",
        "agent": "风险验证主 Agent",
        "session": "session-1",
        "name": "browse_toc",
        "call": 1,
        "duration_seconds": 1.5,
        "status": "success",
    }


def test_tool_input_extracts_name_from_agentscope_tool_call_block() -> None:
    """真实中间件传入 ToolCallBlock，摘要事件仍应保留工具名。"""

    published: list[tuple[str, dict]] = []
    bridge = TraceEventBridgeSink(
        lambda event_type, data: published.append((event_type, data)),
    )

    bridge(
        "tool_call.input",
        _record(
            {
                "tool_call": ToolCallBlock(
                    id="call-1",
                    name="list_doc_types",
                    input="{}",
                ),
            },
        ),
    )

    assert published[0][0] == "trace.call_started"
    assert published[0][1]["name"] == "list_doc_types"


def test_model_input_output_uses_model_name() -> None:
    published: list[tuple[str, dict]] = []
    bridge = TraceEventBridgeSink(
        lambda event_type, data: published.append((event_type, data)),
    )

    bridge(
        "model_call.input",
        _record(
            {
                "messages": [],
                "current_model": {"class": "OpenAIChatModel", "model": "glm-4.7"},
            },
        ),
    )
    bridge(
        "model_call.output",
        _record({"content": []}, call=1, duration=8.2, status="success"),
    )

    assert published[0][0] == "trace.call_started"
    assert published[0][1]["kind"] == "model"
    assert published[0][1]["name"] == "glm-4.7"
    assert published[1][0] == "trace.call_finished"
    assert published[1][1]["duration_seconds"] == 8.2


def test_error_record_reuses_registered_name() -> None:
    """error 记录的 value 是异常对象，调用名应回查 started 时登记的名字。"""

    published: list[tuple[str, dict]] = []
    bridge = TraceEventBridgeSink(
        lambda event_type, data: published.append((event_type, data)),
    )

    bridge(
        "tool_call.input",
        _record({"tool_call": {"name": "search_announcement", "input": "{}"}}),
    )
    bridge(
        "tool_call.error",
        _record(RuntimeError("工具异常"), call=1, duration=0.3, status="failure"),
    )

    assert published[1][0] == "trace.call_finished"
    assert published[1][1]["name"] == "search_announcement"
    assert published[1][1]["status"] == "failure"


def test_unknown_or_malformed_records_are_ignored() -> None:
    published: list[tuple[str, dict]] = []
    bridge = TraceEventBridgeSink(
        lambda event_type, data: published.append((event_type, data)),
    )

    bridge("agent.message", _record({}))
    bridge("tool_call.input", "不是 dict")
    bridge("tool_call.input", {"agent": {}, "value": {}, "call": "bad"})
    bridge(
        "tool_call.input",
        {"agent": {"name": "A"}, "value": {"tool_call": {}}, "call": 2},
    )

    # 无调用名的 started 仍发布（name 为 None），不抛错。
    assert [event_type for event_type, _ in published] == ["trace.call_started"]
    assert published[0][1]["name"] is None


def test_publisher_failure_is_swallowed() -> None:
    """发布器抛错必须被吞掉，不得反向中断记录管道（ADR-0005）。"""

    def broken_publish(**_kwargs: object) -> None:
        raise RuntimeError("事件代理故障")

    bridge = TraceEventBridgeSink(broken_publish)
    bridge(
        "tool_call.input",
        _record({"tool_call": {"name": "browse_toc", "input": "{}"}}),
    )
    bridge(
        "tool_call.output",
        _record({}, call=1, duration=0.1, status="unknown"),
    )
