from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

from agentscope.message import ToolCallBlock
from agentscope.model import ChatResponse
import pytest

from xunjianagent.middlewares import (
    AgentConversationRecordingMiddleware,
    CallSequenceAllocator,
)
from xunjianagent.middlewares.recording import _tool_result_status


def test_shared_call_sequence_spans_model_tool_subagent_and_rebuild() -> None:
    async def exercise() -> list[tuple[str, Any]]:
        records: list[tuple[str, Any]] = []
        sequence = CallSequenceAllocator(initial_value=21)
        main = AgentConversationRecordingMiddleware(
            lambda kind, value: records.append((kind, value)),
            call_sequence=sequence,
        )
        subagent = AgentConversationRecordingMiddleware(
            lambda kind, value: records.append((kind, value)),
            call_sequence=sequence,
        )
        rebuilt = AgentConversationRecordingMiddleware(
            lambda kind, value: records.append((kind, value)),
            call_sequence=sequence,
        )
        main_agent = SimpleNamespace(
            name="风险验证主 Agent",
            state=SimpleNamespace(session_id="main-session"),
        )
        child_agent = SimpleNamespace(
            name="财务核验 Subagent",
            state=SimpleNamespace(session_id="child-session"),
        )

        async def model_handler(**_kwargs: Any) -> dict[str, str]:
            return {"result": "ok"}

        async def tool_handler(**_kwargs: Any) -> Any:
            yield {"state": "success"}

        await main.on_model_call(
            main_agent,
            {"messages": [], "current_model": SimpleNamespace(model="m")},
            model_handler,
        )
        assert [
            item
            async for item in main.on_acting(
                main_agent,
                {"tool_call": {"name": "create_subagent", "input": "{}"}},
                tool_handler,
            )
        ] == [{"state": "success"}]
        await subagent.on_model_call(
            child_agent,
            {"messages": [], "current_model": SimpleNamespace(model="m")},
            model_handler,
        )
        assert [
            item
            async for item in rebuilt.on_acting(
                main_agent,
                {"tool_call": {"name": "submit_risk_point", "input": "{}"}},
                tool_handler,
            )
        ] == [{"state": "success"}]
        return records

    records = asyncio.run(exercise())
    inputs = [value for kind, value in records if kind.endswith(".input")]
    assert [record["call"] for record in inputs] == [22, 23, 24, 25]
    assert [record["call"] for _kind, record in records] == [
        22,
        22,
        23,
        23,
        24,
        24,
        25,
        25,
    ]


def test_model_response_records_generic_async_stream() -> None:
    async def exercise() -> tuple[list[tuple[str, Any]], ChatResponse, list[Any]]:
        records: list[tuple[str, Any]] = []
        middleware = AgentConversationRecordingMiddleware(
            lambda kind, value: records.append((kind, value)),
        )
        response = ChatResponse(
            content=[ToolCallBlock(id="call-1", name="future_tool", input='{"unknown_argument": 42}')],
            is_last=True,
        )

        class ResponseStream:
            def __aiter__(self) -> Any:
                async def iterate() -> Any:
                    yield response

                return iterate()

        async def next_handler(**_kwargs: Any) -> Any:
            return ResponseStream()

        result = await middleware.on_model_call(
            SimpleNamespace(name="风险验证主 Agent", state=SimpleNamespace(session_id="session-1")),
            {"messages": [], "tools": [], "tool_choice": None, "current_model": SimpleNamespace(model="test-model")},
            next_handler,
        )
        streamed = [item async for item in result]
        return records, response, streamed

    records, response, streamed = asyncio.run(exercise())
    assert streamed == [response]
    assert [kind for kind, _value in records] == ["model_call.input", "model_call.output"]
    # 模型路径同样带调用编号、耗时与状态，供运行追踪摘要与指标共享。
    assert records[0][1]["call"] == records[-1][1]["call"] == 1
    assert records[-1][1]["duration_seconds"] >= 0
    assert records[-1][1]["status"] == "success"


def test_model_failure_records_duration_and_failure_status() -> None:
    async def exercise() -> list[tuple[str, Any]]:
        records: list[tuple[str, Any]] = []
        middleware = AgentConversationRecordingMiddleware(
            lambda kind, value: records.append((kind, value)),
        )

        async def next_handler(**_kwargs: Any) -> Any:
            raise RuntimeError("模型异常")

        try:
            await middleware.on_model_call(
                SimpleNamespace(name="A", state=SimpleNamespace(session_id="s")),
                {"messages": [], "current_model": SimpleNamespace(model="m")},
                next_handler,
            )
        except RuntimeError:
            pass
        return records

    records = asyncio.run(exercise())
    assert [kind for kind, _value in records] == ["model_call.input", "model_call.error"]
    assert records[-1][1]["status"] == "failure"
    assert records[-1][1]["duration_seconds"] >= 0
    assert records[0][1]["call"] == records[-1][1]["call"] == 1


def test_tool_recording_keeps_only_final_normalized_output() -> None:
    async def exercise() -> list[tuple[str, Any]]:
        records: list[tuple[str, Any]] = []
        middleware = AgentConversationRecordingMiddleware(
            lambda kind, value: records.append((kind, value)),
            workflow_phase="risk_verification",
        )

        async def next_handler(**_kwargs: Any) -> Any:
            yield {"state": "running", "content": "分块结果"}
            yield {"state": "success", "content": "最终结果"}

        result = middleware.on_acting(
            SimpleNamespace(name="风险验证主 Agent", state=SimpleNamespace(session_id="session-1")),
            {"tool_call": {"name": "future_tool", "input": "{}"}},
            next_handler,
        )
        assert [item async for item in result] == [
            {"state": "running", "content": "分块结果"},
            {"state": "success", "content": "最终结果"},
        ]
        return records

    records = asyncio.run(exercise())
    assert [kind for kind, _value in records] == ["tool_call.input", "tool_call.output"]
    assert records[-1][1]["value"] == {"state": "success", "content": "最终结果"}
    assert records[0][1]["call"] == records[-1][1]["call"] == 1
    assert records[-1][1]["status"] == "success"
    assert records[-1][1]["duration_seconds"] >= 0


def test_tool_recording_preserves_failure_and_unknown_statuses() -> None:
    async def exercise() -> list[tuple[str, Any]]:
        records: list[tuple[str, Any]] = []
        middleware = AgentConversationRecordingMiddleware(
            lambda kind, value: records.append((kind, value)),
            workflow_phase="risk_verification",
        )
        agent = SimpleNamespace(name="风险验证主 Agent", state=SimpleNamespace(session_id="session-1"))

        async def unknown_handler(**_kwargs: Any) -> Any:
            yield {"content": "没有正式状态"}

        async def failing_handler(**_kwargs: Any) -> Any:
            raise RuntimeError("工具异常")
            yield

        async def empty_handler(**_kwargs: Any) -> Any:
            if False:
                yield

        assert [item async for item in middleware.on_acting(agent, {"tool_call": {"name": "unknown_tool", "input": "{}"}}, unknown_handler)] == [{"content": "没有正式状态"}]
        with pytest.raises(RuntimeError, match="工具异常"):
            async for _item in middleware.on_acting(agent, {"tool_call": {"name": "failing_tool", "input": "{}"}}, failing_handler):
                pass
        assert [item async for item in middleware.on_acting(agent, {"tool_call": {"name": "empty_tool", "input": "{}"}}, empty_handler)] == []
        return records

    records = asyncio.run(exercise())
    terminal_records = [value for kind, value in records if kind in {"tool_call.output", "tool_call.error"}]
    assert [record["status"] for record in terminal_records] == ["unknown", "failure", "unknown"]
    assert all(record["workflow_phase"] == "risk_verification" for record in terminal_records)
    assert all(record["duration_seconds"] >= 0 for record in terminal_records)


def test_tool_recording_uses_formal_state_over_body_text() -> None:
    assert _tool_result_status({"state": "success", "ok": False}) == "success"
    assert _tool_result_status({"state": "error", "ok": True}) == "failure"
    assert _tool_result_status({"state": "denied", "ok": True}) == "failure"
