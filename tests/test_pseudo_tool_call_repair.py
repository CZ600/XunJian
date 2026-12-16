"""伪工具调用修正中间件的行为契约。"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

from agentscope.message import HintBlock, Msg, ThinkingBlock, ToolCallBlock
import pytest

from xunjianagent.agent_runtime import build_safe_middlewares
from xunjianagent.middlewares import PseudoToolCallRepairMiddleware


class FakeState:
    """模拟 AgentState：context 列表与追加接口。"""

    def __init__(self, context: list[Msg]) -> None:
        self.context = context

    def append_context(self, name: str, blocks: list[Any]) -> None:
        self.context.append(
            Msg(role="assistant", name=name, content=list(blocks)),
        )


def _agent_with_round(content: list[Any]) -> SimpleNamespace:
    state = FakeState(
        [Msg(role="assistant", name="主 Agent", content=content)],
    )
    return SimpleNamespace(name="主 Agent", state=state)


def _run(middleware: Any, agent: Any) -> list[Any]:
    async def next_handler(**_kwargs: Any) -> Any:
        yield "event-1"

    async def exercise() -> list[Any]:
        streamed = []
        async for item in middleware.on_reasoning(
            agent,
            {"tool_choice": None},
            next_handler,
        ):
            streamed.append(item)
        return streamed

    return asyncio.run(exercise())


def test_pseudo_call_in_thinking_triggers_hint_injection() -> None:
    observations: list[tuple[str, str, str]] = []
    middleware = PseudoToolCallRepairMiddleware(
        observe=lambda c, n, s: observations.append((c, n, s)),
    )
    agent = _agent_with_round(
        [
            ThinkingBlock(
                thinking=(
                    "<dots_function_call><invoke name=\"read_section_text\">"
                    "</invoke></dots_function_call>"
                ),
            ),
        ],
    )
    streamed = _run(middleware, agent)

    assert streamed == ["event-1"]
    injected = agent.state.context[-1].content[0]
    assert isinstance(injected, HintBlock)
    assert "标准函数调用" in injected.hint[0].text
    assert observations and observations[0][0] == "pseudo_tool_call"


def test_real_tool_call_does_not_trigger_injection() -> None:
    middleware = PseudoToolCallRepairMiddleware()
    agent = _agent_with_round(
        [
            ThinkingBlock(thinking="先读取原文再引用。"),
            ToolCallBlock(id="call-1", name="read_section_text", input="{}"),
        ],
    )
    _run(middleware, agent)

    assert len(agent.state.context) == 1


def test_clean_thinking_does_not_trigger_injection() -> None:
    middleware = PseudoToolCallRepairMiddleware()
    agent = _agent_with_round([ThinkingBlock(thinking="正常推理内容。")])
    _run(middleware, agent)

    assert len(agent.state.context) == 1


def test_repair_failure_never_breaks_reasoning_stream() -> None:
    middleware = PseudoToolCallRepairMiddleware()
    agent = _agent_with_round(
        [ThinkingBlock(thinking="<dots_function_call>漏出</dots_function_call>")],
    )

    def _explode(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("append_context 故障")

    agent.state.append_context = _explode

    streamed = _run(middleware, agent)

    assert streamed == ["event-1"]


def test_build_safe_middlewares_includes_repair() -> None:
    middlewares = build_safe_middlewares(
        record_agent_conversation=None,
        observe=lambda *_args: None,
        tracing_middleware_factory=lambda: None,
        tracing_failure_suffix="suffix",
    )
    assert any(
        isinstance(m, PseudoToolCallRepairMiddleware) for m in middlewares
    )
