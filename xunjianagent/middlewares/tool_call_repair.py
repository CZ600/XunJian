"""思考文本中伪工具调用的轮内检测与提示修正中间件。

dots 端点在长上下文下偶尔把工具调用漏成思考文本里的
``<dots_function_call>`` XML 而非结构化 tool_call，导致整轮空转。
本中间件在每轮 reasoning 结束后检测该形态，向会话注入修正提示
引导模型下一轮以标准函数调用重发——不解析参数、不代为执行，
提交仍走原有业务校验。
"""

from __future__ import annotations

from collections.abc import AsyncGenerator, Callable
from typing import Any

from agentscope.message import HintBlock, Msg, TextBlock, ThinkingBlock, ToolCallBlock
from agentscope.middleware import MiddlewareBase

# dots 端点漏出伪调用的思考文本标记；见 agent-conversations 日志实测。
_PSEUDO_CALL_MARKER = "<dots_function_call>"

_REPAIR_HINT = (
    "<system-reminder>你在上一轮把工具调用写成了思考文本中的 "
    f"{_PSEUDO_CALL_MARKER} XML，系统无法执行它，该轮已被浪费。"
    "请立即用标准函数调用（tool call）重新发起同一调用；"
    "不要把工具调用写在思考文本里。</system-reminder>"
)


class PseudoToolCallRepairMiddleware(MiddlewareBase):
    """检测思考文本中的伪工具调用并注入提示，只引导重发不代转。"""

    def __init__(self, observe: Callable[..., None] | None = None) -> None:
        self._observe = observe

    async def on_reasoning(
        self,
        agent: Any,
        input_kwargs: dict[str, Any],
        next_handler: Callable[..., AsyncGenerator[Any, None]],
    ) -> AsyncGenerator[Any, None]:
        async for item in next_handler(**input_kwargs):
            yield item
        try:
            self._repair_after_reasoning(agent)
        except Exception:
            # 修正提示不可反向中断 Agent。
            return

    def _repair_after_reasoning(self, agent: Any) -> None:
        blocks = _last_assistant_blocks(agent)
        if blocks is None:
            return
        if any(isinstance(block, ToolCallBlock) for block in blocks):
            return
        thinking_text = "".join(
            block.thinking
            for block in blocks
            if isinstance(block, ThinkingBlock)
        )
        if _PSEUDO_CALL_MARKER not in thinking_text:
            return
        agent.state.append_context(
            agent.name,
            [HintBlock(hint=[TextBlock(text=_REPAIR_HINT)])],
        )
        if self._observe is not None:
            self._observe(
                "pseudo_tool_call",
                "repair_hint_injected",
                "思考文本中检测到伪工具调用，已注入提示引导模型重发。",
            )


def _last_assistant_blocks(agent: Any) -> list[Any] | None:
    """取 Agent 最近一条自己产出的 assistant 消息内容块。"""

    state = getattr(agent, "state", None)
    context = getattr(state, "context", None) or []
    for message in reversed(context):
        if not isinstance(message, Msg):
            continue
        if message.role != "assistant" or message.name != agent.name:
            continue
        content = message.content
        if isinstance(content, str):
            return []
        return list(content)
    return None
