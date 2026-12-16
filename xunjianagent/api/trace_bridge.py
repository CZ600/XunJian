"""把 Agent 对话记录转换为运行追踪摘要事件并发布。

与 ``JsonlConversationLogSink``（全量落盘）并联消费同一份 ``model_call.*`` /
``tool_call.*`` 记录：本桥接只抽取元数据（Agent 名、调用名、编号、耗时、
状态），不携带完整 ``value``，避免 MB 级明细进入 SSE 事件流（ADR-0019）。

容错约定与 ``AgentConversationRecordingMiddleware._emit`` 一致：任何发布
失败都被吞掉，绝不反向中断 Agent 业务执行。
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Callable

from xunjianagent.middlewares import RawAgentRecordSink

#: 摘要事件发布器：``publish(event_type=..., data=...)``，
#: 由调用方绑定 task_id / run_id 与 ``TaskEventBroker``。
TraceEventPublisher = Callable[..., Any]


class TraceEventBridgeSink:
    """满足 ``RawAgentRecordSink`` 协议的运行追踪摘要桥接。

    Args:
        publish: 事件发布函数（kwargs 为 ``event_type`` 与 ``data``），
            由 RunManager 侧闭包绑定 task_id、run_id 与事件代理。
    """

    def __init__(self, publish: TraceEventPublisher) -> None:
        self._publish = publish
        # (记录族, 编号) -> 调用名；input 记录先到，error 记录的 value 是
        # 异常对象、取不到调用名，需回查 started 时登记的名字。
        self._names: dict[tuple[str, int], str] = {}

    def __call__(self, kind: str, value: Any) -> None:
        try:
            self._dispatch(kind, value)
        except Exception:
            # 运行追踪摘要发布失败不影响业务执行与明细落盘（ADR-0005）。
            return

    def _dispatch(self, kind: str, value: Any) -> None:
        if not isinstance(value, dict):
            return
        family, _, action = kind.partition(".")
        if family not in {"model_call", "tool_call"}:
            return
        if action not in {"input", "output", "error"}:
            return
        record_kind = "model" if family == "model_call" else "tool"
        agent_info = value.get("agent") or {}
        call_number = value.get("call")
        if not isinstance(call_number, int):
            return
        if action == "input":
            name = _extract_call_name(record_kind, value.get("value"))
            if name is not None:
                self._names[(record_kind, call_number)] = name
            self._publish(
                event_type="trace.call_started",
                data={
                    "kind": record_kind,
                    "agent": agent_info.get("name"),
                    "session": agent_info.get("session_id"),
                    "name": name,
                    "call": call_number,
                },
            )
            return
        self._publish(
            event_type="trace.call_finished",
            data={
                "kind": record_kind,
                "agent": agent_info.get("name"),
                "session": agent_info.get("session_id"),
                "name": self._names.pop((record_kind, call_number), None),
                "call": call_number,
                "duration_seconds": value.get("duration_seconds"),
                "status": value.get("status"),
            },
        )


def _extract_call_name(record_kind: str, input_value: Any) -> str | None:
    """从 ``*.input`` 记录的 ``value`` 中提取调用名。

    - model：``current_model.model``（中间件已替换为精简 dict）。
    - tool：``tool_call.name``。
    """

    if not isinstance(input_value, Mapping):
        return None
    if record_kind == "model":
        current_model = input_value.get("current_model")
        if isinstance(current_model, dict):
            model_name = current_model.get("model")
            if isinstance(model_name, str) and model_name:
                return model_name
        return None
    tool_call = input_value.get("tool_call")
    if isinstance(tool_call, Mapping):
        tool_name = tool_call.get("name")
    else:
        # AgentScope 的真实 on_acting 输入是 ToolCallBlock（Pydantic
        # 对象），只有 JSONL sink 序列化落盘后才会变成 dict。
        tool_name = getattr(tool_call, "name", None)
    if isinstance(tool_name, str) and tool_name:
        return tool_name
    return None
