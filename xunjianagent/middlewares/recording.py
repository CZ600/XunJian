"""无损转发 AgentScope 生命周期对象的开发记录中间件。"""

from __future__ import annotations

from collections.abc import (
    AsyncGenerator,
    AsyncIterable,
    Awaitable,
    Callable,
)
from threading import Lock
from time import perf_counter
from typing import Any

from agentscope.middleware import MiddlewareBase


RawAgentRecordSink = Callable[[str, Any], None]


class CallSequenceAllocator:
    """为同一研判任务的模型、工具调用分配统一递增编号。"""

    def __init__(self, *, initial_value: int = 0) -> None:
        if initial_value < 0:
            raise ValueError("调用编号初始值不能为负数")
        self._value = initial_value
        self._lock = Lock()

    def next_call(self) -> int:
        """线程安全地返回下一个调用编号。"""

        with self._lock:
            self._value += 1
            return self._value


class AgentConversationRecordingMiddleware(MiddlewareBase):
    """记录模型和工具接缝上的完整对象，不记录生命周期副本。"""

    def __init__(
        self,
        sink: RawAgentRecordSink,
        *,
        call_sequence: CallSequenceAllocator | None = None,
        workflow_phase: str | None = None,
    ) -> None:
        self._sink = sink
        self._call_sequence = call_sequence or CallSequenceAllocator()
        self._workflow_phase = workflow_phase

    async def on_model_call(
        self,
        agent: Any,
        input_kwargs: dict[str, Any],
        next_handler: Callable[..., Awaitable[Any]],
    ) -> Any:
        call_number = self._call_sequence.next_call()
        started_at = perf_counter()
        model_input = dict(input_kwargs)
        model = model_input.pop("current_model", None)
        model_input["current_model"] = {
            "class": type(model).__name__,
            "model": getattr(model, "model", None),
        }
        self._emit(
            "model_call.input",
            agent,
            model_input,
            call_number=call_number,
        )
        try:
            result = await next_handler(**input_kwargs)
        except BaseException as error:
            self._emit(
                "model_call.error",
                agent,
                error,
                call_number=call_number,
                duration_seconds=perf_counter() - started_at,
                status="failure",
            )
            raise
        if isinstance(result, AsyncIterable):
            return self._record_model_stream(
                agent,
                result,
                call_number=call_number,
                started_at=started_at,
            )
        self._emit(
            "model_call.output",
            agent,
            result,
            call_number=call_number,
            duration_seconds=perf_counter() - started_at,
            status="success",
        )
        return result

    async def on_acting(
        self,
        agent: Any,
        input_kwargs: dict[str, Any],
        next_handler: Callable[..., AsyncGenerator[Any, None]],
    ) -> AsyncGenerator[Any, None]:
        call_number = self._call_sequence.next_call()
        started_at = perf_counter()
        self._emit(
            "tool_call.input",
            agent,
            input_kwargs,
            call_number=call_number,
        )
        final_output: Any | None = None
        try:
            async for item in next_handler(**input_kwargs):
                final_output = item
                yield item
        except BaseException as error:
            self._emit(
                "tool_call.error",
                agent,
                error,
                call_number=call_number,
                duration_seconds=perf_counter() - started_at,
                status="failure",
            )
            raise
        self._emit(
            "tool_call.output",
            agent,
            final_output,
            call_number=call_number,
            duration_seconds=perf_counter() - started_at,
            status=_tool_result_status(final_output),
        )

    async def _record_model_stream(
        self,
        agent: Any,
        stream: Any,
        *,
        call_number: int,
        started_at: float,
    ) -> AsyncGenerator[Any, None]:
        final_output: Any | None = None
        try:
            async for item in stream:
                final_output = item
                yield item
        except BaseException as error:
            self._emit(
                "model_call.error",
                agent,
                error,
                call_number=call_number,
                duration_seconds=perf_counter() - started_at,
                status="failure",
            )
            raise
        if final_output is not None:
            self._emit(
                "model_call.output",
                agent,
                final_output,
                call_number=call_number,
                duration_seconds=perf_counter() - started_at,
                status="success",
            )

    def _emit(
        self,
        kind: str,
        agent: Any,
        value: Any,
        *,
        call_number: int | None = None,
        duration_seconds: float | None = None,
        status: str | None = None,
    ) -> None:
        try:
            record = {
                "agent": {
                    "name": getattr(agent, "name", None),
                    "session_id": getattr(
                        getattr(agent, "state", None),
                        "session_id",
                        None,
                    ),
                },
                "value": value,
            }
            if call_number is not None:
                record["call"] = call_number
            if duration_seconds is not None:
                record["duration_seconds"] = duration_seconds
            if status is not None:
                record["status"] = status
            if self._workflow_phase is not None:
                record["workflow_phase"] = self._workflow_phase
            self._sink(
                kind,
                record,
            )
        except Exception:
            # 开发记录不可反向中断 Agent。
            return


def _tool_result_status(value: Any) -> str:
    """仅依据工具正式返回的状态字段分类，不解析结果正文。"""

    state: Any = None
    if isinstance(value, dict):
        state = value.get("state")
    else:
        state = getattr(value, "state", None)
    normalized = str(getattr(state, "value", state) or "").casefold()
    if normalized in {"success", "succeeded"}:
        return "success"
    if normalized in {"error", "failure", "failed", "denied", "interrupted"}:
        return "failure"
    return "unknown"
