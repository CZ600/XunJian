"""不会反向中断 Agent 业务执行的 AgentScope 运行追踪中间件。"""

from __future__ import annotations

from collections.abc import AsyncGenerator, Awaitable, Callable
from typing import Any

from agentscope.middleware import MiddlewareBase
from opentelemetry import trace


class FaultTolerantTracingMiddleware(MiddlewareBase):
    """在 AgentScope 生命周期接缝生成 span，并隔离全部追踪异常。"""

    def __init__(
        self,
        *,
        tracer: Any | None = None,
        on_failure: Callable[[str], None] | None = None,
    ) -> None:
        self._tracer = tracer or trace.get_tracer("xunjianagent")
        self._on_failure = on_failure

    async def on_reply(
        self,
        agent: Any,
        input_kwargs: dict[str, Any],
        next_handler: Callable[..., AsyncGenerator[Any, None]],
    ) -> AsyncGenerator[Any, None]:
        span = self._start_span(
            "agentscope.agent.reply",
            {
                "agent.name": agent.name,
                "agent.session_id": agent.state.session_id,
            },
        )
        error: BaseException | None = None
        try:
            async for item in next_handler(**input_kwargs):
                yield item
        except BaseException as caught:
            error = caught
            raise
        finally:
            self._finish_span(span, error)

    async def on_model_call(
        self,
        agent: Any,
        input_kwargs: dict[str, Any],
        next_handler: Callable[..., Awaitable[Any]],
    ) -> Any:
        model = input_kwargs.get("current_model")
        span = self._start_span(
            "agentscope.model.call",
            {
                "agent.name": agent.name,
                "model.type": type(model).__name__,
            },
        )
        try:
            result = await next_handler(**input_kwargs)
        except BaseException as error:
            self._finish_span(span, error)
            raise
        if isinstance(result, AsyncGenerator):
            return self._trace_generator(result, span)
        self._finish_span(span, None)
        return result

    async def on_acting(
        self,
        agent: Any,
        input_kwargs: dict[str, Any],
        next_handler: Callable[..., AsyncGenerator[Any, None]],
    ) -> AsyncGenerator[Any, None]:
        tool_call = input_kwargs.get("tool_call")
        span = self._start_span(
            "agentscope.tool.call",
            {
                "agent.name": agent.name,
                "tool.name": getattr(tool_call, "name", "unknown"),
            },
        )
        error: BaseException | None = None
        try:
            async for item in next_handler(**input_kwargs):
                yield item
        except BaseException as caught:
            error = caught
            raise
        finally:
            self._finish_span(span, error)

    async def _trace_generator(
        self,
        generator: AsyncGenerator[Any, None],
        span: Any | None,
    ) -> AsyncGenerator[Any, None]:
        error: BaseException | None = None
        try:
            async for item in generator:
                yield item
        except BaseException as caught:
            error = caught
            raise
        finally:
            self._finish_span(span, error)

    def _start_span(
        self,
        name: str,
        attributes: dict[str, Any],
    ) -> Any | None:
        try:
            return self._tracer.start_span(name, attributes=attributes)
        except Exception as error:
            self._report_failure("start_span", error)
            return None

    def _finish_span(
        self,
        span: Any | None,
        error: BaseException | None,
    ) -> None:
        if span is None:
            return
        try:
            if error is not None:
                span.record_exception(error)
            span.end()
        except Exception as tracing_error:
            self._report_failure("finish_span", tracing_error)

    def _report_failure(self, operation: str, error: Exception) -> None:
        if self._on_failure is None:
            return
        try:
            self._on_failure(
                f"{operation} 失败（{type(error).__name__}）",
            )
        except Exception:
            return
