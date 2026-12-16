"""真实 Agent 共用的模型、观测和非业务中间件基础设施。"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field
import gc
from time import perf_counter
from typing import Any
from uuid import uuid4

from agentscope.credential import OpenAICredential
from agentscope.message import Msg, TextBlock
from agentscope.model import OpenAIChatModel
from pydantic import SecretStr

from xunjianagent.config import RuntimeConfig
from xunjianagent.model_key_pool import ApiKeyPool, PooledChatModel
from xunjianagent.model_rate_limit import (
    RateLimitedChatModel,
    make_rate_limiter,
)
from xunjianagent.middlewares import (
    AgentConversationRecordingMiddleware,
    CallSequenceAllocator,
    FaultTolerantTracingMiddleware,
    PseudoToolCallRepairMiddleware,
    RawAgentRecordSink,
)
from xunjianagent.runtime_observation import RuntimeObservation


# dots 端点深度思考默认开启：thinking:type 等 API 参数实测均被端点忽略；
# chat_template_kwargs.enable_thinking=false 虽能真正关闭，但关闭后模型
# 无法在思考中规划"先读取后引用"的多步提交，风险验证阶段 E2E 三轮
# 零成功提交（29/47 工具错误），故不传关闭参数、保持思考开启。
StageObserver = Callable[..., None]


@dataclass(slots=True)
class AgentRunLifecycle:
    """一次主 Agent 执行的结构化生命周期观测。

    Agent 包装层提供确定的开始/结束事实；终端、API 和运行摘要无需再从
    模型调用或 AgentScope session/instance 推断一次执行的边界。
    """

    agent_name: str
    react_max_iters: int
    run_attempt: int
    emit: StageObserver
    agent_run_id: str = field(default_factory=lambda: uuid4().hex)
    _started_at: float = field(default_factory=perf_counter)
    _finished: bool = False

    def start(self) -> None:
        self.emit(
            "agent_lifecycle",
            "agent_run_started",
            f"{self.agent_name} 第 {self.run_attempt} 次执行开始。",
            {
                "agent_run_id": self.agent_run_id,
                "agent_name": self.agent_name,
                "run_attempt": self.run_attempt,
                "react_max_iters": self.react_max_iters,
            },
        )

    def finish(
        self,
        *,
        agent: Any = None,
        reply: Any = None,
        submission_count: int = 0,
        error: BaseException | None = None,
        finished_reason: str | None = None,
    ) -> None:
        if self._finished:
            return
        self._finished = True
        resolved_reason = finished_reason or _reply_finished_reason(reply)
        if error is not None:
            resolved_reason = "interrupted" if isinstance(
                error,
                asyncio.CancelledError,
            ) else "error"
        react_iters_used = _react_iters_used(agent)
        if react_iters_used is not None:
            # AgentScope 在轮次耗尽路径上可能把 cur_iter 推进到 max_iters + 1；
            # 对外报告的是实际预算消耗，不能显示成 46/45。
            react_iters_used = min(react_iters_used, self.react_max_iters)
        self.emit(
            "agent_lifecycle",
            "agent_run_finished",
            f"{self.agent_name} 第 {self.run_attempt} 次执行结束。",
            {
                "agent_run_id": self.agent_run_id,
                "agent_name": self.agent_name,
                "run_attempt": self.run_attempt,
                "react_iters_used": react_iters_used,
                "react_max_iters": self.react_max_iters,
                "finished_reason": resolved_reason or "completed",
                "submission_count": max(int(submission_count), 0),
                "duration_seconds": perf_counter() - self._started_at,
                **(
                    {
                        "error_type": type(error).__name__,
                        "error_message": str(error),
                    }
                    if error is not None
                    else {}
                ),
            },
        )


def _react_iters_used(agent: Any) -> int | None:
    state = getattr(agent, "state", None)
    reply_context = getattr(state, "reply_context", None)
    value = getattr(reply_context, "cur_iter", None)
    if value is None:
        value = getattr(state, "cur_iter", None)
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _reply_finished_reason(reply: Any) -> str | None:
    value = getattr(reply, "finished_reason", None)
    resolved = getattr(value, "value", value)
    return str(resolved) if resolved is not None else None


def build_chat_model(
    config: RuntimeConfig,
    *,
    model_name: str | None = None,
) -> OpenAIChatModel | RateLimitedChatModel | PooledChatModel:
    """按统一凭据与当前兼容参数创建 OpenAI Chat 模型。

    三种模式（优先级从高到低）：

    1. key 池（配置了编号附加 key ``XUNJIAN_OPENAI_API_KEY_2..N`` 或任一
       key 额度 ``XUNJIAN_MODEL_KEY_RPM/TPM``）：主 key + 附加 key 轮换，
       429 惩罚默认 60 秒并换 key 重试，每 key 额度按路数均分限流；
    2. 单 key 客户端限流（``XUNJIAN_MODEL_RATE_LIMIT_*`` 任一非 0）：滑动
       窗口 RPM/TPM 限速的透明包装；
    3. 原生模型（现状行为）。
    """
    resolved_model_name = model_name or config.model_name

    def _make_model(api_key: str) -> OpenAIChatModel:
        return OpenAIChatModel(
            credential=OpenAICredential(
                api_key=SecretStr(api_key),
                base_url=config.base_url,
            ),
            model=resolved_model_name,
            stream=False,
            client_kwargs={"timeout": config.model_timeout},
            max_retries=config.model_max_retries,
            retry_delay=config.model_retry_delay,
            context_size=config.model_context_size,
        )

    api_keys = [
        config.api_key.get_secret_value(),
        *config.extra_api_keys,
    ]
    if config.extra_api_keys or config.key_rpm > 0 or config.key_tpm > 0:
        lanes = max(1, config.key_lanes)
        # 额度 0 表示不限流，原样下传；非 0 额度按路数均分（不足 1 时
        # 保底 1，避免 0 被解释成不限而击穿服务商额度）。
        pool = ApiKeyPool(
            api_keys=api_keys,
            per_key_rpm=max(1, config.key_rpm // lanes) if config.key_rpm > 0 else 0,
            per_key_tpm=max(1, config.key_tpm // lanes) if config.key_tpm > 0 else 0,
            deferral_seconds=config.key_deferral_seconds,
            quota_deferral_seconds=config.key_quota_deferral_seconds,
            key_weights=dict(config.api_key_weights),
        )
        return PooledChatModel(pool, _make_model)

    model = _make_model(api_keys[0])
    limiter = make_rate_limiter(
        rpm=config.rate_limit_rpm,
        tpm=config.rate_limit_tpm,
    )
    if limiter is None:
        return model
    return RateLimitedChatModel(model, limiter)


def build_safe_middlewares(
    *,
    record_agent_conversation: RawAgentRecordSink | None,
    call_sequence: CallSequenceAllocator | None = None,
    workflow_phase: str | None = None,
    observe: StageObserver,
    tracing_middleware_factory: Callable[[], Any] | None,
    tracing_failure_suffix: str,
) -> list[Any]:
    """构造不会因运行追踪故障破坏业务执行的中间件列表。"""

    middlewares: list[Any] = []
    if record_agent_conversation is not None:
        middlewares.append(
            AgentConversationRecordingMiddleware(
                record_agent_conversation,
                call_sequence=call_sequence,
                workflow_phase=workflow_phase,
            ),
        )
    try:
        middleware = (
            tracing_middleware_factory()
            if tracing_middleware_factory is not None
            else FaultTolerantTracingMiddleware(
                on_failure=lambda summary: observe(
                    "trace",
                    "AgentScope/OpenTelemetry",
                    f"{summary}，{tracing_failure_suffix}",
                ),
            )
        )
        middlewares.append(middleware)
    except Exception as error:
        observe(
            "trace",
            "AgentScope TracingMiddleware",
            f"初始化失败（{type(error).__name__}），{tracing_failure_suffix}",
        )
    # 伪工具调用修正挂 on_reasoning：每轮推理后检测漏出并注入提示，
    # 构造失败不阻塞执行，行为退回无修正。
    try:
        middlewares.append(PseudoToolCallRepairMiddleware(observe=observe))
    except Exception as error:
        observe(
            "pseudo_tool_call",
            "PseudoToolCallRepairMiddleware",
            f"初始化失败（{type(error).__name__}），本轮不修正伪调用。",
        )
    return middlewares


def emit_observation(
    callback: Callable[[RuntimeObservation], None] | None,
    category: str,
    name: str,
    summary: str,
    details: dict[str, Any] | None = None,
) -> None:
    """发送不影响业务结果的运行观测。"""

    if callback is None:
        return
    try:
        callback(RuntimeObservation(category, name, summary, details or {}))
    except Exception:
        # 运行追踪与开发观测都不能反向破坏业务提交或报告生成。
        return


def message_text(message: Msg) -> str:
    """提取 Agent 回复中的文本块。"""

    return "\n".join(
        block.text
        for block in message.content
        if isinstance(block, TextBlock)
    )


async def drain_async_client_cleanup() -> None:
    """让 SDK 的短生命周期 HTTP 客户端在事件循环关闭前完成清理。"""

    # AgentScope 当前每次 OpenAI 调用都创建临时 AsyncClient；主动触发回收并
    # 让出事件循环，避免其延迟关闭任务落到 asyncio.run 已关闭的循环上。
    gc.collect()
    await asyncio.sleep(0)
    await asyncio.sleep(0.01)
