"""模型调用限流：对单个 API key 的 RPM/TPM 做 60 秒滑动窗口限速。

服务提供商限流按单个 key 分别计算（默认 RPM 60 / TPM 1,500,000）。本模块
在 ``build_chat_model`` 出口以透明包装实现：

- 请求发出前 ``acquire_async``：窗口内请求数或 token 数（含本次预估）将
  超额时，等待到最早事件滑出窗口；
- 响应返回后 ``record``：按 ``ChatUsage`` 的 input/output/cache 全量记账
  （保守口径：缓存 token 若被服务商计入也不会漏算）。

额度按"进程内单 key"语义配置：一个 key 挂多路分片进程时，每路额度由
驱动脚本按 key 额度 ÷ 路数注入（进程间不做跨进程协调）。
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable

logger = logging.getLogger(__name__)

_RATE_WINDOW_SECONDS = 60.0
# acquire 的 token 预估只用于事前拦截（请求实际用量返回后才精确保账），
# 粗估按消息文本字符数的一半（中文偏保守）加固定头部余量。
_ESTIMATE_CHARS_PER_TOKEN = 2
_ESTIMATE_FLOOR_TOKENS = 512


@dataclass(slots=True)
class _WindowEvent:
    """窗口内一次记账：请求数与 token 数（二者可独立出现）。"""

    ts: float
    requests: int
    tokens: int


class SlidingWindowRateLimiter:
    """RPM/TPM 滑动窗口限流器；额度 0 表示对应维度不限。

    时钟与等待函数可注入，供确定性测试推进虚拟时间。
    """

    def __init__(
        self,
        *,
        rpm: int = 0,
        tpm: int = 0,
        window: float = _RATE_WINDOW_SECONDS,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], Any] | None = None,
    ) -> None:
        self.rpm = max(0, int(rpm))
        self.tpm = max(0, int(tpm))
        self._window = window
        self._clock = clock
        self._sleeper = sleeper or asyncio.sleep
        self._events: deque[_WindowEvent] = deque()

    def _prune(self, now: float) -> None:
        horizon = now - self._window
        while self._events and self._events[0].ts <= horizon:
            self._events.popleft()

    def _used(self) -> tuple[int, int]:
        requests = sum(event.requests for event in self._events)
        tokens = sum(event.tokens for event in self._events)
        return requests, tokens

    def wait_seconds(
        self,
        estimated_tokens: int,
        now: float | None = None,
    ) -> float:
        """返回需等待的秒数（0 = 可立即放行）；不修改事件流。

        公开给 key 池比较各 key 的可用性（选等待最小的 key）。
        """
        if now is None:
            now = self._clock()
        self._prune(now)
        requests, tokens = self._used()
        blocked_until: list[float] = []
        if self.rpm and requests >= self.rpm:
            blocked_until.append(self._events[0].ts + self._window)
        if self.tpm and tokens + min(estimated_tokens, self.tpm) > self.tpm:
            # 需腾出的 token 量；上限 clamp 到当前窗口总量（最多等全部事件
            # 滑出，保证等待时间有限、条件必然可满足）。
            need = min(
                min(estimated_tokens, self.tpm) - (self.tpm - tokens),
                tokens,
            )
            if need > 0:
                freed = 0
                release = self._events[0].ts + self._window
                for event in self._events:
                    if freed >= need:
                        break
                    freed += event.tokens
                    release = event.ts + self._window
                blocked_until.append(release)
            else:
                # tokens 已超限（单请求记账爆表）：等全部事件滑出窗口。
                blocked_until.append(self._events[0].ts + self._window)
        if not blocked_until:
            return 0.0
        return max(0.0, max(blocked_until) - now)

    def usage_ratio(
        self,
        estimated_tokens: int,
        now: float | None = None,
    ) -> float:
        """返回窗口用量占比（含本次预估），供 key 池做负载感知选 key。

        占比 = max(请求数+1)/RPM, (token 数+预估)/TPM)；额度为 0 的维度
        不参与（视为不饱和）。数值越大表示该 key 越接近限流。
        """
        if now is None:
            now = self._clock()
        self._prune(now)
        requests, tokens = self._used()
        ratios: list[float] = []
        if self.rpm:
            ratios.append((requests + 1) / self.rpm)
        if self.tpm:
            ratios.append((tokens + min(estimated_tokens, self.tpm)) / self.tpm)
        return max(ratios, default=0.0)

    async def acquire_async(self, estimated_tokens: int = 0) -> None:
        """阻塞（异步等待）直到本请求可放行，然后占用一个 RPM 名额。"""
        while True:
            now = self._clock()
            self._prune(now)
            wait = self.wait_seconds(estimated_tokens, now)
            if wait <= 0:
                break
            logger.info(
                "[限流] 等待 %.1f 秒（RPM=%s TPM=%s 预估 %d token）",
                wait, self.rpm or "不限", self.tpm or "不限", estimated_tokens,
            )
            await_result = self._sleeper(wait)
            if inspect.isawaitable(await_result):
                await await_result
        self._events.append(_WindowEvent(ts=self._clock(), requests=1, tokens=0))

    def record(self, tokens: int) -> None:
        """响应返回后按实际 token 记账（与 RPM 占位相互独立）。"""
        if tokens > 0:
            self._events.append(
                _WindowEvent(ts=self._clock(), requests=0, tokens=tokens),
            )


def estimate_request_tokens(messages: Any) -> int:
    """按消息文本字符数粗估一次请求的 token（事前拦截用，非精确）。"""
    total_chars = 0
    for message in messages or ():
        total_chars += len(str(getattr(message, "content", message)))
    return total_chars // _ESTIMATE_CHARS_PER_TOKEN + _ESTIMATE_FLOOR_TOKENS


def response_tokens(response: Any) -> int:
    """从 ChatResponse.usage 取保守 token 总量；无 usage 记 0。"""
    usage = getattr(response, "usage", None)
    if usage is None:
        return 0

    def _value(name: str) -> int:
        raw = getattr(usage, name, None)
        try:
            return int(raw or 0)
        except (TypeError, ValueError):
            return 0

    return (
        _value("input_tokens")
        + _value("output_tokens")
        + _value("cache_creation_input_tokens")
        + _value("cache_input_tokens")
    )


class RateLimitedChatModel:
    """透明包装 ``OpenAIChatModel``：调用前限流、响应后记账。

    未知属性透传内层模型（如 ``context_size``），对 AgentScope 调用方保持
    与原生模型一致的表面行为。
    """

    def __init__(self, inner: Any, limiter: SlidingWindowRateLimiter) -> None:
        self._inner = inner
        self._limiter = limiter

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    async def __call__(
        self,
        messages: Any,
        tools: Any = None,
        tool_choice: Any = None,
        **kwargs: Any,
    ) -> Any:
        await self._limiter.acquire_async(estimate_request_tokens(messages))
        response = await self._inner(
            messages, tools=tools, tool_choice=tool_choice, **kwargs,
        )
        # stream=False 返回 ChatResponse；流式生成器无法在此拿到最终
        # usage，与 metrics 口径一致：只对完整响应记账。
        self._limiter.record(response_tokens(response))
        return response


def make_rate_limiter(
    *,
    rpm: int,
    tpm: int,
    clock: Callable[[], float] | None = None,
    sleeper: Callable[[float], Any] | None = None,
) -> SlidingWindowRateLimiter | None:
    """两额度都为 0（默认）时返回 None——保持无限流的现状行为。"""
    if rpm <= 0 and tpm <= 0:
        return None
    kwargs: dict[str, Any] = {}
    if clock is not None:
        kwargs["clock"] = clock
    if sleeper is not None:
        kwargs["sleeper"] = sleeper
    return SlidingWindowRateLimiter(rpm=rpm, tpm=tpm, **kwargs)
