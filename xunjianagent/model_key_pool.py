"""API key 池：负载均衡选 key、429 惩罚与按路数均分的 RPM/TPM 限流。

多路并行分片进程共享同一组 key（主 key + ``XUNJIAN_OPENAI_API_KEY_2..N``
编号附加 key，同一 URL 渠道，在 ``.env`` 运行前配置）。每个进程内的
``ApiKeyPool`` 在每次模型调用前：

1. 在未被 429 惩罚、窗口限流可立即放行的 key 中选「负载分」最低者：
   ``score = max(RPM 占比, TPM 占比) / 权重``（含本次预估 token），并列
   时先比在途请求数、再按轮换平摊——把流量导向最空闲、容量最大的 key；
2. 放行时该 key 的在途计数 +1，调用方用毕 ``release()`` 归还；
3. 调用返回后按 usage 向该 key 的限流窗口记账。

429 处理：捕获 429（含异常 cause 链嗅探）后对该 key 施加默认 60 秒惩罚
（``XUNJIAN_MODEL_429_DEFERRAL_SECONDS``），立即换下一个 key 重试；全部
key 都处于惩罚/限流等待时，等到最早的解禁时刻——即"该 key 推迟一分钟
重试"在单 key 场景下的行为。

额度耗尽与窗口限流的区分：同为 429，"当前 key 额度用尽"（insufficient
quota / 计费余额不足等）在分钟级惩罚后不会恢复，按普通 60 秒惩罚会让池
每分钟回头撞一次已耗尽的 key。嗅探到额度耗尽信号时改用长惩罚（默认
3600 秒，``XUNJIAN_MODEL_QUOTA_DEFERRAL_SECONDS``），把流量稳定导到
其余 key；窗口限流（RPM/TPM 超限）仍用 60 秒短惩罚。

key 权重：``XUNJIAN_OPENAI_API_KEY_WEIGHT``（主 key）与
``_WEIGHT_2..N``（对应编号附加 key）配置该 key 的相对额度倍数（默认
1.0）。权重既影响选 key 倾向（负载分除以权重），也放大该 key 的每路
限额（额度 × 权重 ÷ 路数），使额度不同的 key 按容量比例分担。

增删 key：编辑 ``.env`` 的编号附加 key 后重启（或断点续跑重跑）驱动命令
即生效；key 列表在启动时读取一次，运行中不变。

额度口径：每个 key 的服务商额度（RPM/TPM）由共享该池的并行路数均分
（再按权重放大），即每进程对每 key 限 ``额度 × 权重 ÷ 路数``；无论
如何选 key，单 key 的跨进程总量都不超过其额度。
"""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass
from typing import Any, Callable

from xunjianagent.model_rate_limit import (
    SlidingWindowRateLimiter,
    estimate_request_tokens,
    response_tokens,
)

logger = logging.getLogger(__name__)

# 429 换 key 重试的总次数上限：正常一轮 60 秒惩罚足够恢复；持续超过该
# 上限说明端点异常（非临时限流），把异常抛回上层重试/失败机制。
MAX_RATE_LIMIT_RETRIES = 8


def is_rate_limit_error(error: BaseException) -> bool:
    """嗅探异常链中的 429 限流信号（SDK/AgentScope 可能多层包装）。"""
    seen: BaseException | None = error
    for _ in range(5):
        if seen is None:
            return False
        status = getattr(seen, "status_code", None)
        if status == 429:
            return True
        name = type(seen).__name__
        if "RateLimit" in name:
            return True
        text = str(seen)
        if "429" in text and "rate" in text.lower():
            return True
        seen = seen.__cause__ or seen.__context__
    return False


# 额度耗尽的特征词（小写匹配；中文词不受影响）。仅匹配计费/额度类文案，
# 避免把普通 RPM/TPM 窗口限流误判成长惩罚。
_QUOTA_MARKERS = (
    "insufficient_quota",
    "insufficient quota",
    "exceeded your current quota",
    "quota exceeded",
    "quota has been exhausted",
    "billing_hard_limit",
    "额度不足",
    "额度已用完",
    "额度耗尽",
    "余额不足",
    "欠费",
)


def is_quota_exhausted_error(error: BaseException) -> bool:
    """嗅探异常链中的"额度耗尽"信号（区别于分钟级窗口限流）。

    服务商在 key 额度用尽时通常返回 429/402，文案带 insufficient quota
    或计费余额字样；这类状态在分钟级惩罚后不会恢复，需要按长惩罚处理，
    让池把流量稳定导到其余 key。普通"rate limit"文案不算额度耗尽。
    """
    seen: BaseException | None = error
    for _ in range(5):
        if seen is None:
            return False
        code = str(getattr(seen, "code", "") or "")
        text = f"{code} {seen}".lower()
        if any(marker in text for marker in _QUOTA_MARKERS):
            return True
        seen = seen.__cause__ or seen.__context__
    return False


@dataclass(slots=True)
class _KeyState:
    """池内单个 key 的运行状态。"""

    api_key: str
    limiter: SlidingWindowRateLimiter
    # 相对额度倍数：负载分除以它，且放大每路限额（见模块 docstring）。
    weight: float = 1.0
    # 已放行未归还的请求数：窗口记账要等响应返回，长请求的 TPM 压力在
    # 此期间对负载分不可见，用 in-flight 计数补足。
    outstanding: int = 0
    deferred_until: float = 0.0
    model: Any = None


def _fingerprint(api_key: str) -> str:
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:8]


class ApiKeyPool:
    """进程内 key 池；时钟与等待函数可注入供确定性测试。"""

    def __init__(
        self,
        *,
        api_keys: list[str],
        per_key_rpm: int,
        per_key_tpm: int,
        deferral_seconds: float = 60.0,
        quota_deferral_seconds: float = 3600.0,
        key_weights: dict[str, float] | None = None,
        clock: Callable[[], float] | None = None,
        sleeper: Callable[[float], Any] | None = None,
    ) -> None:
        if not api_keys:
            raise ValueError("key 池不能为空：至少提供主 key")
        self._per_key_rpm = per_key_rpm
        self._per_key_tpm = per_key_tpm
        self._deferral_seconds = deferral_seconds
        self._quota_deferral_seconds = quota_deferral_seconds
        self._clock = clock or time.monotonic
        self._sleeper = sleeper
        self._rr_cursor = 0
        weights = key_weights or {}
        self._states: dict[str, _KeyState] = {
            api_key: self._make_state(api_key, weights.get(api_key, 1.0))
            for api_key in api_keys
        }
        logger.info(
            "[key池] 启用 %d 个 key（权重 %s；指纹 %s）",
            len(self._states),
            ", ".join(
                f"{_fingerprint(key)}={state.weight:g}"
                for key, state in self._states.items()
            ),
            ", ".join(_fingerprint(key) for key in self._states),
        )

    def _make_state(self, api_key: str, weight: float) -> _KeyState:
        kwargs: dict[str, Any] = {"clock": self._clock}
        if self._sleeper is not None:
            kwargs["sleeper"] = self._sleeper
        return _KeyState(
            api_key=api_key,
            # 权重放大该 key 的每路限额（额度 × 权重 ÷ 路数；÷ 路数已由
            # 调用方在 per_key_* 中完成）。额度 0 表示对应维度不限流，
            # 必须原样保留，不得保底成 1。
            limiter=SlidingWindowRateLimiter(
                rpm=round(self._per_key_rpm * weight),
                tpm=round(self._per_key_tpm * weight),
                **kwargs,
            ),
            weight=weight,
        )

    def active_keys(self) -> list[str]:
        return list(self._states)

    async def acquire(self, estimated_tokens: int = 0) -> _KeyState:
        """选负载最低的可用 key 并占用其 RPM 名额；必要时等待最早解禁。"""
        while True:
            now = self._clock()
            candidates = list(self._states.values())
            waits = {
                index: max(
                    0.0,
                    state.deferred_until - now,
                    state.limiter.wait_seconds(estimated_tokens, now),
                )
                for index, state in enumerate(candidates)
            }
            min_wait = min(waits.values())
            if min_wait > 0:
                if self._sleeper is not None:
                    result = self._sleeper(min_wait)
                else:
                    import asyncio

                    result = asyncio.sleep(min_wait)
                if hasattr(result, "__await__"):
                    await result
                continue
            # 可立即放行的 key 中选负载分最低者：窗口用量占比（含本次
            # 预估）除以权重，并列先比在途请求数、再按轮换游标平摊；
            # 游标只在真正放行时推进，等待重查轮不消耗轮换位。
            best = min(
                (candidates[index] for index, wait in waits.items() if wait <= 0),
                key=lambda state: (
                    state.limiter.usage_ratio(estimated_tokens, now) / state.weight,
                    state.outstanding,
                ),
            )
            self._rr_cursor += 1
            await best.limiter.acquire_async(estimated_tokens)
            best.outstanding += 1
            return best

    def release(self, api_key: str) -> None:
        """归还一次在途请求（响应返回、异常或 429 换 key 后调用）。"""
        state = self._states.get(api_key)
        if state is not None and state.outstanding > 0:
            state.outstanding -= 1

    def penalize(self, api_key: str, seconds: float | None = None) -> None:
        """429 惩罚：该 key 在指定时间内不再被选中（默认 60 秒）。"""
        state = self._states.get(api_key)
        if state is None:
            return
        until = self._clock() + (
            seconds if seconds is not None else self._deferral_seconds
        )
        state.deferred_until = max(state.deferred_until, until)
        logger.warning(
            "[key池] key 指纹 %s 被 429 惩罚 %.0f 秒",
            _fingerprint(api_key),
            seconds if seconds is not None else self._deferral_seconds,
        )

    def record(self, api_key: str, tokens: int) -> None:
        state = self._states.get(api_key)
        if state is not None:
            state.limiter.record(tokens)


class PooledChatModel:
    """透明包装：每次调用从 key 池取 key，用该 key 的模型实例执行。

    429 时惩罚该 key 并立即换 key 重试（上限 ``MAX_RATE_LIMIT_RETRIES``
    次，超出后异常抛回上层重试机制）；额度耗尽的 429 用长惩罚
    （``quota_deferral_seconds``），窗口限流用默认 60 秒。属性访问透传到
    首个 key 的模型实例（如 ``context_size``）。
    """

    def __init__(
        self,
        pool: ApiKeyPool,
        model_factory: Callable[[str], Any],
    ) -> None:
        self._pool = pool
        self._model_factory = model_factory
        self._default_model: Any | None = None

    def __getattr__(self, name: str) -> Any:
        if self._default_model is None:
            active = self._pool.active_keys()
            if not active:
                raise AttributeError(name)
            self._default_model = self._model_factory(active[0])
        return getattr(self._default_model, name)

    async def __call__(
        self,
        messages: Any,
        tools: Any = None,
        tool_choice: Any = None,
        **kwargs: Any,
    ) -> Any:
        estimated = estimate_request_tokens(messages)
        attempts = 0
        while True:
            state = await self._pool.acquire(estimated)
            try:
                if state.model is None:
                    state.model = self._model_factory(state.api_key)
                try:
                    response = await state.model(
                        messages, tools=tools, tool_choice=tool_choice, **kwargs,
                    )
                except Exception as error:
                    quota = is_quota_exhausted_error(error)
                    if attempts < MAX_RATE_LIMIT_RETRIES and (
                        quota or is_rate_limit_error(error)
                    ):
                        # 额度耗尽用长惩罚稳定切走；窗口限流用默认短惩罚。
                        self._pool.penalize(
                            state.api_key,
                            self._pool._quota_deferral_seconds if quota else None,
                        )
                        attempts += 1
                        continue
                    raise
                self._pool.record(state.api_key, response_tokens(response))
                return response
            finally:
                # 响应、异常、429 换 key 重试三条路径都要归还该 key 的
                # 在途名额（continue 触发 finally 后才回到循环头）。
                self._pool.release(state.api_key)
