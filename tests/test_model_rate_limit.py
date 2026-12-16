"""模型调用限流器的确定性测试（虚拟时钟，不等待真实时间、不调模型）。"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

import pytest

from xunjianagent.config import RuntimeConfig
from xunjianagent.model_rate_limit import (
    RateLimitedChatModel,
    SlidingWindowRateLimiter,
    estimate_request_tokens,
    make_rate_limiter,
    response_tokens,
)


class _FakeClock:
    """手动推进的虚拟单调时钟；sleeper 直接把时钟推到等待结束。"""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def sleeper(self, seconds: float) -> None:
        assert seconds >= 0
        self.now += seconds


@dataclass
class _Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_input_tokens: int = 0


@dataclass
class _Response:
    usage: _Usage | None = None


def _limiter(rpm: int = 0, tpm: int = 0) -> tuple[SlidingWindowRateLimiter, _FakeClock]:
    clock = _FakeClock()
    limiter = SlidingWindowRateLimiter(
        rpm=rpm, tpm=tpm, clock=clock, sleeper=clock.sleeper,
    )
    return limiter, clock


def test_rpm窗口内拦截与滑出放行() -> None:
    limiter, clock = _limiter(rpm=2)
    asyncio.run(limiter.acquire_async())
    asyncio.run(limiter.acquire_async())
    # 第 3 次被拦：等到最早一次请求（t=1000）滑出 60 秒窗口
    asyncio.run(limiter.acquire_async())
    assert clock.now == 1060.0
    # record 不占 RPM 名额
    limiter.record(999_999)
    asyncio.run(limiter.acquire_async())


def test_tpm按实际用量记账并在窗口外释放() -> None:
    limiter, clock = _limiter(tpm=1000)
    asyncio.run(limiter.acquire_async(100))
    limiter.record(900)
    # 窗口已用 900，预估 200 会超额 → 等 900 记账滑出窗口（t=1000 → 1060）
    asyncio.run(limiter.acquire_async(200))
    assert clock.now == 1060.0
    # 预估不超余量时立即放行
    asyncio.run(limiter.acquire_async(100))
    assert clock.now == 1060.0


def test_tpm记账后超限的下一请求被拦() -> None:
    limiter, clock = _limiter(tpm=1000)
    asyncio.run(limiter.acquire_async(0))
    limiter.record(1200)  # 单请求爆表：tokens > tpm
    asyncio.run(limiter.acquire_async(100))
    assert clock.now == 1060.0  # 等全部事件滑出，等待时间有限


def test_零额度不限流() -> None:
    limiter, clock = _limiter(rpm=0, tpm=0)
    for _ in range(10):
        asyncio.run(limiter.acquire_async(10_000_000))
        limiter.record(10_000_000)
    assert clock.now == 1000.0
    assert make_rate_limiter(rpm=0, tpm=0) is None


def test_预估与响应token折算() -> None:
    assert estimate_request_tokens([]) == 512  # 固定头部余量
    assert estimate_request_tokens(["x" * 2000]) == 1512

    response = _Response(usage=_Usage(
        input_tokens=100, output_tokens=20,
        cache_creation_input_tokens=3, cache_input_tokens=7,
    ))
    assert response_tokens(response) == 130
    assert response_tokens(_Response(usage=None)) == 0
    assert response_tokens(object()) == 0


def test_包装模型透传记账与属性() -> None:
    class _Inner:
        context_size = 256_000

        def __init__(self) -> None:
            self.calls: list[tuple[Any, ...]] = []

        async def __call__(self, messages, tools=None, tool_choice=None, **kw):
            self.calls.append((messages, tools, tool_choice, kw))
            return _Response(usage=_Usage(input_tokens=10, output_tokens=5))

    inner = _Inner()
    limiter, _clock = _limiter(tpm=100)
    model = RateLimitedChatModel(inner, limiter)

    response = asyncio.run(model(["abc"], tools=[{"x": 1}], foo="bar"))
    assert response.usage.input_tokens == 10
    assert inner.calls == [(["abc"], [{"x": 1}], None, {"foo": "bar"})]
    assert model.context_size == 256_000  # 属性透传
    _requests, tokens = limiter._used()
    assert tokens == 15  # 响应后已按 usage 记账


def test_限流配置项解析() -> None:
    config = RuntimeConfig.from_env({
        "XUNJIAN_OPENAI_BASE_URL": "https://api.example.com/v1",
        "XUNJIAN_OPENAI_API_KEY": "sk-test",
        "XUNJIAN_MODEL_NAME": "test-model",
        "XUNJIAN_MODEL_RATE_LIMIT_RPM": "30",
        "XUNJIAN_MODEL_RATE_LIMIT_TPM": "750000",
    })
    assert config.rate_limit_rpm == 30
    assert config.rate_limit_tpm == 750_000

    default = RuntimeConfig.from_env({
        "XUNJIAN_OPENAI_BASE_URL": "https://api.example.com/v1",
        "XUNJIAN_OPENAI_API_KEY": "sk-test",
        "XUNJIAN_MODEL_NAME": "test-model",
    })
    assert default.rate_limit_rpm == 0
    assert default.rate_limit_tpm == 0

    with pytest.raises(Exception):
        RuntimeConfig.from_env({
            "XUNJIAN_OPENAI_BASE_URL": "https://api.example.com/v1",
            "XUNJIAN_OPENAI_API_KEY": "sk-test",
            "XUNJIAN_MODEL_NAME": "test-model",
            "XUNJIAN_MODEL_RATE_LIMIT_RPM": "-1",
        })


def test_build_chat_model按配置包装限流() -> None:
    from pydantic import SecretStr

    from xunjianagent.agent_runtime import build_chat_model

    credential = SecretStr("sk-test")

    unlimited = build_chat_model(RuntimeConfig(
        base_url="https://api.example.com/v1",
        api_key=credential,
        model_name="test-model",
    ))
    assert not isinstance(unlimited, RateLimitedChatModel)

    limited = build_chat_model(RuntimeConfig(
        base_url="https://api.example.com/v1",
        api_key=credential,
        model_name="test-model",
        rate_limit_rpm=30,
        rate_limit_tpm=750_000,
    ))
    assert isinstance(limited, RateLimitedChatModel)
