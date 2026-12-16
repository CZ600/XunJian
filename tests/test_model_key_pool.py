"""API key 池的确定性测试（虚拟时钟与注入模型，不等待、不调真实端点）。"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

import pytest

from xunjianagent.model_key_pool import (
    ApiKeyPool,
    PooledChatModel,
    is_quota_exhausted_error,
    is_rate_limit_error,
)
from xunjianagent.model_rate_limit import SlidingWindowRateLimiter


class _FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def sleeper(self, seconds: float) -> None:
        assert seconds >= 0
        self.now += seconds


@dataclass
class _Usage:
    input_tokens: int = 10
    output_tokens: int = 5


@dataclass
class _Response:
    usage: _Usage | None = None


class _RateLimitError(Exception):
    status_code = 429


def _pool(
    api_keys: list[str],
    *,
    rpm: int = 0,
    tpm: int = 0,
    deferral: float = 60.0,
    quota_deferral: float = 3600.0,
) -> tuple[ApiKeyPool, _FakeClock]:
    clock = _FakeClock()
    pool = ApiKeyPool(
        api_keys=api_keys,
        per_key_rpm=rpm,
        per_key_tpm=tpm,
        deferral_seconds=deferral,
        quota_deferral_seconds=quota_deferral,
        clock=clock,
        sleeper=clock.sleeper,
    )
    return pool, clock


def test_空池拒绝构造() -> None:
    with pytest.raises(ValueError, match="key 池不能为空"):
        ApiKeyPool(api_keys=[], per_key_rpm=60, per_key_tpm=1_500_000)


def test_轮换选key并按key独立记账() -> None:
    pool, _clock = _pool(["sk-a", "sk-b"])

    first = asyncio.run(pool.acquire())
    pool.record(first.api_key, 100)
    second = asyncio.run(pool.acquire())
    pool.record(second.api_key, 50)

    assert {first.api_key, second.api_key} == {"sk-a", "sk-b"}
    # 各 key 记账独立
    tokens = {
        key: sum(e.tokens for e in state.limiter._events)
        for key, state in pool._states.items()
    }
    assert tokens == {first.api_key: 100, second.api_key: 50}


def test_429惩罚换key与全部惩罚时等到解禁() -> None:
    pool, clock = _pool(["sk-a", "sk-b"], deferral=60.0)

    first = asyncio.run(pool.acquire())
    pool.penalize(first.api_key)  # 429：惩罚 60 秒
    second = asyncio.run(pool.acquire())
    assert second.api_key != first.api_key  # 立即换 key，不等待

    pool.penalize(second.api_key)  # 全部被惩罚 → 等到最早解禁
    third = asyncio.run(pool.acquire())
    assert clock.now == 1060.0
    assert third.api_key == first.api_key  # 先解禁的被再次选中


def test_每key限流额度生效() -> None:
    pool, clock = _pool(["sk-a", "sk-b"], rpm=1)

    first = asyncio.run(pool.acquire())
    assert first.api_key in {"sk-a", "sk-b"}
    # 同 key 第二次被 RPM 拦：等待 60 秒滑出窗口（另一 key 仍即时可用）
    again = asyncio.run(pool.acquire())
    assert again.api_key != first.api_key
    pool.penalize(again.api_key)
    third = asyncio.run(pool.acquire())
    assert clock.now == 1060.0
    assert third.api_key == first.api_key


def test_429异常嗅探() -> None:
    assert is_rate_limit_error(_RateLimitError("too many requests"))

    class Wrapped(Exception):
        pass

    wrapped = Wrapped("调用失败")
    wrapped.__cause__ = _RateLimitError("rate limit exceeded")
    assert is_rate_limit_error(wrapped)
    assert not is_rate_limit_error(ValueError("普通错误"))
    assert not is_rate_limit_error(Wrapped("404 not found"))


def test_包装模型429换key重试与记账() -> None:
    calls: list[str] = []

    class _FailingFirstKeyModel:
        async def __call__(self, messages, tools=None, tool_choice=None, **kw):
            raise _RateLimitError("rate limit exceeded")

    class _OkModel:
        context_size = 256_000

        async def __call__(self, messages, tools=None, tool_choice=None, **kw):
            calls.append("ok")
            return _Response(usage=_Usage(input_tokens=30, output_tokens=10))

    def factory(api_key: str):
        return _FailingFirstKeyModel() if api_key == "sk-a" else _OkModel()

    pool, _clock = _pool(["sk-a", "sk-b"])
    model = PooledChatModel(pool, factory)

    response = asyncio.run(model(["消息"]))
    assert response.usage.input_tokens == 30
    assert calls == ["ok"]
    # sk-a 被惩罚：后续调用不会再选它
    state = asyncio.run(pool.acquire())
    assert state.api_key == "sk-b"


def test_包装模型持续429超过上限后抛出() -> None:
    class _Always429:
        async def __call__(self, messages, tools=None, tool_choice=None, **kw):
            raise _RateLimitError("rate limit exceeded")

    pool, clock = _pool(["sk-a"])
    model = PooledChatModel(pool, lambda key: _Always429())
    with pytest.raises(_RateLimitError):
        asyncio.run(model(["消息"]))
    # 每次重试前全池被惩罚 → 等待解禁，8 次重试后放弃
    assert clock.now >= 1000.0 + 8 * 60.0


def _runtime_config(environment: dict[str, str]):
    from pydantic import SecretStr

    from xunjianagent.config import RuntimeConfig

    merged = {
        "XUNJIAN_OPENAI_BASE_URL": "https://api.example.com/v1",
        "XUNJIAN_OPENAI_API_KEY": "sk-main",
        "XUNJIAN_MODEL_NAME": "test-model",
        **environment,
    }
    return RuntimeConfig.from_env(merged)


def test_编号附加key非连续读取() -> None:
    config = _runtime_config({
        # 编号可不连续：只有 _2 与 _5 存在
        "XUNJIAN_OPENAI_API_KEY_2": "sk-2",
        "XUNJIAN_OPENAI_API_KEY_5": "sk-5",
        "XUNJIAN_OPENAI_API_KEY_3": "",  # 空值视为缺失
    })
    assert config.extra_api_keys == ("sk-2", "sk-5")

    assert _runtime_config({}).extra_api_keys == ()


def test_build_chat_model三种模式() -> None:
    from xunjianagent.agent_runtime import build_chat_model

    # 无池化配置：原生模型
    plain = build_chat_model(_runtime_config({}))
    assert type(plain).__name__ == "OpenAIChatModel"

    # 单 key 限流（RATE_LIMIT_*）
    limited = build_chat_model(_runtime_config({
        "XUNJIAN_MODEL_RATE_LIMIT_RPM": "30",
    }))
    assert isinstance(limited, __import__(
        "xunjianagent.model_rate_limit", fromlist=["RateLimitedChatModel"],
    ).RateLimitedChatModel)

    # key 池：附加 key 或 key 额度任一存在即启用，主 key 在池内
    pooled = build_chat_model(_runtime_config({
        "XUNJIAN_OPENAI_API_KEY_2": "sk-2",
        "XUNJIAN_MODEL_KEY_RPM": "60",
        "XUNJIAN_MODEL_KEY_TPM": "1500000",
        "XUNJIAN_MODEL_KEY_LANES": "4",
    }))
    assert isinstance(pooled, PooledChatModel)
    assert sorted(pooled._pool.active_keys()) == ["sk-2", "sk-main"]
    # 每 key 每路限额 = 额度 ÷ 路数
    assert pooled._pool._per_key_rpm == 15
    assert pooled._pool._per_key_tpm == 375_000

    # 只配额度（单 key）也走池：获得限流与 429 惩罚能力
    single = build_chat_model(_runtime_config({
        "XUNJIAN_MODEL_KEY_RPM": "60",
    }))
    assert isinstance(single, PooledChatModel)
    assert single._pool.active_keys() == ["sk-main"]


def test_池内限流器复用同一虚拟时钟() -> None:
    # 回归：池构造的每个限流器都必须接到池的时钟/等待注入，
    # 否则确定性测试与真实等待行为分裂。
    clock = _FakeClock()
    pool = ApiKeyPool(
        api_keys=["sk-a"], per_key_rpm=0, per_key_tpm=100,
        clock=clock, sleeper=clock.sleeper,
    )
    state = asyncio.run(pool.acquire(100))
    pool.record(state.api_key, 100)
    asyncio.run(pool.acquire(100))
    assert clock.now == 1060.0


def test_负载感知避开窗口用量高的key() -> None:
    pool, _clock = _pool(["sk-a", "sk-b"], rpm=60, tpm=1000)

    # sk-a 窗口内已记账 900 token（TPM 占用 90%）→ 新请求导向 sk-b
    pool.record("sk-a", 900)
    state = asyncio.run(pool.acquire(100))
    assert state.api_key == "sk-b"


def test_限流器用量占比含本次预估() -> None:
    limiter = SlidingWindowRateLimiter(rpm=10, tpm=1000, clock=_FakeClock())
    assert limiter.usage_ratio(200) == pytest.approx(0.2)  # max(1/10, 200/1000)
    limiter.record(500)
    assert limiter.usage_ratio(200) == pytest.approx(0.7)  # max(1/10, 700/1000)


def test_在途计数避让与归还() -> None:
    pool, _clock = _pool(["sk-a", "sk-b"])

    # 窗口无记账（额度 0 不限）时，在途计数让并发 acquire 分到不同 key
    first = asyncio.run(pool.acquire())
    second = asyncio.run(pool.acquire())
    assert first.api_key != second.api_key
    assert pool._states[first.api_key].outstanding == 1

    pool.release(first.api_key)
    assert pool._states[first.api_key].outstanding == 0
    # 归还后重复 release 无副作用
    pool.release(first.api_key)
    assert pool._states[first.api_key].outstanding == 0


def test_包装模型调用后归还全部在途名额() -> None:
    class _OkModel:
        async def __call__(self, messages, tools=None, tool_choice=None, **kw):
            return _Response(usage=_Usage())

    pool, _clock = _pool(["sk-a", "sk-b"])
    model = PooledChatModel(pool, lambda key: _OkModel())

    asyncio.run(model(["消息"]))
    assert all(state.outstanding == 0 for state in pool._states.values())


def test_权重放大限额并主导选key() -> None:
    clock = _FakeClock()
    pool = ApiKeyPool(
        api_keys=["sk-a", "sk-b"],
        per_key_rpm=60,
        per_key_tpm=0,
        key_weights={"sk-a": 2.0},
        clock=clock,
        sleeper=clock.sleeper,
    )
    # 权重放大该 key 的每路限额：60 × 2
    assert pool._states["sk-a"].limiter.rpm == 120
    assert pool._states["sk-b"].limiter.rpm == 60

    # sk-a 负载分 (1/120)/2 始终低于 sk-b (1/60)/1，连续承担到占比追平
    picked = [asyncio.run(pool.acquire()).api_key for _ in range(4)]
    assert picked == ["sk-a", "sk-a", "sk-a", "sk-b"]


def test_config读取每key权重() -> None:
    config = _runtime_config({
        "XUNJIAN_OPENAI_API_KEY_2": "sk-2",
        "XUNJIAN_OPENAI_API_KEY_5": "sk-5",
        "XUNJIAN_OPENAI_API_KEY_WEIGHT": "2",
        "XUNJIAN_OPENAI_API_KEY_WEIGHT_2": "0.5",
        "XUNJIAN_OPENAI_API_KEY_WEIGHT_5": "4",
        # _3 没有 key，权重即使配置也不收录
        "XUNJIAN_OPENAI_API_KEY_WEIGHT_3": "9",
    })
    assert dict(config.api_key_weights) == {
        "sk-main": 2.0,
        "sk-2": 0.5,
        "sk-5": 4.0,
    }
    assert _runtime_config({}).api_key_weights == ()


def test_config非法权重报错() -> None:
    with pytest.raises(Exception, match="必须是正数"):
        _runtime_config({"XUNJIAN_OPENAI_API_KEY_WEIGHT": "0"})
    with pytest.raises(Exception, match="必须是数值"):
        _runtime_config({
            "XUNJIAN_OPENAI_API_KEY_2": "sk-2",
            "XUNJIAN_OPENAI_API_KEY_WEIGHT_2": "abc",
        })


def test_额度耗尽异常嗅探() -> None:
    class _QuotaError(Exception):
        status_code = 429
        code = "insufficient_quota"

    assert is_quota_exhausted_error(_QuotaError("quota exceeded"))
    assert is_quota_exhausted_error(
        _RateLimitError("You exceeded your current quota")
    )
    assert is_quota_exhausted_error(_RateLimitError("余额不足，请充值"))

    class Wrapped(Exception):
        pass

    wrapped = Wrapped("调用失败")
    wrapped.__cause__ = _QuotaError("billing_hard_limit_reached")
    assert is_quota_exhausted_error(wrapped)
    # 普通窗口限流与无关错误不算额度耗尽
    assert not is_quota_exhausted_error(_RateLimitError("rate limit exceeded"))
    assert not is_quota_exhausted_error(ValueError("普通错误"))


def test_额度耗尽长惩罚并稳定切key() -> None:
    class _QuotaExhaustedModel:
        async def __call__(self, messages, tools=None, tool_choice=None, **kw):
            raise _RateLimitError("You exceeded your current quota")

    class _OkModel:
        async def __call__(self, messages, tools=None, tool_choice=None, **kw):
            return _Response(usage=_Usage())

    calls: list[str] = []

    def factory(api_key: str):
        if api_key == "sk-a":

            class _Fail(_QuotaExhaustedModel):
                async def __call__(self, messages, tools=None, tool_choice=None, **kw):
                    calls.append("sk-a")
                    return await super().__call__(
                        messages, tools=tools, tool_choice=tool_choice, **kw,
                    )

            return _Fail()

        class _Ok(_OkModel):
            async def __call__(self, messages, tools=None, tool_choice=None, **kw):
                calls.append("sk-b")
                return await super().__call__(
                    messages, tools=tools, tool_choice=tool_choice, **kw,
                )

        return _Ok()

    pool, clock = _pool(["sk-a", "sk-b"], deferral=60.0, quota_deferral=3600.0)
    model = PooledChatModel(pool, factory)

    asyncio.run(model(["消息"]))
    # 额度耗尽只撞一次 sk-a，之后稳定落在 sk-b
    assert calls == ["sk-a", "sk-b"]
    # 用同一虚拟时钟推进 1 小时内再调用，sk-a 不再被选中
    for _ in range(5):
        asyncio.run(model(["消息"]))
    assert calls[1:] == ["sk-b"] * 6
    # sk-a 的解禁时刻 = 首次惩罚时刻 + 3600
    assert pool._states["sk-a"].deferred_until == 1000.0 + 3600.0


def test_窗口限流仍用短惩罚() -> None:
    class _RateLimitedModel:
        async def __call__(self, messages, tools=None, tool_choice=None, **kw):
            raise _RateLimitError("rate limit exceeded")

    class _OkModel:
        async def __call__(self, messages, tools=None, tool_choice=None, **kw):
            return _Response(usage=_Usage())

    def factory(api_key: str):
        return _RateLimitedModel() if api_key == "sk-a" else _OkModel()

    pool, clock = _pool(["sk-a", "sk-b"], deferral=60.0, quota_deferral=3600.0)
    model = PooledChatModel(pool, factory)

    asyncio.run(model(["消息"]))
    assert pool._states["sk-a"].deferred_until == 1000.0 + 60.0


def test_config读取额度惩罚时长() -> None:
    assert _runtime_config({}).key_quota_deferral_seconds == 3600.0
    assert _runtime_config({
        "XUNJIAN_MODEL_QUOTA_DEFERRAL_SECONDS": "1800",
    }).key_quota_deferral_seconds == 1800.0
