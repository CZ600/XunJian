"""远程 BGE-M3 编码器（远程向量化服务）的确定性测试。

不触网：httpx.Client 被 MockTransport 替换，仅验证协议行为——
配置解析、批量切分、归一化、可重试状态码与编码器工厂切换。
"""

from __future__ import annotations

import httpx
import numpy as np
import pytest

from xunjianagent.sources.remote_embedding import (
    RemoteEmbeddingEncoder,
    RemoteEmbeddingError,
    _normalize,
    remote_embedding_config_from_env,
)
from xunjianagent.sources.rag_cases import resolve_query_encoder


def _config(**overrides):
    from xunjianagent.sources.remote_embedding import RemoteEmbeddingConfig

    defaults = {
        "base_url": "https://embedding.example/api/embed",
        "api_key": "test-key",
    }
    defaults.update(overrides)
    return RemoteEmbeddingConfig(**defaults)


from xunjianagent.sources.rag_cases import resolve_query_encoder

# monkeypatch 替换的是共享 httpx 模块上的 Client，工厂内部必须用
# import 时快照的原始构造器，避免递归调用被 patch 的自身。
_REAL_CLIENT = httpx.Client


def _mock_client(monkeypatch, handler) -> list[httpx.Client]:
    """把模块内 httpx.Client 替换为 MockTransport 驱动的客户端。"""

    created: list[httpx.Client] = []

    def factory(*args, **kwargs):
        kwargs.pop("base_url", None)
        client = _REAL_CLIENT(transport=httpx.MockTransport(handler), **kwargs)
        created.append(client)
        return client

    monkeypatch.setattr(
        "xunjianagent.sources.remote_embedding.httpx.Client", factory
    )
    return created


def test_config_requires_both_url_and_key() -> None:
    assert remote_embedding_config_from_env({}) is None
    assert (
        remote_embedding_config_from_env(
            {"XUNJIAN_EMBEDDING_BASE_URL": "https://e.example"}
        )
        is None
    )
    assert (
        remote_embedding_config_from_env(
            {"XUNJIAN_EMBEDDING_API_KEY": "k"}
        )
        is None
    )


def test_config_defaults_and_batch_override() -> None:
    config = remote_embedding_config_from_env(
        {
            "XUNJIAN_EMBEDDING_BASE_URL": "https://e.example",
            "XUNJIAN_EMBEDDING_API_KEY": "k",
        }
    )
    assert config is not None
    assert config.model == "bge-m3"
    assert config.batch_size == 32
    assert config.meta_tag.startswith("remote:bge-m3@")

    custom = remote_embedding_config_from_env(
        {
            "XUNJIAN_EMBEDDING_BASE_URL": "https://e.example",
            "XUNJIAN_EMBEDDING_API_KEY": "k",
            "XUNJIAN_EMBEDDING_BATCH_SIZE": "8",
        }
    )
    assert custom is not None
    assert custom.batch_size == 8


def test_encode_batches_and_normalizes(monkeypatch) -> None:
    requests: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = __import__("json").loads(request.content.decode("utf-8"))
        requests.append(body["input"])
        # 每条输入返回一个 4 维向量，模长故意不为一（验证归一化）。
        vectors = [[float(len(text)), 0.0, 0.0, 0.0] for text in body["input"]]
        return httpx.Response(200, json={"embeddings": vectors})

    _mock_client(monkeypatch, handler)
    encoder = RemoteEmbeddingEncoder(_config(batch_size=2))
    result = encoder.encode_queries(["a", "bb", "cc"])

    assert result.shape == (3, 4)
    assert requests == [["a", "bb"], ["cc"]]
    assert np.allclose(np.linalg.norm(result, axis=1), 1.0)
    assert result.dtype == np.float32


def test_retry_on_transient_status_then_success(monkeypatch) -> None:
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        if calls["count"] == 1:
            return httpx.Response(429, text="rate limited")
        return httpx.Response(200, json={"embeddings": [[1.0, 0.0]]})

    monkeypatch.setattr(
        "xunjianagent.sources.remote_embedding.time.sleep", lambda _: None
    )
    _mock_client(monkeypatch, handler)
    encoder = RemoteEmbeddingEncoder(_config())
    result = encoder.encode_queries(["文本"])
    assert result.shape == (1, 2)
    assert calls["count"] == 2


def test_non_retryable_status_raises_immediately(monkeypatch) -> None:
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        return httpx.Response(401, text="bad key")

    _mock_client(monkeypatch, handler)
    encoder = RemoteEmbeddingEncoder(_config(max_retries=3))
    with pytest.raises(RemoteEmbeddingError, match="401"):
        encoder.encode_queries(["文本"])
    assert calls["count"] == 1


def test_count_mismatch_raises(monkeypatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"embeddings": [[1.0, 0.0]]})

    _mock_client(monkeypatch, handler)
    encoder = RemoteEmbeddingEncoder(_config())
    with pytest.raises(RemoteEmbeddingError, match="数量不符"):
        encoder.encode_queries(["a", "b"])


def test_normalize_keeps_zero_vector() -> None:
    vectors = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)
    normalized = _normalize(vectors)
    assert np.allclose(normalized[0], [0.6, 0.8])
    assert np.allclose(normalized[1], [0.0, 0.0])


def test_resolve_query_encoder_prefers_remote(monkeypatch) -> None:
    monkeypatch.setenv("XUNJIAN_EMBEDDING_BASE_URL", "https://e.example")
    monkeypatch.setenv("XUNJIAN_EMBEDDING_API_KEY", "k")
    assert isinstance(resolve_query_encoder(None), RemoteEmbeddingEncoder)

    monkeypatch.delenv("XUNJIAN_EMBEDDING_BASE_URL")
    monkeypatch.delenv("XUNJIAN_EMBEDDING_API_KEY")
    encoder = resolve_query_encoder("some-local-dir")
    assert not isinstance(encoder, RemoteEmbeddingEncoder)


def test_encode_in_batches_resumes_from_cached_shards(
    tmp_path, monkeypatch
) -> None:
    """断点续传：已落盘分片不重编码，缺失批次补齐后拼接。"""

    from scripts.indexing.build_case_index import _encode_in_batches
    from xunjianagent.sources.rag_cases import QueryEncoder

    calls: list[int] = []

    class CountingEncoder:
        def encode_queries(self, queries: list[str]) -> np.ndarray:
            calls.append(len(queries))
            # 每条文本一个 2 维 one-hot 归一化向量，可校验拼接顺序。
            vectors = np.zeros((len(queries), 2), dtype=np.float32)
            for i, text in enumerate(queries):
                vectors[i, 0] = float(int(text))
            return _normalize(vectors)

    texts = [str(i) for i in range(7)]  # 3 批（3+3+1）
    cache = tmp_path / ".embeddings-cache"

    first = _encode_in_batches(
        CountingEncoder(), texts, 3, cache_dir=cache
    )  # type: ignore[arg-type]
    assert calls == [3, 3, 1]
    assert first.shape == (7, 2)

    # 第二次全部命中缓存：零编码调用，结果逐位一致。
    calls.clear()
    second = _encode_in_batches(
        CountingEncoder(), texts, 3, cache_dir=cache
    )  # type: ignore[arg-type]
    assert calls == []
    np.testing.assert_array_equal(first, second)


def test_parse_openai_compatible_response(monkeypatch) -> None:
    """硅基流动等 OpenAI 兼容端点：data[].embedding 按 index 归位。"""

    def handler(request: httpx.Request) -> httpx.Response:
        # 故意乱序返回，验证按 index 排序归位。
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 1, "embedding": [0.0, 1.0]},
                    {"index": 0, "embedding": [1.0, 0.0]},
                ],
                "usage": {"prompt_tokens": 4},
            },
        )

    _mock_client(monkeypatch, handler)
    encoder = RemoteEmbeddingEncoder(_config())
    result = encoder.encode_queries(["第一条", "第二条"])
    # index 0 → [1,0]、index 1 → [0,1]，验证乱序返回按 index 归位。
    assert result[0][0] == pytest.approx(1.0)
    assert result[1][1] == pytest.approx(1.0)
