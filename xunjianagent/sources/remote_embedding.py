# 平台远程 BGE-M3 文本向量化客户端：OpenAI 兼容部署形态之外的
# ollama /api/embed 形态的兼容端点。
# 查询侧与索引构建侧共用；配置经 XUNJIAN_EMBEDDING_* 环境变量注入，
# BASE_URL 与 API_KEY 同时设置时启用远程编码，否则回退本地 bge。
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any

import httpx
import numpy as np

DEFAULT_EMBEDDING_MODEL = "bge-m3"
# 平台服务存在数十秒级的瞬时抖动，读超时须覆盖该窗口。
DEFAULT_REQUEST_TIMEOUT_SECONDS = 120.0
DEFAULT_MAX_RETRIES = 3
DEFAULT_BATCH_SIZE = 32


class RemoteEmbeddingError(RuntimeError):
    """远程向量化服务调用失败（重试耗尽或响应格式异常）。"""


@dataclass(frozen=True, slots=True)
class RemoteEmbeddingConfig:
    """远程 embedding 服务配置；由 XUNJIAN_EMBEDDING_* 环境变量解析。"""

    base_url: str
    api_key: str
    model: str = DEFAULT_EMBEDDING_MODEL
    batch_size: int = DEFAULT_BATCH_SIZE
    timeout_seconds: float = DEFAULT_REQUEST_TIMEOUT_SECONDS
    max_retries: int = DEFAULT_MAX_RETRIES

    @property
    def meta_tag(self) -> str:
        """写入索引 meta 的模型标识（区分本地目录路径形态）。"""

        host = httpx.URL(self.base_url).host or self.base_url
        return f"remote:{self.model}@{host}"


def remote_embedding_config_from_env(
    environment: dict[str, str] | None = None,
) -> RemoteEmbeddingConfig | None:
    """解析远程 embedding 配置；BASE_URL 与 API_KEY 缺任一则返回 None。"""

    values = os.environ if environment is None else environment
    base_url = values.get("XUNJIAN_EMBEDDING_BASE_URL", "").strip()
    api_key = values.get("XUNJIAN_EMBEDDING_API_KEY", "").strip()
    if not base_url or not api_key:
        return None
    model = values.get("XUNJIAN_EMBEDDING_MODEL", "").strip() or DEFAULT_EMBEDDING_MODEL
    try:
        batch_size = int(values.get("XUNJIAN_EMBEDDING_BATCH_SIZE", "").strip())
    except ValueError:
        batch_size = DEFAULT_BATCH_SIZE
    batch_size = max(1, batch_size)
    try:
        timeout_seconds = float(
            values.get("XUNJIAN_EMBEDDING_TIMEOUT_SECONDS", "").strip()
        )
    except ValueError:
        timeout_seconds = DEFAULT_REQUEST_TIMEOUT_SECONDS
    timeout_seconds = max(1.0, timeout_seconds)
    return RemoteEmbeddingConfig(
        base_url=base_url,
        api_key=api_key,
        model=model,
        batch_size=batch_size,
        timeout_seconds=timeout_seconds,
    )


class RemoteEmbeddingEncoder:
    """QueryEncoder 协议实现：调用平台 ollama /api/embed，L2 归一化输出。

    BGE-M3 无需查询侧指令前缀（与本地 bge-base 的差异由各编码器
    自行封装）；查询侧与索引文档侧共用同一编码入口，保证向量空间一致。
    """

    def __init__(self, config: RemoteEmbeddingConfig) -> None:
        self._config = config
        # 显式请求完整 URL：httpx 的 base_url 拼接对不以 / 结尾的
        # 路径会丢弃末段，平台端点恰以 /embed 结尾，不能用 base_url。
        self._client = httpx.Client(
            headers={
                "Authorization": f"Bearer {config.api_key}",
                "Content-Type": "application/json",
            },
            timeout=config.timeout_seconds,
        )

    def encode_queries(self, queries: list[str]) -> np.ndarray:
        """分批编码并拼接，输出归一化 (n, dim) float32 矩阵。"""

        if not queries:
            raise RemoteEmbeddingError("向量化输入不能为空列表")
        chunks: list[np.ndarray] = []
        for start in range(0, len(queries), self._config.batch_size):
            batch = queries[start : start + self._config.batch_size]
            chunks.append(self._encode_batch(batch))
        return np.concatenate(chunks, axis=0)

    def close(self) -> None:
        self._client.close()

    def _encode_batch(self, batch: list[str]) -> np.ndarray:
        payload = {"model": self._config.model, "input": batch}
        last_error: Exception | None = None
        for attempt in range(self._config.max_retries + 1):
            if attempt:
                # 平台抖动窗口可达数十秒，退避上限放大到 45 秒扛过去。
                time.sleep(min(2.0**attempt, 45.0))
            try:
                response = self._client.post(self._config.base_url, json=payload)
            except httpx.HTTPError as error:
                last_error = error
                continue
            if response.status_code in {429, 500, 502, 503, 504}:
                last_error = RemoteEmbeddingError(
                    f"向量化服务返回 {response.status_code}，"
                    f"响应：{response.text[:200]}"
                )
                continue
            if response.status_code != 200:
                raise RemoteEmbeddingError(
                    f"向量化服务返回 {response.status_code}（不重试）："
                    f"{response.text[:200]}"
                )
            vectors = self._parse_embeddings(response.json())
            if len(vectors) != len(batch):
                raise RemoteEmbeddingError(
                    f"向量化返回数量不符：请求 {len(batch)} 条，"
                    f"返回 {len(vectors)} 条"
                )
            return _normalize(np.asarray(vectors, dtype=np.float32))
        raise RemoteEmbeddingError(
            f"向量化服务重试 {self._config.max_retries} 次后仍失败：{last_error}"
        )

    def _parse_embeddings(self, body: Any) -> list[list[float]]:
        if not isinstance(body, dict):
            raise RemoteEmbeddingError(f"向量化响应格式异常：{body!r:.200}")
        # OpenAI 兼容格式（硅基流动等）：data[].embedding 按 index 排序。
        data = body.get("data")
        if isinstance(data, list) and data:
            ordered = sorted(data, key=lambda item: int(item.get("index", 0)))
            vectors = [item.get("embedding") for item in ordered]
            if all(isinstance(vector, list) for vector in vectors):
                return vectors
        # ollama /api/embed 格式：embeddings 为二维数组。
        embeddings = body.get("embeddings")
        if isinstance(embeddings, list) and embeddings:
            return embeddings
        raise RemoteEmbeddingError(f"向量化响应缺少 embeddings：{body!r:.200}")


def _normalize(vectors: np.ndarray) -> np.ndarray:
    """按行 L2 归一化；零向量保持为零。"""

    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    safe = np.where(norms == 0.0, 1.0, norms)
    return (vectors / safe).astype(np.float32)
