# RAG 案例检索索引构建：sqlite-vec 向量 + bm25s 关键词双路索引。
# 用法：
#   uv run python scripts/indexing/build_case_index.py --limit 200  # 冒烟
#   uv run python scripts/indexing/build_case_index.py              # 全量 29,497 条
#   远程 BGE-M3 向量化服务：.env 配置 XUNJIAN_EMBEDDING_BASE_URL/API_KEY 后
#   uv run --env-file .env python scripts/indexing/build_case_index.py --remote
#   可选：--case-database、--index-dir、--model（本地 bge 目录）
# 入索引文本规则与一期原型一致：performance + original_text
# （不含标题与分类名——标题带公司名实体噪声，分类名由路由层负责）。
from __future__ import annotations

import argparse
import os
import shutil
import sqlite3
import time
from pathlib import Path

import numpy as np

from xunjianagent.sources.rag_cases import (
    build_case_search_index,
    load_case_index_rows,
)
from xunjianagent.sources.remote_embedding import (
    RemoteEmbeddingEncoder,
    remote_embedding_config_from_env,
)

PROJECT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_DIR = (
    PROJECT / "var" / "models" / "models"
    / "BAAI--bge-base-zh-v1.5" / "snapshots" / "master"
)
# 默认目录对应的通用模型标识：写入索引元信息，运行时按此解析到本地目录。
DEFAULT_MODEL_ID = "BAAI/bge-base-zh-v1.5"
# 与生产检索侧 RagCaseLibraryTool 的索引目录默认值一致。
DEFAULT_INDEX_DIR = PROJECT / "var" / "case-index"


def load_index_texts(case_database: Path, row_count: int) -> list[str]:
    """按 (document_id, row_index) 顺序读 performance + original_text。"""

    uri = f"file:{case_database.as_posix()}?mode=ro"
    connection = sqlite3.connect(uri, uri=True)
    connection.row_factory = sqlite3.Row
    try:
        rows = connection.execute(
            """
            SELECT r.document_id, r.row_index, r.performance, r.original_text
            FROM results AS r
            ORDER BY r.document_id, r.row_index
            """,
        ).fetchall()
    finally:
        connection.close()
    if len(rows) < row_count:
        raise SystemExit(
            f"案例库行数（{len(rows)}）少于索引输入（{row_count}），"
            "请确认案例库与索引输入一致后重试。",
        )
    from xunjianagent.sources.cases import _decode_legacy_text

    return [
        "\n".join(
            part
            for part in (
                _decode_legacy_text(row["performance"]),
                _decode_legacy_text(row["original_text"]),
            )
            if part
        )
        for row in rows[:row_count]
    ]


def _prepare_cache_dir(cache_dir: Path, model_tag: str) -> None:
    """初始化编码缓存目录；换模型后自动清空旧分片防向量空间混用。"""

    marker = cache_dir / "model.txt"
    if marker.is_file():
        previous = marker.read_text(encoding="utf-8").strip()
        if previous != model_tag:
            print(
                f"编码模型已切换（{previous} → {model_tag}），清空旧缓存分片。",
                flush=True,
            )
            shutil.rmtree(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    marker.write_text(model_tag, encoding="utf-8")


def _encode_in_batches(
    encoder: RemoteEmbeddingEncoder,
    texts: list[str],
    batch_size: int,
    cache_dir: Path,
) -> np.ndarray:
    """分批远程编码，分片落盘支持断点续传。

    平台存在数十秒级瞬时抖动，整跑可能中途失败；每批编码结果写入
    ``cache_dir/batch-XXXX.npy``（临时文件 + 原子替换），重跑自动跳过
    已完成批次，避免数万条已编码成果作废。
    """

    cache_dir.mkdir(parents=True, exist_ok=True)
    total_batches = (len(texts) + batch_size - 1) // batch_size
    resumed = 0
    chunks: list[np.ndarray] = []
    for index, start in enumerate(range(0, len(texts), batch_size), start=1):
        batch = texts[start : start + batch_size]
        shard = cache_dir / f"batch-{index:04d}.npy"
        if shard.is_file():
            chunks.append(np.load(shard))
            resumed += 1
        else:
            chunk = encoder.encode_queries(batch)
            tmp_path = shard.with_suffix(".tmp")
            # np.save 对非 .npy 后缀的路径会自动补 .npy，须用文件对象落盘。
            with tmp_path.open("wb") as handle:
                np.save(handle, chunk)
            tmp_path.replace(shard)
            chunks.append(chunk)
        if index % 20 == 0 or index == total_batches:
            note = f"（续传 {resumed} 批）" if resumed else ""
            print(
                f"  远程编码进度：{index}/{total_batches} 批"
                f"（{min(start + batch_size, len(texts))}/{len(texts)} 条）{note}",
                flush=True,
            )
    return np.concatenate(chunks, axis=0)


def _load_embedding_env_from_dotenv() -> None:
    """从项目根 .env 补读 XUNJIAN_EMBEDDING_* 变量（不覆盖已有环境）。"""

    env_path = PROJECT / ".env"
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if key.startswith("XUNJIAN_EMBEDDING_") and key not in os.environ:
            os.environ[key] = value.strip().strip("'").strip('"')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case-database",
        type=Path,
        default=PROJECT / "results.sqlite3",
        help="案例库 results.sqlite3 路径",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=DEFAULT_INDEX_DIR,
        help="索引输出目录（case_index.sqlite3 + bm25/）",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="embedding 模型；默认本地 var/models 的 bge-base-zh-v1.5",
    )
    parser.add_argument("--limit", type=int, default=0, help="只建前 N 条（冒烟）")
    parser.add_argument(
        "--remote",
        action="store_true",
        help="用 XUNJIAN_EMBEDDING_* 指定的远程 BGE-M3 编码（.env 也会被读取）",
    )
    args = parser.parse_args()

    remote_config = None
    if args.remote:
        remote_config = remote_embedding_config_from_env()
        if remote_config is None:
            # 兼容直接 uv run：从项目根 .env 补读 embedding 三变量。
            _load_embedding_env_from_dotenv()
            remote_config = remote_embedding_config_from_env()
        if remote_config is None:
            raise SystemExit(
                "--remote 需要 XUNJIAN_EMBEDDING_BASE_URL 与 "
                "XUNJIAN_EMBEDDING_API_KEY（可写在项目根 .env）。"
            )

    rows = load_case_index_rows(args.case_database)
    if args.limit:
        rows = rows[: args.limit]
    print(f"读入 {len(rows)} 条案例", flush=True)

    texts = load_index_texts(args.case_database, len(rows))

    if remote_config is not None:
        print(
            f"远程编码 {remote_config.model} @ {remote_config.base_url} ...",
            flush=True,
        )
        encoder = RemoteEmbeddingEncoder(remote_config)
        cache_dir = args.index_dir / ".embeddings-cache"
        _prepare_cache_dir(cache_dir, remote_config.meta_tag)
        started = time.perf_counter()
        embeddings = _encode_in_batches(
            encoder,
            texts,
            remote_config.batch_size,
            cache_dir=cache_dir,
        )
        print(
            f"编码 {len(texts)} 条完成，耗时 {time.perf_counter() - started:.1f}s",
            flush=True,
        )
        model_name = remote_config.meta_tag
    else:
        from sentence_transformers import SentenceTransformer

        model_name = args.model or str(DEFAULT_MODEL_DIR)
        if args.model is None and not DEFAULT_MODEL_DIR.is_dir():
            raise SystemExit(
                f"本地模型目录不存在：{DEFAULT_MODEL_DIR}；"
                "请用 --model 指定模型名或本地目录。",
            )
        # 默认目录写入通用模型标识，使索引可跨机器使用；显式 --model 时按原值记录。
        meta_model = args.model or DEFAULT_MODEL_ID
        print(f"加载模型 {model_name} ...", flush=True)
        model = SentenceTransformer(model_name)
        started = time.perf_counter()
        embeddings = model.encode(
            texts,
            batch_size=128,
            normalize_embeddings=True,
            show_progress_bar=True,
            convert_to_numpy=True,
        ).astype(np.float32)
        print(
            f"编码 {len(texts)} 条完成，耗时 {time.perf_counter() - started:.1f}s",
            flush=True,
        )

    build_case_search_index(
        args.index_dir,
        rows,
        embeddings,
        model_name=meta_model,
        index_texts=texts,
    )
    # 索引落库成功后清理编码缓存分片（断点续传使命完成）。
    cache_dir = args.index_dir / ".embeddings-cache"
    if cache_dir.is_dir():
        shutil.rmtree(cache_dir)
    print(f"索引完成：{args.index_dir}", flush=True)


if __name__ == "__main__":
    main()
