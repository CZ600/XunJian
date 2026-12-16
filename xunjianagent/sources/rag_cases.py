"""RAG 案例库检索：dense + BM25 双路召回与 RRF 融合的确定性混合检索。

索引由 ``scripts/build_case_index.py`` 离线构建（sqlite-vec 向量 +
bm25s 关键词，语料顺序与 cases.rowid 一致），本模块只读；原文权威仍在
``results.sqlite3``，读取经 ``CaseLibraryTool.read_case``，句柄体系
``case:{document_id_b64}:{row_index}`` 与分类浏览路径完全一致。

检索链路无 LLM、无采样：同输入必同输出，平局按
(document_id, row_index) 字典序排定。
"""

from __future__ import annotations

import sqlite3
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from xunjianagent.sources.cases import (
    CaseCandidate,
    CaseLibraryTool,
    _decode_legacy_text,
)

if TYPE_CHECKING:
    from xunjianagent.risk_hypothesis.types import IndustrySignal

# bge 检索场景的查询侧指令前缀（官方推荐；案例侧不加）。
QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："
# RRF 融合常数；单路第 1 名贡献 1/(RRF_K+1)。
RRF_K = 60
# 行业软加权（RRF 分数单位约 1/RRF_K ≈ 0.0167；只影响同分段内的次序）。
# (同行业名, 同申万一级)
INDUSTRY_BONUS = (0.010, 0.005)
# 同公司路置顶条数：目标公司自身历史问询是最强先验。
SELF_COMPANY_TOP = 3
# sqlite-vec KNN 的 k 硬上限。
SQLITE_VEC_KNN_LIMIT = 4096
# 索引文件名约定（与构建脚本、一期原型一致）。
INDEX_DATABASE_NAME = "case_index.sqlite3"
INDEX_BM25_DIR_NAME = "bm25"
# 候选数量与分类浏览路径同范围。
CASE_LIMIT_RANGE = (1, 100)


def local_model_dir(model_name: str) -> Path:
    """模型标识对应的本地存放目录：``var/models/models/<组织>--<名称>/snapshots/master``。

    源码运行时以项目根为基准；PyInstaller 打包运行时以可执行文件所在目录为基准。
    """

    if getattr(sys, "frozen", False):
        root = Path(sys.executable).resolve().parent
    else:
        root = Path(__file__).resolve().parents[2]
    organization, _, name = model_name.partition("/")
    return root / "var" / "models" / "models" / f"{organization}--{name}" / "snapshots" / "master"


def resolve_local_model(model_name: str | None) -> str | None:
    """把模型名解析为可离线加载的本地目录，本地没有时原样返回。

    索引元信息记录的是模型标识（如 ``BAAI/bge-base-zh-v1.5``）。模型已放在
    本地默认目录时直接离线加载，避免每次查询都去模型站检查；本地没有时
    交由 sentence-transformers 按标识下载。
    """

    if not model_name or Path(model_name).is_dir():
        return model_name
    candidate = local_model_dir(model_name)
    return str(candidate) if candidate.is_dir() else model_name


@dataclass(frozen=True, slots=True)
class CaseIndexRow:
    """索引内一条案例的元数据行；original_text 不入索引。"""

    ordinal: int
    source_id: str
    document_id: str
    row_index: int
    company_code: str
    letter_year: int
    letter_type: str
    primary_type: str
    secondary_type: str
    performance: str
    title: str

    @property
    def index_text(self) -> str:
        """入向量库文本：表现概括 + 原文由构建侧写入；此处仅元数据。"""

        return self.performance


class QueryEncoder(Protocol):
    """查询编码器协议；生产用 SentenceTransformer，测试注入确定性实现。"""

    def encode_queries(self, queries: list[str]) -> np.ndarray:
        """输入查询原文，输出归一化后的 (n, dim) float32 矩阵。"""


@dataclass(frozen=True, slots=True)
class CaseSearchHit:
    """一次检索命中：候选元数据 + 可审计的路由信息。"""

    candidate: CaseCandidate
    score: float
    lane_ranks: tuple[tuple[str, int], ...]
    pinned: bool = False


def load_case_index_rows(database: Path) -> list[CaseIndexRow]:
    """按 (document_id, row_index) 稳定顺序从案例库读取索引构建输入。"""

    uri = f"file:{Path(database).as_posix()}?mode=ro"
    connection = sqlite3.connect(uri, uri=True)
    connection.row_factory = sqlite3.Row
    try:
        rows = connection.execute(
            """
            SELECT r.document_id, r.row_index, r.company_code,
                   r.letter_year, r.letter_type, r.primary_type,
                   r.secondary_type, r.performance, d.title
            FROM results AS r
            JOIN documents AS d ON d.document_id = r.document_id
            ORDER BY r.document_id, r.row_index
            """,
        ).fetchall()
    finally:
        connection.close()

    def _sid(document_id: str, row_index: int) -> str:
        from xunjianagent.sources.cases import _make_source_id

        return _make_source_id(document_id, row_index)

    return [
        CaseIndexRow(
            ordinal=ordinal,
            source_id=_sid(row["document_id"], row["row_index"]),
            document_id=row["document_id"],
            row_index=row["row_index"],
            company_code=row["company_code"],
            letter_year=row["letter_year"],
            letter_type=_decode_legacy_text(row["letter_type"]),
            primary_type=_decode_legacy_text(row["primary_type"]),
            secondary_type=_decode_legacy_text(row["secondary_type"]),
            performance=_decode_legacy_text(row["performance"]),
            title=_decode_legacy_text(row["title"]),
        )
        for ordinal, row in enumerate(rows, start=1)
    ]


def build_case_search_index(
    index_dir: Path,
    rows: list[CaseIndexRow],
    embeddings: np.ndarray,
    *,
    model_name: str,
    index_texts: list[str] | None = None,
) -> None:
    """写入 sqlite-vec + bm25s 双路索引。

    ``embeddings`` 与 ``rows`` 一一对应（归一化 float32）；``index_texts``
    为 BM25 语料（默认取 rows 的 performance，全量构建时传
    performance + original_text）。语料顺序必须与 rowid 顺序一致，
    bm25s 返回的 0 基位置按 +1 对齐 rowid。
    """

    import jieba  # type: ignore[import-untyped]
    import sqlite_vec  # type: ignore[import-untyped]

    if len(rows) != len(embeddings):
        raise ValueError("向量数量与案例行数不一致")
    if index_texts is not None and len(index_texts) != len(rows):
        raise ValueError("BM25 语料数量与案例行数不一致")
    texts = index_texts if index_texts is not None else [r.performance for r in rows]
    dim = int(embeddings.shape[1])

    index_dir.mkdir(parents=True, exist_ok=True)
    db_path = index_dir / INDEX_DATABASE_NAME
    db_path.unlink(missing_ok=True)

    connection = sqlite3.connect(db_path)
    connection.enable_load_extension(True)
    sqlite_vec.load(connection)
    connection.enable_load_extension(False)
    connection.executescript(
        f"""
        CREATE TABLE cases(
            rowid INTEGER PRIMARY KEY,
            source_id TEXT UNIQUE,
            document_id TEXT,
            row_index INTEGER,
            company_code TEXT,
            letter_year INTEGER,
            letter_type TEXT,
            primary_type TEXT,
            secondary_type TEXT,
            performance TEXT,
            title TEXT
        );
        CREATE VIRTUAL TABLE case_vec USING vec0(
            vec_rowid INTEGER,
            embedding FLOAT[{dim}]
        );
        CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT);
        """,
    )
    connection.executemany(
        "INSERT INTO cases VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        [
            (
                row.ordinal,
                row.source_id,
                row.document_id,
                row.row_index,
                row.company_code,
                row.letter_year,
                row.letter_type,
                row.primary_type,
                row.secondary_type,
                row.performance,
                row.title,
            )
            for row in rows
        ],
    )
    connection.executemany(
        "INSERT INTO case_vec(rowid, vec_rowid, embedding) VALUES (?,?,?)",
        [
            (row.ordinal, row.ordinal, emb.astype("<f4").tobytes())
            for row, emb in zip(rows, embeddings, strict=True)
        ],
    )
    connection.executemany(
        "INSERT INTO meta VALUES (?,?)",
        [
            ("model", model_name),
            ("dim", str(dim)),
            ("rows", str(len(rows))),
            ("built_at", time.strftime("%Y-%m-%dT%H:%M:%S")),
        ],
    )
    connection.commit()
    connection.close()

    import bm25s  # type: ignore[import-untyped]

    retriever = bm25s.BM25()
    retriever.index([jieba.lcut(text) for text in texts])
    retriever.save(str(index_dir / INDEX_BM25_DIR_NAME), corpus=None)


class RagCaseLibraryTool:
    """加载只读混合检索索引；确定性检索，不修改任何案例数据。"""

    def __init__(
        self,
        index_dir: Path,
        *,
        model_path: str | None = None,
        encoder: QueryEncoder | None = None,
    ) -> None:
        self.index_dir = Path(index_dir)
        db_path = self.index_dir / INDEX_DATABASE_NAME
        if not db_path.is_file():
            raise FileNotFoundError(f"案例检索索引不存在：{db_path}")

        self.model_name = resolve_local_model(model_path)
        self._encoder = encoder

        connection = sqlite3.connect(
            f"file:{db_path.as_posix()}?mode=ro",
            uri=True,
        )
        import sqlite_vec  # type: ignore[import-untyped]

        connection.enable_load_extension(True)
        sqlite_vec.load(connection)
        connection.enable_load_extension(False)
        self._db = connection

        meta = dict(connection.execute("SELECT key, value FROM meta").fetchall())
        self._meta_model = meta.get("model", "")
        self._dim = int(meta.get("dim", "0"))
        if self.model_name is None:
            self.model_name = resolve_local_model(self._meta_model)

        # 元数据常驻内存（全量约 3 万行 <10MB）；过滤与行业加权在内存做，
        # KNN 在 sqlite-vec 做，自适应超采保证过滤后配额。
        self._rows: dict[int, CaseIndexRow] = {}
        for row in connection.execute(
            "SELECT rowid, source_id, document_id, row_index, company_code,"
            " letter_year, letter_type, primary_type, secondary_type,"
            " performance, title FROM cases",
        ):
            self._rows[row[0]] = CaseIndexRow(
                ordinal=row[0],
                source_id=row[1],
                document_id=row[2],
                row_index=row[3],
                company_code=row[4],
                letter_year=row[5],
                letter_type=row[6],
                primary_type=row[7],
                secondary_type=row[8],
                performance=row[9],
                title=row[10],
            )

        import bm25s  # type: ignore[import-untyped]

        self._bm25 = bm25s.BM25().load(
            str(self.index_dir / INDEX_BM25_DIR_NAME),
            load_corpus=False,
        )
        self._industry_cache: dict[str, IndustrySignal | None] = {}

    @property
    def primary_categories(self) -> frozenset[str]:
        """索引内出现过的案例一级分类集合。"""

        return frozenset(row.primary_type for row in self._rows.values())

    @property
    def row_count(self) -> int:
        return len(self._rows)

    def search_similar_cases(
        self,
        query: str,
        *,
        primary_category: str | None = None,
        letter_year_max: int | None = None,
        target_company_code: str | None = None,
        top_k: int = 10,
    ) -> tuple[CaseSearchHit, ...]:
        """混合检索：过滤 → dense/BM25 双路召回 → RRF → 行业加权 → 同公司置顶。

        确定性：无 LLM、无采样；平局按 (document_id, row_index) 排序。
        """

        if not query.strip():
            raise ValueError("检索查询不能为空")
        if not CASE_LIMIT_RANGE[0] <= top_k <= CASE_LIMIT_RANGE[1]:
            raise ValueError("候选案例数量必须在 1 到 100 之间")

        def passes(row: CaseIndexRow) -> bool:
            if primary_category is not None and row.primary_type != primary_category:
                return False
            if letter_year_max is not None and row.letter_year > letter_year_max:
                return False
            return True

        lanes: list[tuple[str, list[tuple[int, float]]]] = []
        # dense 路：单条查询一次编码，超采过滤不足则加倍。
        vector = self._encode_queries([query])[0]
        fetched = top_k * 6
        while True:
            raw = self._knn(vector, min(fetched, len(self._rows)))
            rank_list = [
                (rowid, dist) for rowid, dist in raw if passes(self._rows[rowid])
            ]
            if (
                len(rank_list) >= top_k
                or fetched >= len(self._rows)
                or len(raw) < fetched
            ):
                break
            fetched *= 2
        lanes.append(("dense", rank_list))

        # BM25 路：jieba 切词术语锚定，语料 0 基位置 +1 对齐 rowid。
        fetched = top_k * 6
        raw = self._bm25_search(query, fetched)
        rank_list = [
            (rowid, score) for rowid, score in raw if passes(self._rows[rowid])
        ]
        while len(rank_list) < top_k and fetched < len(self._rows):
            fetched *= 2
            raw = self._bm25_search(query, min(fetched, len(self._rows)))
            rank_list = [
                (rowid, score) for rowid, score in raw if passes(self._rows[rowid])
            ]
        lanes.append(("bm25", rank_list))

        fused: dict[int, dict] = {}
        for lane_name, rank_list in lanes:
            for rank, (rowid, _raw_score) in enumerate(rank_list, start=1):
                entry = fused.setdefault(rowid, {"rrf": 0.0, "lane_ranks": {}})
                entry["rrf"] += 1.0 / (RRF_K + rank)
                entry["lane_ranks"][lane_name] = rank

        target_signal = (
            self._industry_of(target_company_code)
            if target_company_code
            else None
        )
        hits: list[CaseSearchHit] = []
        for rowid, entry in fused.items():
            row = self._rows[rowid]
            score = entry["rrf"]
            if target_signal is not None:
                case_signal = self._industry_of(row.company_code)
                if case_signal is not None:
                    if case_signal.industry_name == target_signal.industry_name:
                        score += INDUSTRY_BONUS[0]
                    elif case_signal.sw_l1_code == target_signal.sw_l1_code:
                        score += INDUSTRY_BONUS[1]
            hits.append(
                CaseSearchHit(
                    candidate=self._candidate(row),
                    score=score,
                    lane_ranks=tuple(sorted(entry["lane_ranks"].items())),
                ),
            )

        # 同公司路：年份窗内自身历史问询置顶，不参与融合，也不受一级
        # 分类过滤约束——自身历史是上下文信号（与一期演示口径一致）。
        pinned: list[CaseSearchHit] = []
        if target_company_code:
            prefix = target_company_code.strip()[:6]
            own = [
                row
                for row in self._rows.values()
                if row.company_code.strip()[:6] == prefix
                and (
                    letter_year_max is None or row.letter_year <= letter_year_max
                )
            ]
            own.sort(key=lambda r: (-r.letter_year, r.document_id, r.row_index))
            for row in own[:SELF_COMPANY_TOP]:
                pinned.append(
                    CaseSearchHit(
                        candidate=self._candidate(row),
                        score=float("inf"),
                        lane_ranks=(("self_company", 1),),
                        pinned=True,
                    ),
                )

        hits.sort(key=lambda h: (-h.score,) + _document_order(h.candidate))
        # 同公司置顶条目不再占用融合段配额（同一案例只出现一次），
        # 结果总数封顶 top_k（含置顶数超过 top_k 的情形）。
        pinned_ids = {hit.candidate.source_id for hit in pinned}
        ranked = [
            hit for hit in hits if hit.candidate.source_id not in pinned_ids
        ]
        return tuple((pinned + ranked)[:top_k])

    # ---------- 内部通道 ----------

    def _encode_queries(self, queries: list[str]) -> np.ndarray:
        if self._encoder is None:
            # XUNJIAN_EMBEDDING_* 配置了远程服务时优先远程（如 BGE-M3），
            # 否则按索引 meta/覆盖路径加载本地 bge。
            self._encoder = resolve_query_encoder(
                self.model_name or self._meta_model,
            )
        return self._encoder.encode_queries(queries)

    def _knn(self, vector: np.ndarray, k: int) -> list[tuple[int, float]]:
        blob = vector.astype("<f4").tobytes()
        rows = self._db.execute(
            "SELECT rowid, distance FROM case_vec "
            "WHERE embedding MATCH ? AND k = ?",
            (blob, min(k, SQLITE_VEC_KNN_LIMIT)),
        ).fetchall()
        return [(row[0], row[1]) for row in rows]

    def _bm25_search(self, query: str, n: int) -> list[tuple[int, float]]:
        import jieba  # type: ignore[import-untyped]

        results, scores = self._bm25.retrieve(
            [jieba.lcut(query)],
            k=min(n, len(self._rows)),
            show_progress=False,
        )
        hits: list[tuple[int, float]] = []
        for idx, score in zip(results[0], scores[0], strict=False):
            rowid = int(idx) + 1
            if rowid in self._rows:
                hits.append((rowid, float(score)))
        return hits

    def _candidate(self, row: CaseIndexRow) -> CaseCandidate:
        signal = self._industry_of(row.company_code)
        return CaseCandidate(
            source_id=row.source_id,
            company_code=row.company_code,
            year=row.letter_year,
            letter_type=row.letter_type,
            title=row.title,
            primary_category=row.primary_type,
            secondary_category=row.secondary_type,
            performance=row.performance,
            industry=None if signal is None else signal.industry_name,
        )

    def _industry_of(self, company_code: str) -> IndustrySignal | None:
        if company_code in self._industry_cache:
            return self._industry_cache[company_code]
        from xunjianagent.risk_hypothesis.industry import (
            IndustryMappingError,
            find_industry,
        )

        try:
            signal = find_industry(company_code)
        except IndustryMappingError:
            signal = None
        self._industry_cache[company_code] = signal
        return signal


def _document_order(candidate: CaseCandidate) -> tuple[str, int]:
    """从 source_id 还原 (document_id, row_index)，用于平局字典序。"""

    from xunjianagent.sources.cases import _parse_source_id

    try:
        return _parse_source_id(candidate.source_id)
    except ValueError:
        return ("", 0)


class _SentenceTransformerEncoder:
    """本地查询编码器：bge 查询侧加指令前缀并归一化；模型惰性加载。"""

    def __init__(self, model_name: str) -> None:
        self._model_name = model_name
        self._model: Any = None

    def encode_queries(self, queries: list[str]) -> np.ndarray:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self._model_name)
        texts = [QUERY_INSTRUCTION + q for q in queries]
        return (
            self._model.encode(
                texts,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
            .astype(np.float32)
        )


def resolve_query_encoder(model_name: str | None) -> QueryEncoder:
    """按环境选择查询编码器：远程 BGE-M3 优先，未配置回退本地 bge。

    远程与本地编码器的差异（指令前缀、归一化时机）各自封装；索引与
    查询必须使用同一编码来源，否则向量空间不匹配。
    """

    from xunjianagent.sources.remote_embedding import (
        RemoteEmbeddingEncoder,
        remote_embedding_config_from_env,
    )

    config = remote_embedding_config_from_env()
    if config is not None:
        return RemoteEmbeddingEncoder(config)
    return _SentenceTransformerEncoder(resolve_local_model(model_name) or "")
