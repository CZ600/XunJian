"""RAG 案例检索：索引构建、确定性混合检索与工具层降级行为。

固定向量假编码器（关键词→基向量）替代 SentenceTransformer，
不加载任何模型；BM25 走真实 jieba + bm25s 小语料。
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from xunjianagent.sources import CaseLibraryTool, RagCaseLibraryTool
from xunjianagent.sources.rag_cases import (
    build_case_search_index,
    load_case_index_rows,
)
from xunjianagent.tools.case_sources import (
    read_historical_case,
    search_similar_cases,
)
from xunjianagent.tools.context import CaseSourceAccess, tool_context

DIM = 8
PRIMARY = "财务舞弊风险"
OTHER_PRIMARY = "合规风险"


class FakeEncoder:
    """确定性查询编码器：关键词命中主题轴，未命中给均匀向量。"""

    THEMES = {"商誉": 0, "现金": 1}

    def encode_queries(self, queries: list[str]) -> np.ndarray:
        vectors = []
        for query in queries:
            vector = np.zeros(DIM, dtype=np.float32)
            for keyword, axis in self.THEMES.items():
                if keyword in query:
                    vector[axis] = 1.0
            if not vector.any():
                vector[:] = 1.0
            vectors.append(vector / np.linalg.norm(vector))
        return np.stack(vectors)


def _text_vector(text: str) -> np.ndarray:
    encoder = FakeEncoder()
    return encoder.encode_queries([text])[0]


def _insert_document(
    connection: sqlite3.Connection,
    document_id: str,
    company_code: str,
    year: int,
) -> None:
    connection.execute(
        """
        INSERT INTO documents (
            document_id, company_code, letter_year, letter_type, title,
            status, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            document_id,
            company_code,
            year,
            "年报问询函",
            f"案例 {document_id}",
            "completed",
            "2026-01-01T00:00:00+00:00",
        ),
    )


def _insert_result(
    connection: sqlite3.Connection,
    document_id: str,
    row_index: int,
    company_code: str,
    year: int,
    primary: str,
    secondary: str,
    performance: str,
) -> None:
    connection.execute(
        """
        INSERT INTO results (
            document_id, row_index, company_code, letter_year,
            letter_type, primary_type, secondary_type, performance,
            original_text, source_pages
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            document_id,
            row_index,
            company_code,
            year,
            "年报问询函",
            primary,
            secondary,
            performance,
            f"原文 {document_id}-{row_index}",
            "[1]",
        ),
    )


def _create_rag_case_database(database: Path) -> Path:
    """两家公司五条案例：000038 三条（现金/商誉/商誉），600519 两条
    （商誉/现金），另加一条其他一级分类的商誉案例供过滤断言。"""

    with sqlite3.connect(database) as connection:
        connection.executescript(
            """
            CREATE TABLE documents (
                document_id TEXT PRIMARY KEY,
                company_code TEXT NOT NULL,
                letter_year INTEGER NOT NULL,
                letter_type TEXT NOT NULL,
                title TEXT NOT NULL,
                status TEXT NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0,
                last_error TEXT,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE results (
                document_id TEXT NOT NULL,
                row_index INTEGER NOT NULL,
                company_code TEXT NOT NULL,
                letter_year INTEGER NOT NULL,
                letter_type TEXT NOT NULL,
                primary_type TEXT NOT NULL,
                secondary_type TEXT NOT NULL,
                performance TEXT NOT NULL,
                original_text TEXT NOT NULL,
                source_pages TEXT NOT NULL,
                PRIMARY KEY (document_id, row_index),
                FOREIGN KEY (document_id) REFERENCES documents(document_id)
                    ON DELETE CASCADE
            );
            """,
        )
        _insert_document(connection, "000038.SZ_2021", "000038.SZ", 2021)
        _insert_document(connection, "600519.SH_2022", "600519.SH", 2022)
        rows = (
            (
                "000038.SZ_2021",
                7,
                "000038.SZ",
                2021,
                PRIMARY,
                "收入与现金流严重背离",
                "各季度经营活动现金流量净额持续为负且与营业收入变动方向严重背离",
            ),
            (
                "000038.SZ_2021",
                8,
                "000038.SZ",
                2021,
                PRIMARY,
                "商誉减值计提不充分",
                "商誉减值测试参数和依据披露不充分",
            ),
            (
                "000038.SZ_2021",
                9,
                "000038.SZ",
                2021,
                PRIMARY,
                "商誉减值计提不充分",
                "被收购主体亏损但未计提商誉减值",
            ),
            (
                "600519.SH_2022",
                1,
                "600519.SH",
                2022,
                PRIMARY,
                "商誉减值计提不充分",
                "商誉减值测试关键假设未充分披露",
            ),
            (
                "600519.SH_2022",
                2,
                "600519.SH",
                2022,
                PRIMARY,
                "收入与现金流严重背离",
                "营业收入与经营活动现金流量净额长期背离",
            ),
            (
                "600519.SH_2022",
                3,
                "600519.SH",
                2022,
                OTHER_PRIMARY,
                "信息披露违规",
                "商誉相关信息披露不符合规定",
            ),
        )
        for row in rows:
            _insert_result(connection, *row)
    return database


def _build_fixture(tmp_path: Path) -> tuple[Path, Path]:
    database = _create_rag_case_database(tmp_path / "cases.sqlite3")
    rows = load_case_index_rows(database)
    vectors = np.stack([_text_vector(row.performance) for row in rows])
    index_dir = tmp_path / "case-index"
    build_case_search_index(
        index_dir,
        rows,
        vectors,
        model_name="fake-encoder",
    )
    return database, index_dir


def _payload(result: object) -> list[dict[str, object]]:
    content = result.content  # type: ignore[attr-defined]
    return json.loads(content[0].text)


@pytest.fixture()
def rag_fixture(tmp_path: Path) -> tuple[CaseLibraryTool, RagCaseLibraryTool]:
    database, index_dir = _build_fixture(tmp_path)
    case_library = CaseLibraryTool(database)
    rag = RagCaseLibraryTool(index_dir, encoder=FakeEncoder())
    return case_library, rag


def test_index_roundtrip_and_categories(
    rag_fixture: tuple[CaseLibraryTool, RagCaseLibraryTool],
) -> None:
    _, rag = rag_fixture
    assert rag.row_count == 6
    assert rag.primary_categories == {PRIMARY, OTHER_PRIMARY}


def test_dense_lane_ranks_by_theme_without_company(
    rag_fixture: tuple[CaseLibraryTool, RagCaseLibraryTool],
) -> None:
    _, rag = rag_fixture
    hits = rag.search_similar_cases("商誉减值测试", top_k=4)
    assert 0 < len(hits) <= 4
    assert all(not hit.pinned for hit in hits)
    # 商誉主题的案例应整体排在现金主题之前。
    themes = ["商誉" if "商誉" in hit.candidate.performance else "现金"
              for hit in hits]
    assert themes == sorted(themes, key=lambda t: t != "商誉")


def test_search_is_deterministic(
    rag_fixture: tuple[CaseLibraryTool, RagCaseLibraryTool],
) -> None:
    _, rag = rag_fixture
    first = rag.search_similar_cases("商誉减值", top_k=6, primary_category=PRIMARY)
    second = rag.search_similar_cases("商誉减值", top_k=6, primary_category=PRIMARY)
    assert [hit.candidate.source_id for hit in first] == [
        hit.candidate.source_id for hit in second
    ]


def test_primary_category_hard_filter(
    rag_fixture: tuple[CaseLibraryTool, RagCaseLibraryTool],
) -> None:
    _, rag = rag_fixture
    hits = rag.search_similar_cases(
        "商誉减值",
        primary_category=PRIMARY,
        top_k=6,
    )
    assert hits
    assert all(
        hit.candidate.primary_category == PRIMARY for hit in hits
    )


def test_year_window_filters_later_letters(
    rag_fixture: tuple[CaseLibraryTool, RagCaseLibraryTool],
) -> None:
    _, rag = rag_fixture
    hits = rag.search_similar_cases(
        "商誉减值",
        letter_year_max=2021,
        top_k=6,
    )
    assert hits
    assert all(hit.candidate.year <= 2021 for hit in hits)


def test_self_company_pinned_once_and_deduped(
    rag_fixture: tuple[CaseLibraryTool, RagCaseLibraryTool],
) -> None:
    _, rag = rag_fixture
    hits = rag.search_similar_cases(
        "商誉减值",
        target_company_code="000038.SZ",
        top_k=6,
    )
    source_ids = [hit.candidate.source_id for hit in hits]
    assert len(source_ids) == len(set(source_ids)), "候选不得重复"
    own = [hit for hit in hits if hit.candidate.company_code == "000038.SZ"]
    assert len(own) == 3
    assert all(hit.pinned for hit in own)
    # 置顶段在前，融合段随其后。
    assert [hit.pinned for hit in hits] == [True] * 3 + [False] * 3
    assert hits[3].candidate.company_code == "600519.SH"


def test_empty_query_rejected(
    rag_fixture: tuple[CaseLibraryTool, RagCaseLibraryTool],
) -> None:
    _, rag = rag_fixture
    with pytest.raises(ValueError):
        rag.search_similar_cases("   ")


def _observations_sink(observations: list[tuple[str, str, str, object]]):
    def observe(category, name, summary, details=None):
        observations.append((category, name, summary, details))

    return observe


def test_tool_returns_refs_and_reads_original_text(
    rag_fixture: tuple[CaseLibraryTool, RagCaseLibraryTool],
) -> None:
    case_library, rag = rag_fixture
    observations: list[tuple[str, str, str, object]] = []
    with tool_context(
        task=SimpleNamespace(
            company_code="000038.SZ",
            benchmark_year=2023,
        ),
        case_library=case_library,
        rag_case_library=rag,
        case_source_access=CaseSourceAccess(),
        browsed_case_primary_categories=set(),
        browsed_case_secondary_categories=set(),
        observe=_observations_sink(observations),
    ):
        payload = _payload(
            search_similar_cases("商誉减值测试", primary_category=PRIMARY),
        )
        assert 0 < len(payload) <= 10
        # 目标公司上下文存在：自身历史问询置顶在前，其余来自他公司。
        assert [item["same_company"] for item in payload] == sorted(
            (item["same_company"] for item in payload),
            reverse=True,
        )
        assert all(item["year"] <= 2022 for item in payload)
        first_ref = payload[0]["case_ref"]
        read_back = _payload(read_historical_case(first_ref))
        assert read_back["case_ref"] == first_ref
        assert "原文" in read_back["quoted_text"]
    assert any(
        observation[0:2] == ("tool", "search_similar_cases")
        for observation in observations
    )


def test_tool_pins_self_company_with_benchmark_year(
    rag_fixture: tuple[CaseLibraryTool, RagCaseLibraryTool],
) -> None:
    case_library, rag = rag_fixture
    observations: list[tuple[str, str, str, object]] = []
    with tool_context(
        task=SimpleNamespace(
            company_code="000038.SZ",
            benchmark_year=2023,
        ),
        case_library=case_library,
        rag_case_library=rag,
        case_source_access=CaseSourceAccess(),
        browsed_case_primary_categories=set(),
        browsed_case_secondary_categories=set(),
        observe=_observations_sink(observations),
    ):
        payload = _payload(search_similar_cases("商誉减值测试"))
    pinned = [item for item in payload if item["same_company"]]
    assert len(pinned) == 3
    assert all(item["year"] == 2021 for item in pinned)


def test_tool_falls_back_to_browse_when_rag_missing(
    rag_fixture: tuple[CaseLibraryTool, RagCaseLibraryTool],
) -> None:
    case_library, _ = rag_fixture
    observations: list[tuple[str, str, str, object]] = []
    with tool_context(
        task=SimpleNamespace(company_code="000038.SZ"),
        case_library=case_library,
        rag_case_library=None,
        case_source_access=CaseSourceAccess(),
        browsed_case_primary_categories=set(),
        browsed_case_secondary_categories=set(),
        observe=_observations_sink(observations),
    ):
        result = search_similar_cases("商誉减值测试")
    notice = json.loads(result.content[0].text)  # type: ignore[attr-defined]
    assert "notice" in notice
    assert "分类浏览" in notice["notice"]
    assert observations[-1][0:2] == ("tool", "search_similar_cases")


def test_tool_unknown_category_falls_back_to_unfiltered(
    rag_fixture: tuple[CaseLibraryTool, RagCaseLibraryTool],
) -> None:
    case_library, rag = rag_fixture
    observations: list[tuple[str, str, str, object]] = []
    with tool_context(
        task=SimpleNamespace(company_code="000038.SZ"),
        case_library=case_library,
        rag_case_library=rag,
        case_source_access=CaseSourceAccess(),
        browsed_case_primary_categories=set(),
        browsed_case_secondary_categories=set(),
        observe=_observations_sink(observations),
    ):
        payload = _payload(
            search_similar_cases("商誉减值", primary_category="不存在的分类"),
        )
    assert payload, "未知分类应放弃过滤而不是清空候选"
    fallback_events = [
        item
        for item in observations
        if item[1] == "search_similar_cases" and item[2].startswith("一级分类")
    ]
    assert fallback_events


def test_missing_index_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        RagCaseLibraryTool(tmp_path / "no-such-index")


def test_query_model_prefers_local_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """索引元信息记录模型标识：本地默认目录存在则离线加载，否则保持标识。"""

    from xunjianagent.sources import rag_cases

    local = tmp_path / "BAAI--bge-base-zh-v1.5" / "snapshots" / "master"
    monkeypatch.setattr(rag_cases, "local_model_dir", lambda name: local)
    assert rag_cases.resolve_local_model("BAAI/bge-base-zh-v1.5") == (
        "BAAI/bge-base-zh-v1.5"
    )
    local.mkdir(parents=True)
    assert rag_cases.resolve_local_model("BAAI/bge-base-zh-v1.5") == str(local)
    assert rag_cases.resolve_local_model(str(local)) == str(local)
    assert rag_cases.resolve_local_model(None) is None
    assert rag_cases.resolve_local_model("") == ""

    database = _create_rag_case_database(tmp_path / "cases.sqlite3")
    rows = load_case_index_rows(database)
    index_dir = tmp_path / "case-index"
    build_case_search_index(
        index_dir,
        rows,
        np.stack([_text_vector(row.performance) for row in rows]),
        model_name="BAAI/bge-base-zh-v1.5",
    )
    # 与产品一致的构造方式：不传 model_path，按元信息解析到本地目录。
    rag = RagCaseLibraryTool(index_dir, encoder=FakeEncoder())
    assert rag.model_name == str(local)
