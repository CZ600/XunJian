from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from xunjianagent.sources import CaseLibraryTool
from xunjianagent.tools.case_sources import find_case_candidates
from xunjianagent.tools.context import CaseSourceAccess, tool_context


PRIMARY = "财务舞弊风险"
SECONDARY = "收入与现金流严重背离"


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
            f"表现 {document_id}-{row_index}",
            f"原文 {document_id}-{row_index}",
            "[1]",
        ),
    )


def _create_industry_case_database(database: Path) -> Path:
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
            );
            """,
        )
        cases = (
            ("same-industry-new", "002027.SZ", 2023, PRIMARY, SECONDARY),
            ("same-industry-tie", "002712.SZ", 2023, PRIMARY, SECONDARY),
            ("same-industry-old", "002115.SZ", 2021, PRIMARY, SECONDARY),
            ("target-company", "000038.SZ", 2020, PRIMARY, SECONDARY),
            ("same-group-new", "000025.SZ", 2025, PRIMARY, SECONDARY),
            ("same-group-old", "000421.SZ", 2024, PRIMARY, SECONDARY),
            ("other-industry", "000005.SZ", 2026, PRIMARY, SECONDARY),
            ("unknown-industry", "999999.SZ", 2027, PRIMARY, SECONDARY),
            ("other-risk", "000004.SZ", 2099, PRIMARY, "其他二级分类"),
        )
        for document_id, company_code, year, primary, secondary in cases:
            _insert_document(connection, document_id, company_code, year)
            row_indices = (1, 2) if document_id == "same-industry-new" else (1,)
            for row_index in row_indices:
                _insert_result(
                    connection,
                    document_id,
                    row_index,
                    company_code,
                    year,
                    primary,
                    secondary,
                )
    return database


def _candidate_payload(result: object) -> list[dict[str, object]]:
    content = result.content  # type: ignore[attr-defined]
    return json.loads(content[0].text)


def test_candidate_tool_prioritizes_industry_within_risk_category(
    tmp_path: Path,
) -> None:
    case_library = CaseLibraryTool(
        _create_industry_case_database(tmp_path / "cases.sqlite3"),
    )
    observations: list[tuple[str, str, str]] = []
    with tool_context(
        task=SimpleNamespace(company_code="000038.SZ"),
        case_library=case_library,
        case_source_access=CaseSourceAccess(),
        browsed_case_primary_categories={PRIMARY},
        browsed_case_secondary_categories={(PRIMARY, SECONDARY)},
        observe=lambda category, name, summary, details=None: observations.append(
            (category, name, summary),
        ),
    ):
        result = find_case_candidates(
            primary_category=PRIMARY,
            secondary_category=SECONDARY,
            limit=15,
        )

    payload = _candidate_payload(result)

    assert [item["title"] for item in payload] == [
        "案例 same-industry-new",
        "案例 same-industry-new",
        "案例 same-industry-tie",
        "案例 same-industry-old",
        "案例 target-company",
        "案例 same-group-new",
        "案例 same-group-old",
        "案例 unknown-industry",
        "案例 other-industry",
    ]
    assert [item["industry"] for item in payload] == [
        "广告",
        "广告",
        "广告",
        "广告",
        "广告",
        "综合支持服务",
        "燃气",
        None,
        "环境与设施服务",
    ]
    assert [item["performance"] for item in payload[:4]] == [
        "表现 same-industry-new-1",
        "表现 same-industry-new-2",
        "表现 same-industry-tie-1",
        "表现 same-industry-old-1",
    ]
    assert all("sw_l1_full" not in item for item in payload)
    assert observations[-1][0:2] == ("tool", "find_case_candidates")


def test_candidate_tool_default_limit_is_fifteen_and_company_filter_is_exact(
    tmp_path: Path,
) -> None:
    database = _create_industry_case_database(tmp_path / "cases.sqlite3")
    with sqlite3.connect(database) as connection:
        for index in range(20):
            document_id = f"extra-{index:02d}"
            company_code = f"990{index:03d}.SZ"
            year = 1900 + index
            _insert_document(connection, document_id, company_code, year)
            _insert_result(
                connection,
                document_id,
                1,
                company_code,
                year,
                PRIMARY,
                SECONDARY,
            )

    case_library = CaseLibraryTool(database)
    direct_default = case_library.find_cases(
        primary_category=PRIMARY,
        secondary_category=SECONDARY,
    )
    with tool_context(
        task=SimpleNamespace(company_code="000038.SZ"),
        case_library=case_library,
        case_source_access=CaseSourceAccess(),
        browsed_case_primary_categories={PRIMARY},
        browsed_case_secondary_categories={(PRIMARY, SECONDARY)},
        observe=lambda *args, **kwargs: None,
    ):
        default_result = find_case_candidates(
            primary_category=PRIMARY,
            secondary_category=SECONDARY,
        )
        exact_result = find_case_candidates(
            primary_category=PRIMARY,
            secondary_category=SECONDARY,
            company_code="000025.SZ",
        )

    default_payload = _candidate_payload(default_result)
    exact_payload = _candidate_payload(exact_result)

    assert len(default_payload) == 15
    assert len(direct_default) == 15
    assert len(exact_payload) == 1
    assert exact_payload[0]["title"] == "案例 same-group-new"
    assert exact_payload[0]["industry"] == "综合支持服务"


def test_candidate_tool_keeps_legacy_order_when_target_industry_is_unknown(
    tmp_path: Path,
) -> None:
    case_library = CaseLibraryTool(
        _create_industry_case_database(tmp_path / "cases.sqlite3"),
    )
    observations: list[tuple[str, str, str]] = []
    with tool_context(
        task=SimpleNamespace(company_code="999999.SZ"),
        case_library=case_library,
        case_source_access=CaseSourceAccess(),
        browsed_case_primary_categories={PRIMARY},
        browsed_case_secondary_categories={(PRIMARY, SECONDARY)},
        observe=lambda category, name, summary, details=None: observations.append(
            (category, name, summary),
        ),
    ):
        result = find_case_candidates(
            primary_category=PRIMARY,
            secondary_category=SECONDARY,
            limit=3,
        )

    payload = _candidate_payload(result)
    assert [item["title"] for item in payload] == [
        "案例 unknown-industry",
        "案例 other-industry",
        "案例 same-group-new",
    ]
    assert any("目标公司行业未命中" in summary for _, _, summary in observations)


def test_candidate_tool_falls_back_when_industry_mapping_cannot_be_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from xunjianagent.risk_hypothesis import industry as industry_module

    error = industry_module.IndustryMappingError("测试映射表不可读")

    def raise_mapping_error(*args: object, **kwargs: object) -> object:
        del args, kwargs
        raise error

    monkeypatch.setattr(industry_module, "find_industry", raise_mapping_error)
    case_library = CaseLibraryTool(
        _create_industry_case_database(tmp_path / "cases.sqlite3"),
    )
    observations: list[tuple[str, str, str]] = []
    with tool_context(
        task=SimpleNamespace(company_code="000038.SZ"),
        case_library=case_library,
        case_source_access=CaseSourceAccess(),
        browsed_case_primary_categories={PRIMARY},
        browsed_case_secondary_categories={(PRIMARY, SECONDARY)},
        observe=lambda category, name, summary, details=None: observations.append(
            (category, name, summary),
        ),
    ):
        result = find_case_candidates(
            primary_category=PRIMARY,
            secondary_category=SECONDARY,
            limit=3,
        )

    payload = _candidate_payload(result)
    assert [item["title"] for item in payload] == [
        "案例 unknown-industry",
        "案例 other-industry",
        "案例 same-group-new",
    ]
    assert [item["industry"] for item in payload] == [None, None, None]
    assert any("降级为原有候选排序" in summary for _, _, summary in observations)
