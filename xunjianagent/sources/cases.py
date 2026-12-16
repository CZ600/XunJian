"""现有初版案例库的受限浏览、筛选与原文读取工具。"""

from __future__ import annotations

import base64
import json
import sqlite3
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from xunjianagent.risk_hypothesis.types import IndustrySignal

from xunjianagent.sources.types import (
    SourceExcerpt,
    SourceIdentity,
    SourceKind,
    SourceLocator,
    fingerprint_text,
)


@dataclass(frozen=True, slots=True)
class CaseCandidate:
    source_id: str
    company_code: str
    year: int
    letter_type: str
    title: str
    primary_category: str
    secondary_category: str
    performance: str
    industry: str | None = None


class CaseLibraryTool:
    """封装初版 SQLite 案例库，不接受 SQL 或数据库结构参数。"""

    def __init__(self, database: Path) -> None:
        self._database = Path(database).resolve()
        if not self._database.is_file():
            raise FileNotFoundError(f"案例库不存在：{self._database}")

    def list_primary_categories(self) -> tuple[str, ...]:
        with self._connect() as connection:
            values = connection.execute(
                "SELECT DISTINCT primary_type FROM results",
            ).fetchall()
        return tuple(
            sorted({_decode_legacy_text(row["primary_type"]) for row in values}),
        )

    def list_secondary_categories(
        self,
        primary_category: str,
    ) -> tuple[str, ...]:
        with self._connect() as connection:
            values = connection.execute(
                "SELECT primary_type, secondary_type FROM results",
            ).fetchall()
        return tuple(
            sorted(
                {
                    _decode_legacy_text(row["secondary_type"])
                    for row in values
                    if _decode_legacy_text(row["primary_type"])
                    == primary_category
                },
            ),
        )

    def find_cases(
        self,
        *,
        primary_category: str,
        secondary_category: str | None = None,
        company_code: str | None = None,
        limit: int = 15,
        industry_signal: IndustrySignal | None = None,
    ) -> tuple[CaseCandidate, ...]:
        """按分类筛选案例，并可按目标公司行业对候选分层。"""

        if not 1 <= limit <= 100:
            raise ValueError("候选案例数量必须在 1 到 100 之间")
        parameters: tuple[object, ...] = ()
        company_filter = ""
        if company_code is not None:
            company_filter = "WHERE r.company_code = ?"
            parameters = (company_code,)
        with self._connect() as connection:
            rows = connection.execute(
                f"""
                SELECT r.document_id, r.row_index, r.company_code,
                       r.letter_year, r.letter_type, r.primary_type,
                       r.secondary_type, r.performance, d.title
                FROM results AS r
                JOIN documents AS d ON d.document_id = r.document_id
                {company_filter}
                ORDER BY r.letter_year DESC, r.document_id, r.row_index
                """,
                parameters,
            ).fetchall()

        candidates: list[CaseCandidate] = []
        for row in rows:
            primary = _decode_legacy_text(row["primary_type"])
            secondary = _decode_legacy_text(row["secondary_type"])
            if primary != primary_category:
                continue
            if (
                secondary_category is not None
                and secondary != secondary_category
            ):
                continue
            candidates.append(
                CaseCandidate(
                    source_id=_make_source_id(
                        row["document_id"],
                        row["row_index"],
                    ),
                    company_code=row["company_code"],
                    year=row["letter_year"],
                    letter_type=_decode_legacy_text(row["letter_type"]),
                    title=_decode_legacy_text(row["title"]),
                    primary_category=primary,
                    secondary_category=secondary,
                    performance=_decode_legacy_text(row["performance"]),
                ),
            )
        return _prioritize_by_industry(
            tuple(candidates),
            industry_signal=industry_signal,
            limit=limit,
        )

    def read_case(self, source_id: str) -> SourceExcerpt:
        document_id, row_index = _parse_source_id(source_id)
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT r.document_id, r.row_index, r.original_text,
                       r.source_pages, d.title
                FROM results AS r
                JOIN documents AS d ON d.document_id = r.document_id
                WHERE r.document_id = ? AND r.row_index = ?
                """,
                (document_id, row_index),
            ).fetchone()
        if row is None:
            raise KeyError(f"未找到历史案例来源：{source_id}")
        quoted_text = _decode_legacy_text(row["original_text"])
        pages = _parse_pages(row["source_pages"])
        return SourceExcerpt(
            identity=SourceIdentity(
                kind=SourceKind.HISTORICAL_CASE,
                source_id=source_id,
            ),
            title=_decode_legacy_text(row["title"]),
            quoted_text=quoted_text,
            locator=SourceLocator(
                document_reference=row["document_id"],
                page_numbers=pages,
                passage_reference=str(row["row_index"]),
            ),
            content_fingerprint=fingerprint_text(quoted_text),
        )

    def _connect(self) -> sqlite3.Connection:
        uri = f"file:{self._database.as_posix()}?mode=ro"
        connection = sqlite3.connect(uri, uri=True)
        connection.row_factory = sqlite3.Row
        return connection


def _decode_legacy_text(value: str) -> str:
    try:
        return value.encode("latin1").decode("gbk")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return value


def _prioritize_by_industry(
    candidates: tuple[CaseCandidate, ...],
    *,
    industry_signal: IndustrySignal | None,
    limit: int,
) -> tuple[CaseCandidate, ...]:
    """补充行业展示信息，并按目标公司行业对候选分层排序。

    ``candidates`` 已按案例库的原有顺序排列；排序使用稳定排序，只改变
    不同优先级层之间的相对位置，不改变层内顺序。行业映射不可读时，
    返回原有顺序并隐藏不可用的行业信息。
    """

    if not candidates:
        return ()
    from xunjianagent.risk_hypothesis.industry import (
        IndustryMappingError,
        find_industry,
    )

    try:
        enriched: list[tuple[CaseCandidate, IndustrySignal | None]] = []
        for candidate in candidates:
            signal = find_industry(candidate.company_code)
            enriched.append(
                (
                    replace(
                        candidate,
                        industry=(
                            signal.industry_name
                            if signal is not None
                            else None
                        ),
                    ),
                    signal,
                ),
            )
    except IndustryMappingError:
        return tuple(
            replace(candidate, industry=None)
            for candidate in candidates[:limit]
        )

    if industry_signal is None:
        return tuple(candidate for candidate, _ in enriched[:limit])

    def priority(item: tuple[CaseCandidate, IndustrySignal | None]) -> int:
        candidate, signal = item
        if candidate.industry == industry_signal.industry_name:
            return 0
        if (
            signal is not None
            and signal.sw_l1_code == industry_signal.sw_l1_code
        ):
            return 1
        return 2

    ordered = sorted(enriched, key=priority)
    return tuple(candidate for candidate, _ in ordered[:limit])


def _make_source_id(document_id: str, row_index: int) -> str:
    encoded = base64.urlsafe_b64encode(document_id.encode("utf-8")).decode(
        "ascii",
    )
    return f"case:{encoded.rstrip('=')}:{row_index}"


def _parse_source_id(source_id: str) -> tuple[str, int]:
    try:
        prefix, encoded, row_index_text = source_id.split(":", 2)
        if prefix != "case":
            raise ValueError
        padding = "=" * (-len(encoded) % 4)
        document_id = base64.urlsafe_b64decode(encoded + padding).decode(
            "utf-8",
        )
        row_index = int(row_index_text)
    except (ValueError, UnicodeDecodeError) as error:
        raise ValueError(f"无效的历史案例来源身份：{source_id}") from error
    return document_id, row_index


def _parse_pages(raw_pages: str) -> tuple[int, ...]:
    try:
        pages = json.loads(raw_pages)
    except json.JSONDecodeError as error:
        raise ValueError("案例库中的来源页码无效") from error
    if not isinstance(pages, list) or any(
        not isinstance(page, int) for page in pages
    ):
        raise ValueError("案例库中的来源页码无效")
    return tuple(pages)
