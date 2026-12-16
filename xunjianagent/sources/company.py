"""静态公司材料的候选浏览与按身份读取工具。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from xunjianagent.sources.types import (
    SourceExcerpt,
    SourceIdentity,
    SourceKind,
    SourceLocator,
    fingerprint_text,
)


@dataclass(frozen=True, slots=True)
class CompanySourceCandidate:
    source_id: str
    title: str
    material_type: str
    summary: str


@dataclass(frozen=True, slots=True)
class _StaticCompanyMaterial:
    identity: SourceIdentity
    company_code: str
    title: str
    material_type: str
    document_reference: str
    page_number: int
    printed_page: int | None
    section: str | None
    quoted_text: str
    summary: str


class CompanyInformationTool:
    """提供公司材料能力，不把静态夹具结构暴露给调用方。"""

    def __init__(self, materials: tuple[_StaticCompanyMaterial, ...]) -> None:
        self._materials = materials

    @classmethod
    def from_json(cls, path: Path) -> CompanyInformationTool:
        """从当前开发材料适配器创建工具。"""

        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        records = payload.get("sources")
        if not isinstance(records, list):
            raise ValueError("公司材料文件缺少 sources 列表")
        materials = tuple(cls._adapt_record(record) for record in records)
        return cls(materials)

    def browse_sources(
        self,
        company_code: str,
    ) -> tuple[CompanySourceCandidate, ...]:
        """返回候选摘要；候选结果本身不具有业务状态语义。"""

        return self._candidate_views(
            material
            for material in self._materials
            if material.company_code == company_code
        )

    def search_sources(
        self,
        company_code: str,
        *,
        query: str,
    ) -> tuple[CompanySourceCandidate, ...]:
        """按候选标题、材料类型和摘要筛选公司材料。"""

        normalized_query = query.strip().casefold()
        if not normalized_query:
            raise ValueError("公司材料查询词不能为空")
        return self._candidate_views(
            material
            for material in self._materials
            if material.company_code == company_code
            and normalized_query
            in " ".join(
                (
                    material.title,
                    material.material_type,
                    material.summary,
                ),
            ).casefold()
        )

    @staticmethod
    def _candidate_views(
        materials: Iterable[_StaticCompanyMaterial],
    ) -> tuple[CompanySourceCandidate, ...]:
        return tuple(
            CompanySourceCandidate(
                source_id=material.identity.source_id,
                title=material.title,
                material_type=material.material_type,
                summary=material.summary,
            )
            for material in materials
        )

    def read_source(
        self,
        source_id: str,
        *,
        company_code: str,
    ) -> SourceExcerpt:
        """按来源身份读取可引用原文与定位信息。"""

        material = next(
            (
                item
                for item in self._materials
                if item.identity.source_id == source_id
                and item.company_code == company_code
            ),
            None,
        )
        if material is None:
            raise KeyError(
                f"未找到公司资料：{company_code}/{source_id}",
            )
        return SourceExcerpt(
            identity=material.identity,
            title=material.title,
            quoted_text=material.quoted_text,
            locator=SourceLocator(
                document_reference=material.document_reference,
                page_numbers=(material.page_number,),
                printed_pages=(
                    (material.printed_page,)
                    if material.printed_page is not None
                    else ()
                ),
                section=material.section,
            ),
            content_fingerprint=fingerprint_text(material.quoted_text),
        )

    @staticmethod
    def _adapt_record(record: Any) -> _StaticCompanyMaterial:
        if not isinstance(record, dict):
            raise ValueError("公司材料记录必须是对象")
        locator = record.get("locator")
        if not isinstance(locator, dict):
            raise ValueError("公司材料记录缺少定位信息")
        return _StaticCompanyMaterial(
            identity=SourceIdentity(
                kind=SourceKind.COMPANY,
                source_id=str(record["source_id"]),
            ),
            company_code=str(record["company_code"]),
            title=str(record["document_title"]),
            material_type=str(record["document_type"]),
            document_reference=str(record["source_file"]),
            page_number=int(locator["pdf_page"]),
            printed_page=(
                int(locator["printed_page"])
                if locator.get("printed_page") is not None
                else None
            ),
            section=(
                str(locator["section"])
                if locator.get("section") is not None
                else None
            ),
            quoted_text=str(record["exact_quote"]),
            summary=str(record["short_summary"]),
        )
