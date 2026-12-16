from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.case_library_fixture import create_case_library_database
from xunjianagent.sources import CaseLibraryTool, SourceKind

CASE_DATABASE = Path(__file__).parents[1] / "results.sqlite3"


def test_case_library_tool_browses_filters_and_reads_fixture_case_text(
    tmp_path: Path,
) -> None:
    case_database = create_case_library_database(tmp_path / "cases.sqlite3")
    tool = CaseLibraryTool(case_database)

    primary_categories = tool.list_primary_categories()
    secondary_categories = tool.list_secondary_categories("财务舞弊风险")
    candidates = tool.find_cases(
        primary_category="财务舞弊风险",
        secondary_category="收入与现金流严重背离",
        company_code="000038.SZ",
        limit=5,
    )
    source = tool.read_case(candidates[0].source_id)

    assert "财务舞弊风险" in primary_categories
    assert "收入与现金流严重背离" in secondary_categories
    assert len(candidates) == 1
    assert candidates[0].performance == (
        "各季度经营活动现金流量净额持续为负且与营业收入变动方向严重背离"
    )
    assert source.identity.kind is SourceKind.HISTORICAL_CASE
    assert source.locator.page_numbers == (7,)
    assert source.locator.document_reference == (
        "000038.SZ_2021_szse_0d10054dfd60442e"
    )
    assert source.locator.passage_reference == "7"
    assert source.title == "关于对深圳大通实业股份有限公司 2020 年年报的问询函"
    assert "经营活动现金" in source.quoted_text
    assert not hasattr(tool, "execute_sql")
    with pytest.raises(ValueError, match="无效的历史案例来源身份"):
        tool.read_case("SELECT * FROM results")


@pytest.mark.skipif(not CASE_DATABASE.is_file(), reason="初版案例库不存在")
def test_bundled_case_library_can_browse_and_read_a_case() -> None:
    tool = CaseLibraryTool(CASE_DATABASE)

    primary_categories = tool.list_primary_categories()
    assert primary_categories

    candidates = tool.find_cases(
        primary_category=primary_categories[0],
        limit=1,
    )
    assert candidates

    source = tool.read_case(candidates[0].source_id)
    assert source.quoted_text
    assert source.locator.document_reference


# ---- select_company_quote 双源查找 ----


def test_empty_toc_section_does_not_fabricate_preview_source() -> None:
    """没有内容块的章节返回空数组，不把 preview 伪装成公告原文。"""
    from types import SimpleNamespace

    from xunjianagent.sources.toc_index import (
        TocEntry,
        TocIndexTool,
        _IndexRecord,
    )
    from xunjianagent.tools.context import RiskSourceAccess, tool_context
    from xunjianagent.tools.toc_sources import read_section_text

    # toc_index：无内容块流的记录，正文内容项应为空。
    entry_id = "toc:000726.SZ:2024:annual_report:cn_absent:P1"
    entry = TocEntry(
        entry_id=entry_id,
        level=1,
        title="测试章节",
        page_actual=1,
        page_nominal=1,
        preview="预览",
    )
    toc = TocIndexTool([
        _IndexRecord(
            company_code="000726.SZ",
            fiscal_year=2024,
            document_ref="cn_absent.pdf",
            toc_entries=(entry,),
            account_items=(),
            doc_type="annual_report",
            doc_id="cn_absent",
        ),
    ])

    task = SimpleNamespace(company_code="000726.SZ")
    access = RiskSourceAccess(risk_scoped=False)

    with tool_context(
        task=task,
        risk_hypotheses=(),
        toc_index=toc,
        risk_source_access=access,
    ):
        result = read_section_text([entry_id])

    payload = json.loads(result.content[0].text)
    assert result.state.value == "success"
    assert payload["results"][0]["items"] == []
    assert payload["results"][0]["truncated"] is False


# ---- read_section_text 表格与节边界（块流回源语义） ----


def _blocks_tool():
    """构造含表格 + 父子标题层级的块流工具（MinerU 内容块的内存形态）。

    结构（按 item_index 顺序）：
      0: "一、财务概况"           （父节标题，heading_level 2）
      1: "父节正文概述"           （父节正文）
      2: 表格（已文本化，含全角逗号金额） （父节正文中的财务表格）
      3: "1、收入明细"           （子节标题，heading_level 4，不截断父节）
      4: "子节正文内容"           （子节正文）
      5: "二、下一节"            （下一同级标题，父节边界）
    """
    from xunjianagent.sources.mineru_db import ContentBlock
    from xunjianagent.sources.toc_index import (
        TocEntry,
        TocIndexTool,
        _IndexRecord,
    )

    blocks = (
        ContentBlock(0, 0, "text", "一、财务概况", 2),
        ContentBlock(1, 0, "text", "父节正文概述", None),
        ContentBlock(
            2, 0, "table",
            "项目 本期 上期\n营业收入 5,961,477,252.98 6,938,342,135.90",
            None,
        ),
        ContentBlock(3, 1, "text", "1、收入明细", 4),
        ContentBlock(4, 1, "text", "子节正文内容", None),
        ContentBlock(5, 1, "text", "二、下一节", 2),
    )
    parent_id = "toc:000726.SZ:2024:annual_report:cn_t:P0"
    child_id = "toc:000726.SZ:2024:annual_report:cn_t:P3"
    parent = TocEntry(
        entry_id=parent_id, level=2, title="一、财务概况",
        page_actual=1, page_nominal=None, preview="父节预览",
        item_index_start=0, item_index_end=5,
    )
    child = TocEntry(
        entry_id=child_id, level=4, title="1、收入明细",
        page_actual=2, page_nominal=None, preview="子节预览",
        item_index_start=3, item_index_end=5,
    )
    record = _IndexRecord(
        company_code="000726.SZ", fiscal_year=2024,
        document_ref="cn_t.pdf",
        toc_entries=(parent, child), account_items=(),
        doc_type="annual_report", doc_id="cn_t",
        content_blocks=blocks,
    )
    tool = TocIndexTool([record])
    return tool, parent_id, child_id


def test_read_section_text_includes_table_content() -> None:
    """read_section_text 必须把表格块纳入回源文本（保留原字）。"""
    tool, parent_id, _ = _blocks_tool()
    excerpt = tool.read_section_text(parent_id)

    assert excerpt is not None
    # 表格表头与含全角逗号的金额都应出现在回源文本中（保留原字）。
    assert "营业收入" in excerpt.quoted_text
    assert "5,961,477,252.98" in excerpt.quoted_text
    assert "6,938,342,135.90" in excerpt.quoted_text


def test_read_section_text_table_quote_roundtrip() -> None:
    """表格文本化后，其子串能通过 select_quote 引用闭环校验。"""
    tool, parent_id, _ = _blocks_tool()
    excerpt = tool.read_section_text(parent_id)

    assert excerpt is not None
    # 取表格中真实金额子串，验证引用闭环（防编造校验）能通过。
    probe = "5,961,477,252.98"
    selection = excerpt.select_quote(probe)
    assert selection.quoted_text == probe


def test_read_section_text_parent_not_truncated_by_child() -> None:
    """父节正文不应被子节标题提前截断（节边界判定回归）。"""
    tool, parent_id, child_id = _blocks_tool()
    # 读取父节（level 2）：子节"1、收入明细"（level 4）不应截断它，
    # 故父节回源文本应同时包含父节正文与子节正文。
    excerpt = tool.read_section_text(parent_id)

    assert excerpt is not None
    assert "父节正文概述" in excerpt.quoted_text
    # 子节标题及其正文也属于父节，应一并收集（旧实现在此截断）。
    assert "1、收入明细" in excerpt.quoted_text
    assert "子节正文内容" in excerpt.quoted_text
    # 子节自身回源只含子节正文。
    child_excerpt = tool.read_section_text(child_id)
    assert child_excerpt is not None
    assert "子节正文内容" in child_excerpt.quoted_text
    assert "父节正文概述" not in child_excerpt.quoted_text
