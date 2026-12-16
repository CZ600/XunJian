"""MinerU 全文库后端（mineru_db 隔离层 + TocIndexTool.from_sqlite）的测试。

夹具用临时 SQLite 库按 ``mineru_batch_testset.py`` 的契约 schema 构建，
覆盖 schema 校验、文档选择语义、TOC/科目重建、块流回源与引用闭环；
末尾附带对仓库内真实库的冒烟测试（无库时跳过）。
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from xunjianagent.sources import mineru_db
from xunjianagent.sources.toc_index import FORBIDDEN_DOC_TYPES, TocIndexTool

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_REAL_DB = _PROJECT_ROOT / "var" / "mineru_testset" / "mineru_testset_content.sqlite3"

_SCHEMA = """
CREATE TABLE documents (
    id INTEGER PRIMARY KEY,
    relative_pdf TEXT NOT NULL UNIQUE,
    title TEXT,
    code TEXT NOT NULL,
    year INTEGER NOT NULL,
    page_count INTEGER NOT NULL,
    chunk_count INTEGER NOT NULL,
    item_count INTEGER NOT NULL
);
CREATE TABLE text_items (
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    item_index INTEGER NOT NULL,
    page_idx INTEGER,
    text TEXT,
    text_level INTEGER,
    heading_level INTEGER,
    PRIMARY KEY (document_id, item_index)
);
CREATE TABLE table_items (
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    item_index INTEGER NOT NULL,
    page_idx INTEGER,
    img_path TEXT,
    table_caption TEXT,
    table_footnote TEXT,
    table_body TEXT,
    PRIMARY KEY (document_id, item_index)
);
CREATE TABLE image_items (
    document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    item_index INTEGER NOT NULL,
    page_idx INTEGER,
    img_path TEXT NOT NULL,
    image_caption TEXT,
    image_footnote TEXT,
    content TEXT,
    PRIMARY KEY (document_id, item_index)
);
"""


def _fixture_db(tmp_path: Path) -> Path:
    """构建双公司夹具库：000001.SZ 两年年报+补充，000002.SZ 仅半年报。"""
    db_path = tmp_path / "fixture.sqlite3"
    connection = sqlite3.connect(db_path)
    connection.executescript(_SCHEMA)
    docs = [
        # (relative_pdf, title, code, year, page_count)
        ("000001.SZ/2023/annual_report/cn_a2023.pdf", "甲公司2022年年度报告", "000001.SZ", 2023, 20),
        ("000001.SZ/2024/annual_report/cn_a2024.pdf", "甲公司2023年年度报告", "000001.SZ", 2024, 20),
        ("000001.SZ/2024/semi_report/cn_s2024.pdf", "甲公司2024年半年度报告", "000001.SZ", 2024, 8),
        ("000001.SZ/2023/risk_warning/cn_r2023.pdf", "甲公司风险提示公告", "000001.SZ", 2023, 2),
        ("000001.SZ/2021/annual_report/cn_a2021.pdf", "甲公司2020年年度报告", "000001.SZ", 2021, 18),
        ("000002.SZ/2024/semi_report/cn_b2024.pdf", "乙公司2024年半年度报告", "000002.SZ", 2024, 6),
    ]
    for relative_pdf, title, code, year, pages in docs:
        connection.execute(
            "INSERT INTO documents (relative_pdf, title, code, year, page_count, chunk_count, item_count)"
            " VALUES (?, ?, ?, ?, ?, 1, 0)",
            (relative_pdf, title, code, year, pages),
        )
    doc_id = {
        relative_pdf: row[0]
        for relative_pdf, *_ in docs
        for row in connection.execute(
            "SELECT id FROM documents WHERE relative_pdf = ?", (relative_pdf,)
        )
    }

    # 2024 年报的块流：十节骨架 + MD&A 正文 + 附注 C 区 + B 区干扰行。
    blocks_2024 = [
        # (item_index, page_idx, text, heading_level)
        (0, 0, "甲公司2023年年度报告", 1),
        (1, 0, "第一节 重要提示、目录和释义", 1),
        (2, 0, "第一节 重要提示、目录和释义", None),  # 目录页重复，应被去重
        (3, 1, "释义内容正文。", None),
        (4, 2, "第三节 管理层讨论与分析", 1),
        (5, 2, "一、报告期内公司所处行业情况", 2),
        (6, 2, "报告期内营业收入1,234.56万元，同比增长12.3%。", None),
        (7, 3, "四、主营业务分析", 2),
        # item_index=8 留给下方插入的表格块（与文本块按 item_index 合并排序）。
        (9, 3, "一、流动资产：", None),  # B 区报表行，带编号但应被黑名单过滤
        (10, 3, "主营业务收入3.45亿元。", None),
        (11, 4, "七、合并财务报表项目注释", 2),
        (12, 4, "1、货币资金", 4),
        (13, 4, "货币资金期初余额100万元。", None),
        (14, 5, "2、商誉", 4),
        (15, 5, "商誉期末余额为0。", None),
        (16, 5, "八、母公司财务报表项目注释", 2),
        (17, 5, "1、货币资金", 4),  # C 区出口之后，不应再收
    ]
    for item_index, page_idx, text, heading in blocks_2024:
        connection.execute(
            "INSERT INTO text_items (document_id, item_index, page_idx, text, text_level, heading_level)"
            " VALUES (?, ?, ?, ?, NULL, ?)",
            (doc_id["000001.SZ/2024/annual_report/cn_a2024.pdf"], item_index, page_idx, text, heading),
        )
    # 表格块：item_index 与文本块交错（8 落在"四、主营业务分析"节内），
    # 验证合并排序与文本化。
    connection.execute(
        "INSERT INTO table_items (document_id, item_index, page_idx, table_body)"
        " VALUES (?, 8, 2, '<table><tr><td>项目</td><td>金额</td></tr><tr><td>收入</td><td>9,876.54万元</td></tr></table>')",
        (doc_id["000001.SZ/2024/annual_report/cn_a2024.pdf"],),
    )
    connection.execute(
        "UPDATE documents SET item_count = ? WHERE id = ?",
        (len(blocks_2024) + 1, doc_id["000001.SZ/2024/annual_report/cn_a2024.pdf"]),
    )

    # 其余文档只放骨架块，保证可装载即可。
    for relative_pdf, first_block in [
        ("000001.SZ/2023/annual_report/cn_a2023.pdf", "第一节 重要提示"),
        ("000001.SZ/2024/semi_report/cn_s2024.pdf", "一、重要提示"),
        ("000001.SZ/2023/risk_warning/cn_r2023.pdf", "风险提示正文"),
        ("000001.SZ/2021/annual_report/cn_a2021.pdf", "第一节 重要提示"),
        ("000002.SZ/2024/semi_report/cn_b2024.pdf", "一、重要提示"),
    ]:
        connection.execute(
            "INSERT INTO text_items (document_id, item_index, page_idx, text, text_level, heading_level)"
            " VALUES (?, 0, 0, ?, NULL, NULL)",
            (doc_id[relative_pdf], first_block),
        )
        connection.execute(
            "UPDATE documents SET item_count = 1 WHERE id = ?", (doc_id[relative_pdf],)
        )
    connection.commit()
    connection.close()
    return db_path


# ---------------------------------------------------------------------------
# mineru_db：路径解析 / schema 校验 / 文档选择 / 表格文本化
# ---------------------------------------------------------------------------


class TestParseRelativePdf:
    def test_parses_doc_type_and_doc_id(self):
        doc_type, doc_id = mineru_db.parse_relative_pdf(
            "000036.SZ/2023/q1_report/cn_1216683496.pdf"
        )
        assert doc_type == "q1_report"
        assert doc_id == "cn_1216683496"

    def test_rejects_malformed_path(self):
        with pytest.raises(ValueError):
            mineru_db.parse_relative_pdf("not-a-valid-path.txt")


class TestOpenInfoDb:
    def test_rejects_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            mineru_db.open_info_db(tmp_path / "absent.sqlite3")

    def test_rejects_missing_column(self, tmp_path):
        db_path = tmp_path / "bad.sqlite3"
        connection = sqlite3.connect(db_path)
        connection.execute("CREATE TABLE documents (id INTEGER PRIMARY KEY)")
        connection.commit()
        connection.close()
        with pytest.raises(mineru_db.MineruSchemaError, match="documents"):
            mineru_db.open_info_db(db_path)

    def test_opens_fixture(self, tmp_path):
        connection = mineru_db.open_info_db(_fixture_db(tmp_path))
        try:
            rows = connection.execute("SELECT COUNT(*) FROM documents").fetchone()
            assert rows[0] == 6
        finally:
            connection.close()


class TestSelectDocuments:
    def test_anchor_year_selects_main_and_supplements(self, tmp_path):
        connection = mineru_db.open_info_db(_fixture_db(tmp_path))
        try:
            selections = mineru_db.select_documents(
                connection, "000001.SZ", anchor_year=2024
            )
        finally:
            connection.close()
        relatives = [item.relative_pdf for item in selections]
        # 主年报在前（2024 年报），补充 = 2024/2023 的非年报，年降序。
        assert relatives == [
            "000001.SZ/2024/annual_report/cn_a2024.pdf",
            "000001.SZ/2024/semi_report/cn_s2024.pdf",
            "000001.SZ/2023/risk_warning/cn_r2023.pdf",
        ]
        first = selections[0]
        assert (first.company_code, first.fiscal_year, first.doc_type, first.doc_id) == (
            "000001.SZ",
            2024,
            "annual_report",
            "cn_a2024",
        )

    def test_anchor_without_annual_in_window_falls_back(self, tmp_path):
        """anchor 年及更早无年报（2021 早于全部）→ 空；有更早年报则回退最新。"""
        connection = mineru_db.open_info_db(_fixture_db(tmp_path))
        try:
            assert (
                mineru_db.select_documents(connection, "000001.SZ", anchor_year=2020)
                == []
            )
            fallback = mineru_db.select_documents(
                connection, "000001.SZ", anchor_year=2022
            )
        finally:
            connection.close()
        assert [item.relative_pdf for item in fallback] == [
            "000001.SZ/2021/annual_report/cn_a2021.pdf"
        ]

    def test_no_anchor_uses_latest_annual(self, tmp_path):
        connection = mineru_db.open_info_db(_fixture_db(tmp_path))
        try:
            selections = mineru_db.select_documents(connection, "000001.SZ")
        finally:
            connection.close()
        assert selections[0].relative_pdf.endswith("cn_a2024.pdf")

    def test_company_without_annual_returns_empty(self, tmp_path):
        connection = mineru_db.open_info_db(_fixture_db(tmp_path))
        try:
            assert mineru_db.select_documents(connection, "000002.SZ") == []
            assert mineru_db.select_documents(connection, "999999.SZ") == []
        finally:
            connection.close()


class TestHtmlTableToText:
    def test_preserves_cell_text(self):
        rendered = mineru_db.html_table_to_text(
            "<table><tr><td>项目</td><td>金额</td></tr>"
            "<tr><td>收入</td><td>1,234.56万元</td></tr></table>"
        )
        assert rendered == "项目 金额\n收入 1,234.56万元"

    def test_empty_body(self):
        assert mineru_db.html_table_to_text(None) == ""
        assert mineru_db.html_table_to_text("") == ""


# ---------------------------------------------------------------------------
# TocIndexTool.from_sqlite：重建 / 查询 / 回源 / 安全边界
# ---------------------------------------------------------------------------


@pytest.fixture()
def tool(tmp_path):
    return TocIndexTool.from_sqlite(
        _fixture_db(tmp_path), company_code="000001.SZ", anchor_year=2024
    )


class TestFromSqliteRebuild:
    def test_doc_types_and_latest_period(self, tool):
        assert tool.list_doc_types("000001.SZ") == (
            "annual_report",
            "semi_report",
            "risk_warning",
        )
        assert tool.latest_period("000001.SZ", "annual_report") == 2024

    def test_level1_dedup_and_b_zone_filter(self, tool):
        entries = tool.browse_toc("000001.SZ", doc_type="annual_report")
        titles = [e.title for e in entries if e.level == 1]
        # 目录页重复标题只保留一个。
        assert titles.count("第一节 重要提示、目录和释义") == 1
        # B 区报表行（"一、流动资产："）不得进树。
        assert all("流动资产" not in e.title for e in entries)

    def test_entry_id_format_and_page(self, tool):
        entries = tool.browse_toc("000001.SZ", doc_type="annual_report")
        mdna = next(e for e in entries if "管理层讨论与分析" in e.title)
        assert mdna.entry_id == (
            "toc:000001.SZ:2024:annual_report:cn_a2024:P4"
        )
        assert mdna.page_actual == 3  # page_idx 2 + 1

    def test_account_items_from_c_zone(self, tool):
        accounts = tool.list_accounts("000001.SZ", doc_type="annual_report")
        names = [a.account_name for a in accounts]
        # C 区内科目命中白名单；出口之后的科目不再收。
        assert names == ["货币资金", "商誉"]
        first = accounts[0]
        assert first.item_id == (
            "acc:000001.SZ:2024:annual_report:cn_a2024:货币资金:P12"
        )
        assert first.section_path == "1、货币资金"

    def test_forbidden_doc_type_rejected(self, tmp_path):
        db_path = _fixture_db(tmp_path)
        connection = sqlite3.connect(db_path)
        connection.execute(
            "INSERT INTO documents (relative_pdf, title, code, year, page_count, chunk_count, item_count)"
            " VALUES ('000001.SZ/2024/inquiry_letter/cn_q.pdf', '问询函', '000001.SZ', 2024, 1, 1, 0)"
        )
        connection.commit()
        connection.close()
        with pytest.raises(ValueError, match="禁止类型"):
            TocIndexTool.from_sqlite(db_path, company_code="000001.SZ", anchor_year=2024)

    def test_missing_company_yields_empty_tool(self, tmp_path):
        empty = TocIndexTool.from_sqlite(
            _fixture_db(tmp_path), company_code="999999.SZ"
        )
        assert empty.list_doc_types("999999.SZ") == ()
        assert empty.browse_toc("999999.SZ") == ()


class TestBlockReadAndQuote:
    def test_read_section_text_and_fingerprint(self, tool):
        entries = tool.browse_toc("000001.SZ", doc_type="annual_report")
        mdna = next(e for e in entries if "管理层讨论与分析" in e.title)
        excerpt = tool.read_section_text(mdna.entry_id)
        assert excerpt is not None
        assert excerpt.locator.document_reference == "cn_a2024.pdf"
        assert excerpt.locator.section == "第三节 管理层讨论与分析"
        assert excerpt.locator.page_numbers == (3,)
        # 标题块自身不计入正文，正文从子节标题开始。
        assert excerpt.quoted_text.startswith("一、报告期内公司所处行业情况")
        # 引用闭环：已读原文的连续子串可通过校验，杜撰子串被拒绝。
        selection = excerpt.select_quote(excerpt.quoted_text[10:30])
        assert selection.quoted_text == excerpt.quoted_text[10:30]
        with pytest.raises(ValueError):
            excerpt.select_quote("原文中不存在的句子XYZ")

    def test_read_section_includes_table_text(self, tool):
        entries = tool.browse_toc("000001.SZ", doc_type="annual_report")
        business = next(e for e in entries if e.title == "四、主营业务分析")
        excerpt = tool.read_section_text(business.entry_id)
        assert excerpt is not None
        assert "9,876.54万元" in excerpt.quoted_text  # 表格文本化纳入正文

    def test_get_entry_roundtrip(self, tool):
        entries = tool.browse_toc("000001.SZ", doc_type="annual_report")
        for entry in entries:
            fetched = tool.get_entry(entry.entry_id)
            assert fetched is not None and fetched.entry_id == entry.entry_id
        assert tool.get_entry("toc:000001.SZ:9999:annual_report:cn_x:P1") is None

    def test_browse_children(self, tool):
        entries = tool.browse_toc("000001.SZ", doc_type="annual_report")
        mdna = next(e for e in entries if "管理层讨论与分析" in e.title)
        children = tool.browse_toc_children(
            "000001.SZ", parent_entry_id=mdna.entry_id, doc_type="annual_report"
        )
        child_titles = [e.title for e, _leaf, _count in children]
        assert "一、报告期内公司所处行业情况" in child_titles
        assert "四、主营业务分析" in child_titles

    def test_search_toc_matches_preview_and_hits(self, tool):
        hits = tool.search_toc(
            "000001.SZ", query="3.45亿元", doc_type="annual_report"
        )
        assert any(e.title == "四、主营业务分析" for e in hits)
        hits2 = tool.search_toc(
            "000001.SZ", query="营业收入", doc_type="annual_report"
        )
        assert any("所处行业情况" in e.title for e in hits2)

    def test_docx_path_absent_falls_back_to_blocks(self, tool):
        """块流路径不依赖 docx 文件：记录的 docx_path 为空仍可回源全文。"""
        entries = tool.browse_toc("000001.SZ", doc_type="annual_report")
        entry = next(e for e in entries if e.title == "四、主营业务分析")
        excerpt = tool.read_section_text(entry.entry_id)
        assert excerpt is not None and len(excerpt.quoted_text) > 0


# ---------------------------------------------------------------------------
# 真实库冒烟（无库时跳过）
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _REAL_DB.is_file(), reason="本机无真实 MinerU 库")
class TestRealDatabaseSmoke:
    def test_load_000036_and_read_mdna(self):
        tool = TocIndexTool.from_sqlite(
            _REAL_DB, company_code="000036.SZ", anchor_year=2024
        )
        assert tool.latest_period("000036.SZ", "annual_report") == 2024
        entries = tool.browse_toc("000036.SZ", doc_type="annual_report")
        level1 = [e.title for e in entries if e.level == 1]
        assert any("管理层讨论与分析" in t for t in level1)
        assert any("财务报告" in t for t in level1)
        mdna = next(e for e in entries if e.level == 1 and "管理层讨论与分析" in e.title)
        excerpt = tool.read_section_text(mdna.entry_id)
        assert excerpt is not None and len(excerpt.quoted_text) > 100
        accounts = tool.list_accounts("000036.SZ", doc_type="annual_report")
        assert len(accounts) >= 10
