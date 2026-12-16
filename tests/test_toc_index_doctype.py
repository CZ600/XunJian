"""TocIndexTool 查询 API 语义测试（doc_type 过滤、分级下钻）。

数据源为 MinerU 全文库（``from_sqlite`` 装载，见 test_mineru_info_db.py）；
本文件用直接构造的内存记录驱动纯查询逻辑，不依赖数据库。
"""

from __future__ import annotations

import pytest

from xunjianagent.sources.toc_index import (
    AccountItem,
    TocEntry,
    TocIndexTool,
    _IndexRecord,
)


def _entry(
    code: str,
    year: int,
    idx: int,
    level: int,
    title: str,
    doc_type: str = "annual_report",
    doc_id: str = "cn_doc",
    preview: str = "",
) -> TocEntry:
    return TocEntry(
        entry_id=f"toc:{code}:{year}:{doc_type}:{doc_id}:P{idx}",
        level=level,
        title=title,
        page_actual=idx,
        page_nominal=None,
        preview=preview or f"{title}概览",
        number_hits=(),
    )


def _record(
    code: str,
    year: int,
    doc_type: str,
    doc_id: str,
    entries: list[TocEntry],
    accounts: list[AccountItem] | None = None,
) -> _IndexRecord:
    return _IndexRecord(
        company_code=code,
        fiscal_year=year,
        document_ref=f"{doc_id}.pdf",
        toc_entries=tuple(entries),
        account_items=tuple(accounts or ()),
        doc_type=doc_type,
        doc_id=doc_id,
    )


# ---------------------------------------------------------------------------
# doc_type 过滤语义
# ---------------------------------------------------------------------------


class TestDoctypeFiltering:
    @pytest.fixture()
    def mixed_tool(self) -> TocIndexTool:
        """构造一个含年报 + 半年报 + 季报的混合工具。"""
        code = "000038.SZ"
        annual_entry = _entry(
            code, 2022, 13, 1, "第一节 重要提示", doc_id="cn_1213267792"
        )
        account = AccountItem(
            item_id=f"acc:{code}:2022:annual_report:cn_doc:商誉:P134",
            account_name="商誉",
            section_path="7、商誉",
            page_actual=134,
            page_nominal=None,
        )
        records = [
            _record(
                code, 2022, "annual_report", "cn_1213267792",
                [annual_entry], [account],
            ),
            _record(
                code, 2024, "semi_report", "semi1",
                [_entry(code, 2024, 5, 1, "第一节 重要提示", doc_type="semi_report")],
            ),
            _record(
                code, 2024, "q1_report", "q1a",
                [_entry(code, 2024, 6, 1, "第一节 重要提示", doc_type="q1_report")],
            ),
        ]
        return TocIndexTool(records)

    def test_list_doc_types_returns_all_types(self, mixed_tool: TocIndexTool):
        types = mixed_tool.list_doc_types("000038.SZ")
        assert set(types) == {"annual_report", "semi_report", "q1_report"}

    def test_latest_period_returns_max_disclosure_year(
        self, mixed_tool: TocIndexTool
    ):
        """latest_period 返回该公司该文档类型的最新披露年（索引年份）。"""
        # 年报仅 2022 一份；半年报 2024
        assert mixed_tool.latest_period("000038.SZ", "annual_report") == 2022
        assert mixed_tool.latest_period("000038.SZ", "semi_report") == 2024
        # 不存在的文档类型/公司返回 None
        assert (
            mixed_tool.latest_period("000038.SZ", "equity_distribution") is None
        )
        assert mixed_tool.latest_period("999999.SZ", "annual_report") is None

    def test_browse_without_doctype_returns_all(self, mixed_tool: TocIndexTool):
        # 不传 doc_type：跨类型返回（向后兼容）
        assert len(mixed_tool.browse_toc("000038.SZ")) == 3

    def test_browse_filter_by_doctype(self, mixed_tool: TocIndexTool):
        assert len(mixed_tool.browse_toc("000038.SZ", doc_type="annual_report")) == 1
        assert len(mixed_tool.browse_toc("000038.SZ", doc_type="semi_report")) == 1

    def test_search_toc_filter_by_doctype(self, mixed_tool: TocIndexTool):
        # 关键词"重要提示"在三种类型里都有
        annual_hits = mixed_tool.search_toc(
            "000038.SZ", query="重要提示", doc_type="annual_report"
        )
        assert len(annual_hits) == 1
        assert annual_hits[0].entry_id.endswith(
            ":2022:annual_report:cn_1213267792:P13"
        )

    def test_list_accounts_only_in_annual(self, mixed_tool: TocIndexTool):
        # 仅年报记录有 account_items
        assert len(mixed_tool.list_accounts("000038.SZ")) == 1
        assert len(mixed_tool.list_accounts("000038.SZ", doc_type="semi_report")) == 0


# ---------------------------------------------------------------------------
# browse_toc_children：分级下钻的直属子级切分与叶子判定
# ---------------------------------------------------------------------------


class TestBrowseTocChildren:
    """源层分级下钻：直属子级切分、孙级不混入、叶子判定、跨记录隔离。"""

    def _build_tool(self) -> TocIndexTool:
        code = "000726.SZ"
        entries = [
            _entry(code, 2024, 10, 1, "第一节 重要提示"),
            _entry(code, 2024, 20, 1, "第三节 管理层讨论与分析"),
            _entry(code, 2024, 21, 2, "一、经营情况"),
            _entry(code, 2024, 22, 3, "1、收入"),
            _entry(code, 2024, 23, 3, "2、成本"),
            # L2 下无 L3 → 自身是叶子
            _entry(code, 2024, 30, 2, "二、其他事项"),
            _entry(code, 2024, 40, 1, "第四节 公司治理"),
        ]
        return TocIndexTool(
            [_record(code, 2024, "annual_report", "cn_a", entries)]
        )

    def test_children_of_l1_are_direct_l2_only(self):
        tool = self._build_tool()
        code = "000726.SZ"
        result = tool.browse_toc_children(
            code, parent_entry_id=f"toc:{code}:2024:annual_report:cn_doc:P20"
        )
        # 只返回直属 L2（孙级 L3 不单独返回），且不含兄弟 L1"第四节"
        titles = [e.title for e, _, _ in result]
        assert titles == ["一、经营情况", "二、其他事项"]

    def test_leaf_flags_and_children_counts(self):
        tool = self._build_tool()
        code = "000726.SZ"
        result = dict(
            (e.title, (is_leaf, count))
            for e, is_leaf, count in tool.browse_toc_children(
                code, parent_entry_id=f"toc:{code}:2024:annual_report:cn_doc:P20"
            )
        )
        # 有 L3 子级的 L2 非叶子、children_count=2；无 L3 的 L2 自身是叶子
        assert result["一、经营情况"] == (False, 2)
        assert result["二、其他事项"] == (True, 0)

    def test_children_of_l2_are_leaves(self):
        tool = self._build_tool()
        code = "000726.SZ"
        result = tool.browse_toc_children(
            code, parent_entry_id=f"toc:{code}:2024:annual_report:cn_doc:P21"
        )
        assert [e.title for e, _, _ in result] == ["1、收入", "2、成本"]
        assert all(is_leaf for _, is_leaf, _ in result)

    def test_children_of_leaf_returns_empty(self):
        tool = self._build_tool()
        code = "000726.SZ"
        result = tool.browse_toc_children(
            code, parent_entry_id=f"toc:{code}:2024:annual_report:cn_doc:P22"
        )
        assert result == ()

    def test_nonexistent_parent_raises(self):
        tool = self._build_tool()
        with pytest.raises(ValueError):
            tool.browse_toc_children(
                "000726.SZ",
                parent_entry_id="toc:000726.SZ:2024:annual_report:cn_doc:P99",
            )

    def test_cross_record_no_leak(self):
        """同名标题存在于两份记录时，parent 只在其所属记录内下钻。"""
        code = "000726.SZ"
        entries_a = [
            _entry(code, 2024, 10, 1, "第三节 管理层讨论与分析"),
            _entry(code, 2024, 11, 2, "一、年报侧子节"),
        ]
        entries_b = [
            _entry(code, 2024, 50, 1, "第三节 管理层讨论与分析", doc_type="semi_report"),
            _entry(code, 2024, 51, 2, "一、半年报侧子节", doc_type="semi_report"),
        ]
        tool = TocIndexTool([
            _record(code, 2024, "annual_report", "cn_a", entries_a),
            _record(code, 2024, "semi_report", "cn_b", entries_b),
        ])
        # 年报侧 L1 下钻只应看到年报侧子节；doc_type 过滤锁定记录
        result = tool.browse_toc_children(
            code,
            parent_entry_id=f"toc:{code}:2024:annual_report:cn_doc:P10",
            doc_type="annual_report",
        )
        assert [e.title for e, _, _ in result] == ["一、年报侧子节"]
