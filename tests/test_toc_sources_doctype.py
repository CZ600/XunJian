"""P5 单测：toc_sources 工具层的 doc_type 过滤与 list_doc_types 新工具。

用真实的 TocIndexTool（内存构造记录）注入 tool_context，验证：
- 四个查询工具的 doc_type 可选参数正确透传到底层 TocIndexTool；
- 不传 doc_type 时跨类型返回（向后兼容）；
- 新增 list_doc_types 工具返回公司可用类型；
- read_section_text 的 observe 文案已泛化为"公告"。
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from agentscope.message import ToolResultState

from xunjianagent.sources.toc_index import (
    AccountItem,
    TocEntry,
    TocIndexTool,
    _IndexRecord,
)
from xunjianagent.tools.context import (
    CompanyEntryAccess,
    RiskSourceAccess,
    tool_context,
)
from xunjianagent.tools.toc_sources import (
    browse_toc,
    list_accounts,
    list_doc_types,
    read_section_text,
    search_accounts,
    search_toc,
)

# 工具返回的是 ToolChunk，内容是 JSON 文本，需解析后断言。


def _chunk_json(chunk) -> dict:
    """从 ToolChunk 提取并解析 JSON payload。"""
    text = chunk.content[0].text
    return json.loads(text)


def _entry(doc_type: str, doc_id: str, anchor: int, level: int, title: str, preview: str = "", hits: tuple[str, ...] = ()) -> TocEntry:
    return TocEntry(
        entry_id=f"toc:000038.SZ:2022:{doc_type}:{doc_id}:P{anchor}",
        level=level,
        title=title,
        page_actual=anchor,
        page_nominal=None,
        preview=preview,
        number_hits=hits,
    )


def _mixed_records() -> list[_IndexRecord]:
    """构造含年报 + 半年报的混合索引记录（年报含多级目录）。"""
    return [
        _IndexRecord(
            company_code="000038.SZ",
            fiscal_year=2022,
            document_ref="ann1.pdf",
            toc_entries=(
                _entry("annual_report", "ann1", 13, 1, "第一节 重要提示", "营业收入5.6亿元", ("5.6亿元",)),
                _entry("annual_report", "ann1", 18, 1, "第三节 管理层讨论与分析", "第三节概览"),
                _entry("annual_report", "ann1", 19, 2, "一、经营情况", "经营情况概览"),
                _entry("annual_report", "ann1", 20, 3, "1、收入", "收入确认说明"),
                _entry("annual_report", "ann1", 21, 3, "2、成本", "成本构成说明"),
                # L2 下无 L3 → 自身是叶子（下钻时应带 preview）
                _entry("annual_report", "ann1", 22, 2, "二、其他事项", "其他事项概览"),
            ),
            account_items=(
                AccountItem(
                    item_id="acc:000038.SZ:2022:annual_report:ann1:商誉:P134",
                    account_name="商誉",
                    section_path="1. 商誉",
                    page_actual=134,
                    page_nominal=130,
                ),
            ),
            doc_type="annual_report",
            doc_id="ann1",
        ),
        _IndexRecord(
            company_code="000038.SZ",
            fiscal_year=2022,
            document_ref="semi1.pdf",
            toc_entries=(
                _entry("semi_report", "semi1", 3, 1, "一、重要提示"),
            ),
            account_items=(),
            doc_type="semi_report",
            doc_id="semi1",
        ),
    ]


@pytest.fixture()
def toc_tool() -> TocIndexTool:
    """构造一个含混合类型的 TocIndexTool。"""
    return TocIndexTool(_mixed_records())


@pytest.fixture()
def ctx(toc_tool: TocIndexTool):
    """注入工具上下文（含 observe 记录器）。"""
    observed: list[tuple] = []
    with tool_context(
        toc_index=toc_tool,
        observe=lambda *a: observed.append(a),
        risk_source_access=SimpleNamespace(record_read=lambda *a, **k: None),
    ) as context:
        yield context, observed


# ---------------------------------------------------------------------------
# 1. list_doc_types 新工具
# ---------------------------------------------------------------------------

class TestListDocTypes:
    def test_returns_all_available_types(self, ctx):
        _, _ = ctx
        chunk = list_doc_types("000038.SZ")
        payload = _chunk_json(chunk)
        assert payload["ok"] is True
        assert set(payload["doc_types"]) == {"annual_report", "semi_report"}
        assert payload["count"] == 2


# ---------------------------------------------------------------------------
# 2. browse_toc 的 doc_type 过滤
# ---------------------------------------------------------------------------

class TestBrowseTocDoctype:
    def test_without_doctype_returns_all_skeleton(self, ctx):
        chunk = browse_toc("000038.SZ")
        payload = _chunk_json(chunk)
        # 平铺模式：年报 6 条 + 半年报 1 条 → 7 条，纯骨架（无 preview）
        assert payload["count"] == 7
        assert payload["mode"] == "flat"
        for entry in payload["entries"]:
            assert set(entry) == {"entry_id", "level", "title", "page_actual"}

    def test_filter_by_annual_report(self, ctx):
        chunk = browse_toc("000038.SZ", doc_type="annual_report")
        payload = _chunk_json(chunk)
        assert payload["count"] == 6
        assert payload["entries"][0]["entry_id"].endswith(":annual_report:ann1:P13")

    def test_filter_by_semi_report(self, ctx):
        chunk = browse_toc("000038.SZ", doc_type="semi_report")
        payload = _chunk_json(chunk)
        assert payload["count"] == 1
        assert payload["entries"][0]["entry_id"].endswith(":semi_report:semi1:P3")

    def test_filter_nonexistent_type_returns_empty(self, ctx):
        chunk = browse_toc("000038.SZ", doc_type="q1_report")
        payload = _chunk_json(chunk)
        assert payload["count"] == 0


# ---------------------------------------------------------------------------
# 2b. browse_toc 逐级下钻模式
# ---------------------------------------------------------------------------

class TestBrowseTocDrill:
    def test_drill_l1_returns_direct_children(self, ctx):
        chunk = browse_toc(
            "000038.SZ", parent_entry_id="toc:000038.SZ:2022:annual_report:ann1:P18"
        )
        payload = _chunk_json(chunk)
        assert payload["ok"] is True
        assert payload["mode"] == "drill"
        assert payload["count"] == 2
        by_title = {e["title"]: e for e in payload["entries"]}
        # 非叶子：骨架字段 + children_count，无 preview
        op = by_title["一、经营情况"]
        assert op["children_count"] == 2
        assert "preview" not in op
        assert "number_hits" not in op
        # L2 自身是叶子（下无 L3）：带 preview 概览，无 children_count
        other = by_title["二、其他事项"]
        assert other["preview"] == "其他事项概览"
        assert "children_count" not in other

    def test_drill_l2_returns_leaf_children_with_preview(self, ctx):
        chunk = browse_toc(
            "000038.SZ", parent_entry_id="toc:000038.SZ:2022:annual_report:ann1:P19"
        )
        payload = _chunk_json(chunk)
        assert payload["count"] == 2
        titles = {e["title"] for e in payload["entries"]}
        assert titles == {"1、收入", "2、成本"}
        # L3 全部是叶子：都带 preview
        for entry in payload["entries"]:
            assert entry["preview"]
            assert "children_count" not in entry

    def test_drill_leaf_returns_empty_with_hint(self, ctx):
        chunk = browse_toc(
            "000038.SZ", parent_entry_id="toc:000038.SZ:2022:annual_report:ann1:P20"
        )
        payload = _chunk_json(chunk)
        assert payload["ok"] is True
        assert payload["count"] == 0
        assert payload["entries"] == []
        assert "叶子" in payload["hint"]

    def test_drill_nonexistent_parent_returns_error(self, ctx):
        chunk = browse_toc("000038.SZ", parent_entry_id="toc:000038.SZ:2022:annual_report:ann1:P99")
        assert chunk.state is ToolResultState.ERROR
        payload = _chunk_json(chunk)
        assert payload["ok"] is False
        assert "不存在" in payload["error"]


# ---------------------------------------------------------------------------
# 3. search_toc 的 doc_type 过滤
# ---------------------------------------------------------------------------

class TestSearchTocDoctype:
    def test_search_filters_by_doctype(self, ctx):
        # "重要提示" 在两类型都有
        chunk = search_toc("000038.SZ", query="重要提示", doc_type="semi_report")
        payload = _chunk_json(chunk)
        assert payload["count"] == 1
        assert payload["query"] == "重要提示"

    def test_search_hits_keep_preview(self, ctx):
        # search_toc 是关键词直达路径，命中条目保留 preview 概览
        chunk = search_toc("000038.SZ", query="收入", doc_type="annual_report")
        payload = _chunk_json(chunk)
        assert payload["count"] >= 1
        for entry in payload["entries"]:
            assert "preview" in entry


# ---------------------------------------------------------------------------
# 4. list_accounts / search_accounts 的 doc_type 过滤
# ---------------------------------------------------------------------------

class TestAccountsDoctype:
    def test_list_accounts_only_in_annual(self, ctx):
        # 仅年报有 account_items
        all_accounts = _chunk_json(list_accounts("000038.SZ"))
        assert all_accounts["count"] == 1

        semi_accounts = _chunk_json(
            list_accounts("000038.SZ", doc_type="semi_report")
        )
        assert semi_accounts["count"] == 0

    def test_search_accounts_filters_by_doctype(self, ctx):
        result = _chunk_json(
            search_accounts("000038.SZ", account_keyword="商誉", doc_type="annual_report")
        )
        assert result["count"] == 1

        result_none = _chunk_json(
            search_accounts("000038.SZ", account_keyword="商誉", doc_type="semi_report")
        )
        assert result_none["count"] == 0


# ---------------------------------------------------------------------------
# 5. read_section_text：observe 文案泛化 + 回源闭环
# ---------------------------------------------------------------------------

class TestReadSectionText:
    def test_observe_says_公告_not_年报(self, ctx):
        _, observed = ctx
        # 无内容块流的记录返回空内容项数组，但 observe 仍触发
        entry_id = "toc:000038.SZ:2022:annual_report:ann1:P13"
        chunk = read_section_text([entry_id])
        payload = _chunk_json(chunk)
        assert payload["ok"] is True
        payload = payload["results"][0]
        # observe 文案应为"已读取公告原文"而非"年报原文"
        assert len(observed) == 1
        msg = observed[0][2]
        assert "公告原文" in msg
        assert "年报原文" not in msg
        assert payload["items"] == []
        assert payload["truncated"] is False

    def test_batch_read_preserves_successful_item_when_another_fails(self, ctx):
        _, observed = ctx
        valid = "toc:000038.SZ:2022:annual_report:ann1:P13"
        chunk = read_section_text([valid, "toc:missing"])
        payload = _chunk_json(chunk)
        assert chunk.state.value == "error"
        assert payload["ok"] is False
        assert [item["ok"] for item in payload["results"]] == [True, False]
        assert payload["results"][0]["items"] == []
        assert "source_id" not in payload["results"][0]
        assert len(observed) == 1


def test_agent_contract_uses_e_handles_for_toc_accounts_and_reads(ctx):
    context, observed = ctx
    toc_tool = context.toc_index
    access = CompanyEntryAccess()
    access_ledger = RiskSourceAccess(risk_scoped=False)
    with tool_context(
        toc_index=toc_tool,
        observe=lambda *a: observed.append(a),
        risk_source_access=access_ledger,
        company_entry_access=access,
    ):
        toc_payload = _chunk_json(browse_toc("000038.SZ"))
        account_payload = _chunk_json(list_accounts("000038.SZ"))
        toc_ref = toc_payload["entries"][0]["entry_ref"]
        account_ref = account_payload["accounts"][0]["entry_ref"]
        read_payload = _chunk_json(read_section_text([account_ref]))

    assert toc_ref == "E1"
    assert account_ref == "E8"
    assert all("entry_id" not in item for item in toc_payload["entries"])
    assert "item_id" not in account_payload["accounts"][0]
    assert read_payload["results"][0]["entry_ref"] == account_ref
    assert read_payload["results"][0]["ok"] is True
