"""数据库类来源（行业统计基准、量化预测快照）的行为契约。"""

from __future__ import annotations

import asyncio
import json

import pytest
from agentscope.message import ToolResultState

from xunjianagent.sources.database_sources import (
    build_industry_benchmark_source,
    build_quantitative_source,
    is_database_source_id,
    read_database_source,
)
from xunjianagent.sources.types import (
    SourceIdentity,
    SourceKind,
)
from xunjianagent.tools.context import RiskSourceAccess, tool_context
from xunjianagent.tools.industry_stats_tools import (
    get_industry_benchmark_tool,
)
from xunjianagent.workflow import WorkflowStateError
from xunjianagent.workflow.types import SourceCitationDraft


class _Task:
    task_id = "TASK-DB-001"
    company_code = "000004.SZ"
    benchmark_report_type = "年报"
    benchmark_year = 2024
    quantitative_assessments = ()


def _context():
    return tool_context(
        task=_Task(),
        risk_source_access=RiskSourceAccess(risk_scoped=False),
    )


def _call(tool, **kwargs) -> dict:
    chunk = asyncio.run(tool(**kwargs))
    return json.loads(chunk.content[0].text)


def test_industry_benchmark_snapshot_is_deterministic() -> None:
    first = build_industry_benchmark_source("000004.SZ", "年报")
    second = build_industry_benchmark_source("000004.SZ", "年报")
    assert first is not None and second is not None
    assert first.quoted_text == second.quoted_text
    assert first.content_fingerprint == second.content_fingerprint
    assert first.identity.kind is SourceKind.DATABASE
    assert first.identity.source_id.startswith("db:industry-benchmark:")
    assert "中位数" in first.quoted_text and "样本数" in first.quoted_text


def test_snapshot_supports_quote_selection() -> None:
    excerpt = build_industry_benchmark_source("000004.SZ", "年报")
    assert excerpt is not None
    line = excerpt.quoted_text.splitlines()[3]
    selection = excerpt.select_quote(line)
    assert selection.quoted_text == line
    with pytest.raises(ValueError):
        excerpt.select_quote("不存在的引用文本")


def test_read_database_source_rebuilds_identical_snapshot() -> None:
    original = build_industry_benchmark_source("000004.SZ", "年报")
    assert original is not None
    with _context():
        rebuilt = read_database_source(original.identity.source_id)
    assert rebuilt.quoted_text == original.quoted_text
    assert rebuilt.content_fingerprint == original.content_fingerprint


def test_read_database_source_rejection_uses_formal_error_state() -> None:
    from xunjianagent.tools.database_source_tools import read_database_source

    chunk = read_database_source("not-a-database-source")

    assert chunk.state is ToolResultState.ERROR
    payload = json.loads(chunk.content[0].text)
    assert payload["ok"] is False


def test_quantitative_snapshot_renders_and_rebuilds() -> None:
    class _Feature:
        rank = 1
        feature = "hist_inq_cnt"
        gain = 0.31
        split = 12.0
        cn_name = "历史年报问询次数"
        meaning = "近年被问询频度"

    class _View:
        report_type = "年报"
        probability = 0.1547
        threshold = 0.1858
        prediction = 0
        top_features = (_Feature(),)
        benchmark_date = "2024-03-29"

    class _TaskWithView(_Task):
        quantitative_assessments = (_View(),)

    with tool_context(
        task=_TaskWithView(),
        risk_source_access=RiskSourceAccess(risk_scoped=False),
    ):
        excerpt = build_quantitative_source(_View())
        assert excerpt.identity.source_id.startswith("db:quantitative:")
        assert "问询概率" in excerpt.quoted_text
        rebuilt = read_database_source(excerpt.identity.source_id)
        assert rebuilt.quoted_text == excerpt.quoted_text


def test_benchmark_tool_carries_source_and_records_read() -> None:
    with _context() as context:
        payload = _call(get_industry_benchmark_tool)
    assert payload["ok"] is True
    assert payload["source_id"].startswith("db:industry-benchmark:")
    assert payload["snapshot_text"] and payload["content_fingerprint"]
    assert context.risk_source_access.was_read(payload["source_id"])


def test_source_citation_draft_accepts_database_kind() -> None:
    excerpt = build_industry_benchmark_source("000004.SZ", "年报")
    assert excerpt is not None
    selection = excerpt.select_quote(excerpt.quoted_text.splitlines()[3])
    draft = SourceCitationDraft.from_selection(
        selection,
        claim_id="C1",
        purpose="support",
    )
    assert draft.source_id == selection.source_identity.source_id

    from xunjianagent.sources.types import SourceExcerpt, SourceLocator

    historical_excerpt = SourceExcerpt(
        identity=SourceIdentity(SourceKind.HISTORICAL_CASE, "case:x"),
        title="案例",
        quoted_text="案例原文",
        locator=SourceLocator(document_reference="d", page_numbers=()),
        content_fingerprint="f",
    )
    historical = historical_excerpt.select_quote("案例原文")
    with pytest.raises(WorkflowStateError):
        SourceCitationDraft.from_selection(
            historical,
            claim_id="C1",
            purpose="support",
        )


def test_select_company_quote_dispatches_database_source() -> None:
    from xunjianagent.tools.company_sources import select_company_quote

    excerpt = build_industry_benchmark_source("000004.SZ", "年报")
    assert excerpt is not None
    source_id = excerpt.identity.source_id
    quote = excerpt.quoted_text.splitlines()[3]
    with _context():
        # 数据库来源不依赖内存读取账本：回源是确定性查表，且跨轮恢复
        # 对话现场后账本清空，强制先读会结构性打回。
        selection = select_company_quote(source_id, quote)
    assert selection.quoted_text == quote
    assert selection.source_identity.kind is SourceKind.DATABASE


def test_is_database_source_id_prefix_rule() -> None:
    assert is_database_source_id("db:quantitative:000004.SZ:年报:2024-03-29")
    assert not is_database_source_id("toc:000004.SZ:2024:annual_report:P1")
