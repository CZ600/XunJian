"""公司公告内容项来源协议的行为测试。"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence
from types import SimpleNamespace

from agentscope.message import ToolResultState
import pytest
from pydantic import SecretStr

from xunjianagent.config import RuntimeConfig
from xunjianagent.sources.toc_index import TocIndexTool
from xunjianagent.tools.context import RiskSourceAccess, tool_context
from xunjianagent.tools.toc_sources import read_section_text


def _sqlite_toc(
    tmp_path,
    *,
    text_items: list[tuple[int, int, str, int | None]],
    table_items: Sequence[tuple[int, int, str | None, str | None, str]] = (),
) -> TocIndexTool:
    """通过真实 MinerU SQLite 装载器构造测试信息库。"""

    database = tmp_path / "mineru.sqlite3"
    connection = sqlite3.connect(database)
    connection.executescript(
        """
        CREATE TABLE documents (
            id INTEGER PRIMARY KEY,
            relative_pdf TEXT NOT NULL UNIQUE,
            title TEXT,
            code TEXT NOT NULL,
            year INTEGER NOT NULL,
            page_count INTEGER NOT NULL,
            chunk_count INTEGER,
            item_count INTEGER
        );
        CREATE TABLE text_items (
            document_id INTEGER NOT NULL,
            item_index INTEGER NOT NULL,
            page_idx INTEGER,
            text TEXT,
            text_level INTEGER,
            heading_level INTEGER
        );
        CREATE TABLE table_items (
            document_id INTEGER NOT NULL,
            item_index INTEGER NOT NULL,
            page_idx INTEGER,
            img_path TEXT,
            table_caption TEXT,
            table_footnote TEXT,
            table_body TEXT
        );
        """,
    )
    connection.execute(
        """
        INSERT INTO documents
            (id, relative_pdf, title, code, year, page_count, chunk_count, item_count)
        VALUES (1, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "000001.SZ/2024/annual_report/doc.pdf",
            "测试公告",
            "000001.SZ",
            2024,
            10,
            len(text_items) + len(table_items),
            len(text_items) + len(table_items),
        ),
    )
    connection.executemany(
        """
        INSERT INTO text_items
            (document_id, item_index, page_idx, text, text_level, heading_level)
        VALUES (1, ?, ?, ?, ?, ?)
        """,
        [
            (item_index, page_idx, text, None, heading_level)
            for item_index, page_idx, text, heading_level in text_items
        ],
    )
    connection.executemany(
        """
        INSERT INTO table_items
            (document_id, item_index, page_idx, img_path, table_caption,
             table_footnote, table_body)
        VALUES (1, ?, ?, NULL, ?, ?, ?)
        """,
        [
            (item_index, page_idx, caption, footnote, body)
            for item_index, page_idx, caption, footnote, body in table_items
        ],
    )
    connection.commit()
    connection.close()
    return TocIndexTool.from_sqlite(
        database,
        company_code="000001.SZ",
        anchor_year=2024,
    )


def _tool(tmp_path) -> tuple[TocIndexTool, str, str]:
    toc = _sqlite_toc(
        tmp_path,
        text_items=[
            (0, 0, "一、财务概况", 2),
            (1, 0, "父节正文", None),
            (3, 1, "（一）收入", 3),
            (4, 1, "子节正文", None),
            (5, 1, "下一项", None),
            (6, 2, "二、下一节", 2),
        ],
        table_items=[
            (2, 0, None, None, "<table><tr><td>项目</td><td>金额</td></tr>"
             "<tr><td>收入</td><td>100</td></tr></table>"),
        ],
    )
    entries = toc.browse_toc("000001.SZ", doc_type="annual_report")
    parent_id = next(
        entry.entry_id for entry in entries if entry.title == "一、财务概况"
    )
    child_id = next(
        entry.entry_id for entry in entries if entry.title == "（一）收入"
    )
    return toc, parent_id, child_id


def test_read_section_text_returns_ordered_content_items_without_internal_metadata(tmp_path) -> None:
    toc, parent_id, _ = _tool(tmp_path)
    access = RiskSourceAccess(risk_scoped=False)
    context = SimpleNamespace(toc_index=toc, risk_source_access=access)
    with tool_context(**vars(context)):
        result = read_section_text([parent_id])

    assert result.state is ToolResultState.SUCCESS
    payload = json.loads(result.content[0].text)
    section = payload["results"][0]
    assert section["title"] == "一、财务概况"
    assert section["items"] == [
        {"item_no": 1, "type": "text", "content": "父节正文"},
        {"item_no": 2, "type": "table", "content": "项目 金额\n收入 100"},
        {"item_no": 3, "type": "text", "content": "（一）收入"},
        {"item_no": 4, "type": "text", "content": "子节正文"},
        {"item_no": 5, "type": "text", "content": "下一项"},
    ]
    assert section["truncated"] is False
    assert "source_id" not in section
    assert "locator" not in section
    assert "content_fingerprint" not in section
    assert access.read_source_ids


def test_item_number_is_section_local_and_aliases_share_canonical_source(tmp_path) -> None:
    toc, parent_id, child_id = _tool(tmp_path)
    access = RiskSourceAccess(risk_scoped=False)
    with tool_context(toc_index=toc, risk_source_access=access):
        parent = json.loads(read_section_text([parent_id]).content[0].text)
        child = json.loads(read_section_text([child_id]).content[0].text)
        from xunjianagent.tools.company_sources import select_company_item

        selection = select_company_item(child_id, 1)
        parent_selection = select_company_item(parent_id, 4)

    assert [item["item_no"] for item in parent["results"][0]["items"]] == [
        1, 2, 3, 4, 5,
    ]
    assert [item["item_no"] for item in child["results"][0]["items"]] == [
        1, 2,
    ]
    assert selection.quoted_text == "子节正文"
    assert selection.title == "（一）收入"
    assert selection.source_identity.source_id == (
        parent_selection.source_identity.source_id
    )


def test_read_section_text_soft_limit_keeps_whole_item_and_marks_truncation(tmp_path) -> None:
    toc = _sqlite_toc(
        tmp_path,
        text_items=[
            (0, 0, "一、财务概况", 2),
            (1, 0, "a" * 2000, None),
            (2, 0, "尾项", None),
            (3, 0, "二、下一节", 2),
        ],
    )
    parent_id = next(
        entry.entry_id
        for entry in toc.browse_toc("000001.SZ", doc_type="annual_report")
        if entry.title == "一、财务概况"
    )
    access = RiskSourceAccess(risk_scoped=False)
    with tool_context(toc_index=toc, risk_source_access=access):
        result = read_section_text([parent_id])
    section = json.loads(result.content[0].text)["results"][0]
    assert section["items"][0]["content"] == "a" * 2000
    assert section["truncated"] is True
    assert len(section["items"]) == 1


def test_table_content_item_contains_caption_body_and_footnote_in_order() -> None:
    from xunjianagent.sources.mineru_db import table_to_text

    assert table_to_text(
        '["表一：收入"]',
        "<table><tr><td>项目</td><td>金额</td></tr></table>",
        '["单位：万元", "注：数据未经审计"]',
    ) == "表一：收入\n项目 金额\n单位：万元\n注：数据未经审计"


def test_submit_source_selector_generates_complete_item_quote_and_rejects_unread_item(
    tmp_path,
) -> None:
    from xunjianagent.tools.risk_submission import submit_risk_point
    from xunjianagent.workflow import (
        RiskHypothesisInput,
        RiskPointSubmission,
    )
    from xunjianagent.workflow.storage import SQLiteWorkflowStorage

    toc, parent_id, _ = _tool(tmp_path)
    storage = SQLiteWorkflowStorage(
        tmp_path / "workflow.sqlite3",
    )
    task = storage.create_task(
        company_code="000001.SZ",
        company_name="测试公司",
        risk_hypotheses=[RiskHypothesisInput("H-1", "需核查财务风险")],
    )

    def submit(command: object) -> object:
        assert isinstance(command, RiskPointSubmission)
        storage.commit_risk_point_submission(
            task=storage.get_task(task.task_id),
            submission=command,
        )
        return storage.get_task(task.task_id)

    access = RiskSourceAccess(risk_scoped=False)
    with tool_context(
        task=task,
        toc_index=toc,
        risk_source_access=access,
        actor="test",
        launch_had_required_work=True,
        submitted_risk_point_ids=[],
        completed_hypothesis_ids=[],
        observe=lambda *args: None,
        submit=submit,
    ):
        read_section_text([parent_id])
        result = submit_risk_point(
            overview="发现风险",
            conclusion="正文支持该风险。",
            claims=[{"claim_id": "C-1", "statement": "正文存在。"}],
            company_citations=[
                {
                    "claim_id": "C-1",
                    "entry_id": parent_id,
                    "item_no": 1,
                    "purpose": "support",
                },
            ],
            database_citations=[],
            hypothesis_id="H-1",
        )

    assert result.state is ToolResultState.SUCCESS
    saved = storage.get_task(task.task_id)
    command = saved.risk_points[0].conclusions[0]
    assert command.citations[0].quote == "父节正文"
    assert command.citations[0].source_id != parent_id


def test_submit_source_selector_accepts_entry_ref_and_persists_canonical_source(
    tmp_path,
) -> None:
    from xunjianagent.tools.company_sources import select_company_item
    from xunjianagent.tools.risk_submission import submit_risk_point
    from xunjianagent.tools.context import CompanyEntryAccess
    from xunjianagent.workflow import RiskHypothesisInput, RiskPointSubmission
    from xunjianagent.workflow.storage import SQLiteWorkflowStorage

    toc, parent_id, _ = _tool(tmp_path)
    storage = SQLiteWorkflowStorage(tmp_path / "workflow.sqlite3")
    task = storage.create_task(
        company_code="000001.SZ",
        company_name="测试公司",
        risk_hypotheses=[RiskHypothesisInput("H-1", "需核查财务风险")],
    )

    def submit(command: object) -> object:
        assert isinstance(command, RiskPointSubmission)
        storage.commit_risk_point_submission(
            task=storage.get_task(task.task_id),
            submission=command,
        )
        return storage.get_task(task.task_id)

    ledger = RiskSourceAccess(risk_scoped=False)
    entry_access = CompanyEntryAccess()
    with tool_context(
        task=task,
        toc_index=toc,
        risk_source_access=ledger,
        company_entry_access=entry_access,
        actor="test",
        launch_had_required_work=True,
        submitted_risk_point_ids=[],
        completed_hypothesis_ids=[],
        observe=lambda *args: None,
        submit=submit,
    ):
        entry_ref = entry_access.register(parent_id)
        from xunjianagent.tools.toc_sources import read_section_text

        read_section_text([entry_ref])
        result = submit_risk_point(
            overview="发现风险",
            conclusion="正文支持该风险。",
            claims=[{"claim_id": "C-1", "statement": "正文存在。"}],
            company_citations=[
                {
                    "claim_id": "C-1",
                    "entry_ref": entry_ref,
                    "item_no": 1,
                    "purpose": "support",
                },
            ],
            database_citations=[],
            hypothesis_id="H-1",
        )

    assert result.state is ToolResultState.SUCCESS
    saved = storage.get_task(task.task_id)
    citation = saved.risk_points[0].conclusions[0].citations[0]
    assert citation.source_id.startswith("company:000001.SZ:2024:annual_report:")
    assert citation.source_id != entry_ref
    assert select_company_item is not None


def test_parent_read_authorizes_child_selector_by_canonical_item_identity(tmp_path) -> None:
    from xunjianagent.tools.company_sources import select_company_item
    from xunjianagent.tools.toc_sources import read_section_text

    toc, parent_id, child_id = _tool(tmp_path)
    access = RiskSourceAccess(risk_scoped=False)
    with tool_context(
        toc_index=toc,
        risk_source_access=access,
    ):
        result = read_section_text([parent_id])
        assert result.state is ToolResultState.SUCCESS
        selection = select_company_item(child_id, 1)

    assert selection.quoted_text == "子节正文"
    assert selection.title == "（一）收入"


def test_account_index_entries_have_a_readable_c_zone_range(tmp_path) -> None:
    toc = _sqlite_toc(
        tmp_path,
        text_items=[
            (0, 0, "七、合并财务报表项目注释", 2),
            (1, 0, "1、应付账款", 2),
            (2, 0, "应付账款期末余额说明", None),
            (3, 0, "2、管理费用", 2),
            (4, 0, "管理费用本期发生额说明", None),
            (5, 0, "营业收入", None),
            (6, 0, "营业收入分解信息", None),
            (7, 0, "八、其他信息", 2),
            (8, 0, "不应读到这里", None),
        ],
    )

    accounts = {item.account_name: item for item in toc.list_accounts("000001.SZ")}
    assert set(accounts) >= {"应付账款", "管理费用", "营业收入"}

    access = RiskSourceAccess(risk_scoped=False)
    with tool_context(toc_index=toc, risk_source_access=access):
        section = toc.read_section_text(accounts["应付账款"].item_id)
        revenue = toc.read_section_text(accounts["营业收入"].item_id)

    assert section is not None
    assert [item.content for item in section.items] == ["应付账款期末余额说明"]
    assert revenue is not None
    assert [item.content for item in revenue.items] == ["营业收入分解信息"]


def test_search_accounts_returns_a_directly_readable_entry_ref(tmp_path) -> None:
    from xunjianagent.tools.context import CompanyEntryAccess
    from xunjianagent.tools.company_sources import select_company_item
    from xunjianagent.tools.toc_sources import search_accounts, read_section_text

    toc = _sqlite_toc(
        tmp_path,
        text_items=[
            (0, 0, "七、合并财务报表项目注释", 2),
            (1, 0, "1、管理费用", 2),
            (2, 0, "管理费用本期发生额说明", None),
            (3, 0, "八、其他信息", 2),
        ],
    )
    with tool_context(
        toc_index=toc,
        risk_source_access=RiskSourceAccess(risk_scoped=False),
        company_entry_access=CompanyEntryAccess(),
    ):
        accounts = json.loads(
            search_accounts("000001.SZ", "管理费用").content[0].text,
        )
        entry_ref = accounts["accounts"][0]["entry_ref"]
        section = json.loads(read_section_text([entry_ref]).content[0].text)
        selection = select_company_item(entry_ref, 1)

    assert entry_ref == "E1"
    assert section["ok"] is True
    assert [item["content"] for item in section["results"][0]["items"]] == [
        "管理费用本期发生额说明",
    ]
    assert selection.quoted_text == "管理费用本期发生额说明"


def test_old_company_source_id_and_quote_shape_is_rejected(tmp_path) -> None:
    from xunjianagent.tools.risk_submission import submit_risk_point

    toc, _, _ = _tool(tmp_path)
    task = SimpleNamespace(company_code="000001.SZ", risk_hypotheses=(), risk_points=())
    with tool_context(
        task=task,
        toc_index=toc,
        risk_source_access=RiskSourceAccess(risk_scoped=False),
        actor="test",
        launch_had_required_work=True,
        submitted_risk_point_ids=[],
        completed_hypothesis_ids=[],
        observe=lambda *args: None,
        submit=lambda command: task,
    ):
        result = submit_risk_point(
            overview="发现风险",
            conclusion="结论",
            claims=[{"claim_id": "C-1", "statement": "事实"}],
            company_citations=[
                {
                    "claim_id": "C-1",
                    "source_id": "old-source",
                    "quote": "旧原文",
                    "purpose": "support",
                },
            ],
            database_citations=[],
            risk_type="其他重大风险",
        )

    payload = json.loads(result.content[0].text)
    assert result.state is ToolResultState.ERROR
    assert {error["type"] for error in payload["errors"]} >= {
        "company_source_id_forbidden",
        "company_quote_forbidden",
    }


def test_content_item_read_ledger_roundtrip_rejects_legacy_state() -> None:
    from agentscope.state import AgentState
    from pydantic import ValidationError

    from xunjianagent.tools.context import (
        SourceLedgerAgentState,
        new_source_ledger_state,
        replay_read_ledger,
    )

    state = new_source_ledger_state()
    state.read_source_ids = {"test-content-item-source"}
    restored = SourceLedgerAgentState.model_validate_json(state.model_dump_json())
    assert replay_read_ledger(restored).was_read(next(iter(state.read_source_ids)))
    with pytest.raises(ValidationError):
        SourceLedgerAgentState.model_validate_json(AgentState().model_dump_json())


def test_interruption_after_read_persists_content_item_ledger(tmp_path) -> None:
    from xunjianagent.risk_verification.agent import LiveRiskVerificationAgent
    from xunjianagent.tools.company_sources import select_company_item
    from xunjianagent.tools.context import (
        SourceLedgerAgentState,
        replay_read_ledger,
    )
    from xunjianagent.workflow import (
        RiskHypothesisInput,
    )
    from xunjianagent.workflow.storage import SQLiteWorkflowStorage

    toc, entry_id, _ = _tool(tmp_path)

    storage = SQLiteWorkflowStorage(
        tmp_path / "workflow.sqlite3",
    )
    task = storage.create_task(
        company_code="000001.SZ",
        company_name="测试公司",
        risk_hypotheses=[RiskHypothesisInput("H-1", "需核查风险")],
    )

    class ReadThenInterruptAgent:
        def __init__(self, *, name, toolkit, state, **_kwargs):
            self.name = name
            self.toolkit = toolkit
            self.state = state

        async def reply(self, _message):
            reader = await self.toolkit.get_tool("read_section_text")
            assert reader is not None
            await reader.call(entry_ids=[entry_id])
            raise SystemExit("模拟读取后中断")

    agent = LiveRiskVerificationAgent(
        config=RuntimeConfig(
            base_url="https://model.example/v1",
            api_key=SecretStr("test-only-secret"),
            model_name="test-model",
        ),
        toc_index_tool=toc,
        prefetch_quantitative=False,
        agent_factory=ReadThenInterruptAgent,
        observe=lambda *_args, **_kwargs: None,
    )
    recovery = storage.prepare_agent_state_recovery(
        task_id=task.task_id,
        agent_state_key=agent.agent_state_key,
    )

    with pytest.raises(SystemExit, match="模拟读取后中断"):
        agent.run_with_recovery(
            task,
            lambda _command: storage.get_task(task.task_id),
            recovery,
        )

    restored_recovery = storage.prepare_agent_state_recovery(
        task_id=task.task_id,
        agent_state_key=agent.agent_state_key,
    )
    assert restored_recovery.state_json is not None
    restored = SourceLedgerAgentState.model_validate_json(
        restored_recovery.state_json,
    )
    assert len(restored.read_source_ids) == 5

    # 模拟进程重启：只恢复持久化账本，不再次调用 read_section_text，
    # 仍可使用原 entry_id+item_no 选择完整来源。
    with tool_context(
        toc_index=toc,
        risk_source_access=replay_read_ledger(restored),
    ):
        selection = select_company_item(entry_id, 1)
    assert selection.quoted_text == "父节正文"


def test_interruption_after_entry_ref_read_restores_handle_and_next_number(
    tmp_path,
) -> None:
    from xunjianagent.risk_verification.agent import LiveRiskVerificationAgent
    from xunjianagent.tools.context import (
        CompanyEntryAccess,
        SourceLedgerAgentState,
    )
    from xunjianagent.workflow import RiskHypothesisInput
    from xunjianagent.workflow.storage import SQLiteWorkflowStorage

    toc, parent_id, child_id = _tool(tmp_path)
    storage = SQLiteWorkflowStorage(tmp_path / "workflow.sqlite3")
    task = storage.create_task(
        company_code="000001.SZ",
        company_name="测试公司",
        risk_hypotheses=[RiskHypothesisInput("H-1", "需核查风险")],
    )

    class BrowseReadThenInterruptAgent:
        def __init__(self, *, toolkit, state, **_kwargs):
            self.toolkit = toolkit
            self.state = state

        async def reply(self, _message):
            search = await self.toolkit.get_tool("search_toc")
            reader = await self.toolkit.get_tool("read_section_text")
            assert search is not None and reader is not None
            search_result = await search.call(
                company_code="000001.SZ",
                query="财务概况",
            )
            import json

            payload = json.loads(search_result.content[0].text)
            entry_ref = payload["entries"][0]["entry_ref"]
            await reader.call(entry_refs=[entry_ref])
            raise SystemExit("模拟读取句柄后中断")

    agent = LiveRiskVerificationAgent(
        config=RuntimeConfig(
            base_url="https://model.example/v1",
            api_key=SecretStr("test-only-secret"),
            model_name="test-model",
        ),
        toc_index_tool=toc,
        prefetch_quantitative=False,
        agent_factory=BrowseReadThenInterruptAgent,
        observe=lambda *_args, **_kwargs: None,
    )
    recovery = storage.prepare_agent_state_recovery(
        task_id=task.task_id,
        agent_state_key=agent.agent_state_key,
    )

    with pytest.raises(SystemExit, match="模拟读取句柄后中断"):
        agent.run_with_recovery(
            task,
            lambda _command: storage.get_task(task.task_id),
            recovery,
        )

    restored_recovery = storage.prepare_agent_state_recovery(
        task_id=task.task_id,
        agent_state_key=agent.agent_state_key,
    )
    assert restored_recovery.state_json is not None
    restored_state = SourceLedgerAgentState.model_validate_json(
        restored_recovery.state_json,
    )
    restored_access = CompanyEntryAccess.from_snapshot(
        restored_state.company_entry_handle_registry,
    )
    assert restored_access.resolve("E1") == parent_id
    assert restored_access.register(child_id) == "E2"


def test_content_item_ledger_checkpoint_survives_parallel_scope_revision(
    tmp_path,
) -> None:
    from xunjianagent.tools.context import new_source_ledger_state
    from xunjianagent.workflow import (
        HypothesisStatus,
        HypothesisSubmission,
        RiskHypothesisInput,
    )
    from xunjianagent.workflow.storage import SQLiteWorkflowStorage

    storage = SQLiteWorkflowStorage(tmp_path / "workflow.sqlite3")
    task = storage.create_task(
        company_code="000001.SZ",
        company_name="测试公司",
        risk_hypotheses=[],
    )
    state = new_source_ledger_state()
    state.read_source_ids.add("scope-a-content-item")
    storage.save_agent_state_checkpoint(
        task_id=task.task_id,
        agent_state_key="scope-a",
        state_json=state.model_dump_json(),
        safe_point="agent_reply",
    )

    storage.commit_hypothesis_submission(
        task=task,
        submission=HypothesisSubmission(
            hypothesis_id="H-1",
            description="需要验证的财务风险。",
            risk_type="财务舞弊风险",
            expected_status=HypothesisStatus.PENDING,
            reason="并行作用域修订号回归测试。",
            actor="test",
        ),
    )

    recovery = storage.prepare_agent_state_recovery(
        task_id=task.task_id,
        agent_state_key="scope-a",
    )
    assert recovery.status.value == "compatible"
    assert recovery.state_json == state.model_dump_json()


def test_legacy_content_ledger_checkpoint_without_entry_registry_is_stale(
    tmp_path,
) -> None:
    import json
    from xunjianagent.workflow.storage import SQLiteWorkflowStorage

    storage = SQLiteWorkflowStorage(tmp_path / "workflow.sqlite3")
    task = storage.create_task(
        company_code="000001.SZ",
        company_name="测试公司",
        risk_hypotheses=[],
    )
    storage.save_agent_state_checkpoint(
        task_id=task.task_id,
        agent_state_key="risk-verification-main-agent",
        state_json=json.dumps({
            "content_item_source_ledger_version": 1,
            "read_source_ids": ["legacy-source"],
        }),
        safe_point="agent_reply",
    )

    recovery = storage.prepare_agent_state_recovery(
        task_id=task.task_id,
        agent_state_key="risk-verification-main-agent",
    )
    assert recovery.status.value == "stale"
    assert recovery.state_json is None
