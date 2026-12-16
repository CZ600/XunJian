"""验证阶段执行者化的验收测试。

对应 .scratch/planner-executor-split/issues/06-verification-executor.md。
"""

from __future__ import annotations

import json

from xunjianagent.risk_verification.prompts import SYSTEM_PROMPT, workflow_message
from xunjianagent.risk_verification.tools import READ_ONLY_TOOLS
from xunjianagent.tools.toc_sources import read_section_text_tool
from xunjianagent.tools.risk_submission import submit_risk_point_tool
from xunjianagent.workflow import (
    AssessmentTaskView,
    ExecutionCondition,
    HypothesisStatus,
    WorkflowPhase,
)


def _task() -> AssessmentTaskView:
    return AssessmentTaskView(
        task_id="TASK-T",
        company_code="000038.SZ",
        company_name="测试公司",
        workflow_phase=WorkflowPhase.RISK_VERIFICATION,
        execution_condition=ExecutionCondition.READY,
        revision=1,
        archived_at=None,
        risk_hypotheses=_hypothesis_view(),
        risk_points=(),
        audit_records=(),
        report_path=None,
    )


def _hypothesis_view():
    from xunjianagent.workflow import RiskHypothesisView

    return (
        RiskHypothesisView(
            hypothesis_id="HYP-1",
            description="需核查收入确认与披露一致性方向",
            status=HypothesisStatus.PENDING,
            risk_type="收入异常",
            reason="董事会讨论称营收大幅增长（触发句引用），行业背景为应用软件。",
        ),
    )


def _payload(msg) -> dict:
    content = msg.content
    if isinstance(content, list):
        content = "".join(getattr(block, "text", "") for block in content)
    return json.loads(content)


def test_system_prompt_is_executor_role() -> None:
    assert SYSTEM_PROMPT.startswith("你是询鉴的风险验证主 Agent。")
    assert "开始核查前，先阅读与当前核查任务匹配的 Skill" in SYSTEM_PROMPT
    assert "执行者与报告者" not in SYSTEM_PROMPT
    assert "规划者" not in SYSTEM_PROMPT
    assert "并行" not in SYSTEM_PROMPT
    assert "环境变量" not in SYSTEM_PROMPT
    assert "skip_risk_hypothesis" in SYSTEM_PROMPT
    assert "get_risk_type_details" in SYSTEM_PROMPT
    assert "数值型标签" in SYSTEM_PROMPT and "文本型标签" in SYSTEM_PROMPT
    # 复核者措辞退役
    assert "默认质疑" not in SYSTEM_PROMPT
    # 处置三口径齐备
    assert "形成风险点、明确无风险（丢弃）或跳过并说明理由" in SYSTEM_PROMPT


def test_workflow_message_keeps_contract_without_developer_plan_note() -> None:
    payload = _payload(workflow_message(_task()))
    # 三键与条目字段名沿用既有契约
    assert set(
        ["task_id", "company_code", "company_name", "pending_hypotheses",
         "returned_risk_points", "existing_risk_points"],
    ) <= set(payload)
    entry = payload["pending_hypotheses"][0]
    assert set(entry) == {
        "hypothesis_id", "description", "risk_type", "reason",
        "formed_risk_points",
    }
    assert entry["risk_type"] == "收入异常"
    assert "plan_note" not in payload


def test_executor_tools_include_definition_lookup() -> None:
    names = {getattr(tool, "name", "") for tool in READ_ONLY_TOOLS}
    assert "get_risk_type_details" in names
    assert "read_section_text" in names
    assert "list_accounts" in names


def test_prompt_and_quote_schema_separates_company_and_database_sources() -> None:
    assert "只填写 claim_id、entry_ref、item_no 和" in SYSTEM_PROMPT
    assert "系统会根据已读取的内容项生成完整引文" in SYSTEM_PROMPT
    assert "数据库快照引用另填 database_citations" in SYSTEM_PROMPT
    schema = submit_risk_point_tool.input_schema
    company = schema["$defs"]["CompanyCitationToolInput"]["properties"]
    assert set(company) == {"claim_id", "entry_ref", "item_no", "purpose"}
    assert "entry_id" not in SYSTEM_PROMPT
    database = schema["$defs"]["DatabaseCitationToolInput"]["properties"]
    quote = database["quote"]
    assert "连续原文" in quote["description"]
    assert "不得概括" in quote["description"]
    assert "不得拼接" in quote["description"]
    assert "不得省略" in quote["description"]


def test_read_section_text_schema_requires_entry_ref_array() -> None:
    schema = read_section_text_tool.input_schema
    assert schema["required"] == ["entry_refs"]
    entry_refs = schema["properties"]["entry_refs"]
    assert entry_refs["type"] == "array"
    assert entry_refs["items"] == {"type": "string"}
    assert entry_refs["description"]
    assert "entry_ids" not in schema["properties"]
