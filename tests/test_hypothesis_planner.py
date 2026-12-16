"""假设阶段规划者化的验收测试。

覆盖无原文提交契约、规划者提示词语义、工具边界（不挂 C 区附注工具）。
"""

from __future__ import annotations

import inspect
from types import SimpleNamespace

from agentscope.message import ToolResultState

from xunjianagent.risk_hypothesis.prompts import SYSTEM_PROMPT
from xunjianagent.risk_hypothesis.tools import READ_ONLY_TOOLS
from xunjianagent.tools.hypothesis_submission import (
    complete_risk_hypothesis_phase,
    submit_risk_hypothesis,
)
from xunjianagent.tools.context import tool_context


def _run_submit():
    """调用无原文参数的风险假设提交工具，返回工具结果与提交捕获。"""
    submissions: list[object] = []

    with tool_context(
        task=SimpleNamespace(company_code="000726.SZ"),
        risk_hypotheses=(),
        submit=submissions.append,
        submitted_hypothesis_ids=[],
    ):
        chunk = submit_risk_hypothesis(
            description="需核查收入确认与披露一致性方向",
            risk_type="财务舞弊风险",
            reason="董事会经营讨论显示营收大幅增长，值得进一步核查。",
        )
    return chunk, submissions


def _run_submit_rejected() -> object:
    """提交被打回（存储层抛错）时调用提交工具，返回工具结果。"""

    def _reject(_submission: object) -> None:
        raise ValueError("risk_type 不符合目录约束")

    with tool_context(
        task=SimpleNamespace(company_code="000726.SZ"),
        risk_hypotheses=(),
        submit=_reject,
        submitted_hypothesis_ids=[],
    ):
        return submit_risk_hypothesis(
            description="需核查收入确认与披露一致性方向",
            risk_type="财务舞弊风险",
            reason="董事会经营讨论显示营收大幅增长，值得进一步核查。",
        )


def _run_complete_rejected() -> object:
    """阶段收口被打回（存储层抛错）时调用收口工具，返回工具结果。"""

    def _reject(_command: object) -> None:
        raise ValueError("至少需要一条已提交计划项")

    with tool_context(
        task=SimpleNamespace(company_code="000726.SZ"),
        risk_hypotheses=(),
        submit=_reject,
        phase_completion_submitted=False,
    ):
        return complete_risk_hypothesis_phase()


def _chunk_text(chunk: object) -> str:
    return chunk.content[0].text


def test_submit_accepts_hypothesis_without_original_quote() -> None:
    chunk, submissions = _run_submit()
    assert '"ok": true' in _chunk_text(chunk)
    assert len(submissions) == 1
    submission = submissions[0]
    assert not hasattr(submission, "company_citations")
    assert submission.expected_status.value == "pending"


def test_submit_tool_interface_has_no_company_citations_parameter() -> None:
    assert "company_citations" not in inspect.signature(
        submit_risk_hypothesis,
    ).parameters


def test_submit_rejection_returns_error_state() -> None:
    """提交被打回时工具必须以 ERROR 状态返回（仿 risk_submission）。"""
    chunk = _run_submit_rejected()
    assert chunk.state == ToolResultState.ERROR
    assert _chunk_text(chunk).startswith("提交失败：")


def test_complete_phase_rejection_returns_error_state() -> None:
    """收口被打回时工具必须以 ERROR 状态返回（仿 risk_submission）。"""
    chunk = _run_complete_rejected()
    assert chunk.state == ToolResultState.ERROR
    text = _chunk_text(chunk)
    assert text.startswith("提交失败：")
    assert "提交失败" in text


def test_system_prompt_is_planner_role() -> None:
    assert "规划者" in SYSTEM_PROMPT
    assert "company_citations" not in SYSTEM_PROMPT
    assert "原文引用" not in SYSTEM_PROMPT
    assert "泛化核查方向" in SYSTEM_PROMPT
    assert "立项依据" in SYSTEM_PROMPT
    assert "按一级标签综合判断" in SYSTEM_PROMPT
    assert "二级标签不需要逐项作适用性判断" in SYSTEM_PROMPT
    # 验证级措辞退役
    assert "策略 β" not in SYSTEM_PROMPT
    assert "判断是否成立" not in SYSTEM_PROMPT
    assert "对确认的风险" not in SYSTEM_PROMPT
    # 数值型标签只做读数判断，计算留给执行者
    assert "具体勾稽计算不在本阶段展开" in SYSTEM_PROMPT


def test_planner_tools_exclude_account_index() -> None:
    tool_names = {getattr(tool, 'name', '') for tool in READ_ONLY_TOOLS}
    assert "list_accounts" not in tool_names
    assert "search_accounts" not in tool_names
    assert "browse_toc" in tool_names
    assert "get_risk_type_details" in tool_names
