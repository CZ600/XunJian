"""零提交会话止血与终止诊断的集成测试。

覆盖三个场景:
- 风险验证阶段零提交会话:不固化 agent_reply 快照,发出根因归类观测,
  重跑自权威业务状态重建(不继承失败现场);
- 风险验证阶段有提交但轮次耗尽:终止原因可见,快照照常保存;
- 风险假设阶段零提交会话:与验证阶段同构的止血行为。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agentscope.message import (
    AssistantMsg,
    Msg,
    TextBlock,
    ToolCallBlock,
    ToolResultBlock,
    ToolResultState,
)
from agentscope.state import AgentState
from agentscope.tool import Toolkit
from agentscope.types import ReplyFinishedReason
import pytest
from pydantic import SecretStr

from xunjianagent.config import RuntimeConfig
from xunjianagent.risk_hypothesis import LiveRiskHypothesisAgent
from xunjianagent.risk_verification import LiveRiskVerificationAgent
from xunjianagent.runtime_observation import RuntimeObservation
from xunjianagent.sources import TocIndexTool
from xunjianagent.workflow import (
    AgentRetryExhausted,
    AssessmentTaskExecutor,
    HypothesisStatus,
    RiskHypothesisInput,
    WorkflowPhase,
)

PREVIEW_SKILL = (
    Path(__file__).parents[1]
    / "xunjianagent"
    / "skills"
    / "风险验证来源引用预览"
)
TOC_INDEX_PATH = (
    Path(__file__).parents[1]
    / "output"
    / "toc_extract"
    / "000005.SZ_2021_annual_report_cn_1209866884_索引.json"
)


def _config() -> RuntimeConfig:
    return RuntimeConfig(
        base_url="https://model.example/v1",
        api_key=SecretStr("test-only-secret"),
        model_name="test-model",
    )


def _read_only_call(call_id: str) -> Msg:
    """模拟一条"读了资料但未提交"的对话历史。"""

    return Msg(
        name="assistant",
        role="assistant",
        content=[
            ToolCallBlock(id=call_id, name="read_section_text", input="{}"),
            ToolResultBlock(
                id=call_id,
                name="read_section_text",
                output=[TextBlock(text="原文内容")],
                state=ToolResultState.SUCCESS,
            ),
        ],
    )


class _ZeroSubmitAgent:
    """模拟弱模型:读了资料后输出纯文本总结,从不调受控提交工具。"""

    received_messages: list[str] = []

    def __init__(self, *, name: str, state: AgentState, **_kwargs: Any) -> None:
        self.name = name
        self.state = state

    async def reply(self, message: Any) -> Any:
        content = message.content
        _ZeroSubmitAgent.received_messages.append(
            "".join(
                getattr(block, "text", "")
                for block in content
            )
            if isinstance(content, list)
            else str(content),
        )
        # 模拟"读了多份资料后直接输出总结"的文本逃逸形态。
        for index in range(4):
            self.state.context.append(_read_only_call(f"call-{index}"))
        return AssistantMsg(
            name=self.name,
            content="该公司整体风险可控，我认为无需形成风险点。",
        )


class _DiscardThenExhaustedAgent:
    """成功提交一次后,以轮次耗尽状态终止会话。"""

    def __init__(
        self,
        *,
        name: str,
        toolkit: Toolkit,
        state: AgentState,
        hypothesis_ids: list[str],
        **_kwargs: Any,
    ) -> None:
        self.name = name
        self.state = state
        self._toolkit = toolkit
        self._hypothesis_ids = hypothesis_ids

    async def reply(self, _message: Any) -> Any:
        discard = await self._toolkit.get_tool("discard_risk_hypothesis")
        assert discard is not None
        while self._hypothesis_ids:
            hypothesis_id = self._hypothesis_ids.pop(0)
            await discard.call(
                hypothesis_id=hypothesis_id,
                discard_reason="轮次耗尽前完成的处置。",
            )
        return Msg(
            name=self.name,
            role="assistant",
            content=[TextBlock(text="轮次预算耗尽，被迫中断。")],
            finished_reason=ReplyFinishedReason.EXCEED_MAX_ITERS,
        )


class _RejectedSubmitAgent:
    """尝试提交但引用未读来源,全部被业务校验打回(跨轮自愈形态)。"""

    def __init__(
        self,
        *,
        name: str,
        toolkit: Toolkit,
        state: AgentState,
        hypothesis_id: str = "HYP-001",
        **_kwargs: Any,
    ) -> None:
        self.name = name
        self.state = state
        self._toolkit = toolkit
        self._hypothesis_id = hypothesis_id

    async def reply(self, _message: Any) -> Any:
        submit = await self._toolkit.get_tool("submit_risk_point")
        assert submit is not None
        arguments = {
            "overview": "货币资金受限比例异常",
            "conclusion": "受限资金占比高于同行业。",
            "claims": [{"claim_id": "c1", "statement": "受限资金占比高"}],
            "company_citations": [{
                "claim_id": "c1",
                "source_id": "toc:000005.SZ:未读取的条目",
                "quote": "任意文本",
                "purpose": "support",
            }],
            "hypothesis_id": self._hypothesis_id,
        }
        chunk = await submit.call(**arguments)
        # 真实运行时由 AgentScope 把每次调用追加进消息历史,这里手工补齐。
        call_id = "call-submit-1"
        self.state.context.append(
            Msg(
                name=self.name,
                role="assistant",
                content=[
                    ToolCallBlock(
                        id=call_id,
                        name="submit_risk_point",
                        input=json.dumps(arguments, ensure_ascii=False),
                    ),
                    ToolResultBlock(
                        id=call_id,
                        name="submit_risk_point",
                        output=list(chunk.content),
                        state=chunk.state,
                    ),
                ],
            ),
        )
        return AssistantMsg(
            name=self.name,
            content="提交失败，本轮未能形成风险点。",
        )


def _verification_executor(
    database: Path,
    reports: Path,
    observations: list[RuntimeObservation],
    agent_factory: Any,
) -> AssessmentTaskExecutor:
    agent = LiveRiskVerificationAgent(
        config=_config(),
        toc_index_tool=TocIndexTool([]),
        preview_skill=PREVIEW_SKILL,
        observe=observations.append,
        agent_factory=agent_factory,
    )
    return AssessmentTaskExecutor(
        state_database=database,
        reports_directory=reports,
        risk_verification_runner=agent,
        observe=observations.append,
    )


def _hypothesis_executor(
    database: Path,
    reports: Path,
    observations: list[RuntimeObservation],
    agent_factory: Any,
) -> AssessmentTaskExecutor:
    agent = LiveRiskHypothesisAgent(
        config=_config(),
        toc_index_tool=TocIndexTool([]),
        preview_skill=PREVIEW_SKILL,
        observe=observations.append,
        agent_factory=agent_factory,
    )
    return AssessmentTaskExecutor(
        state_database=database,
        reports_directory=reports,
        risk_hypothesis_runner=agent,
        observe=observations.append,
    )


def _create_verification_task(
    executor: AssessmentTaskExecutor,
    count: int,
) -> Any:
    return executor.create_task(
        company_code="000005.SZ",
        company_name="深圳世纪星源股份有限公司",
        risk_hypotheses=[
            RiskHypothesisInput(f"HYP-{index:03d}", f"第 {index} 项风险假设。")
            for index in range(1, count + 1)
        ],
    )


def test_zero_submission_session_skips_checkpoint_and_diagnostics(
    tmp_path: Path,
) -> None:
    observations: list[RuntimeObservation] = []
    executor = _verification_executor(
        tmp_path / "workflow.sqlite3",
        tmp_path / "reports",
        observations,
        lambda **kwargs: _ZeroSubmitAgent(**kwargs),
    )
    created = _create_verification_task(executor, 1)
    with pytest.raises(AgentRetryExhausted):
        executor.run_next(created.task_id)
    task = executor.get_task(created.task_id)

    # 任务停留在验证阶段,假设未被处置。
    assert task.workflow_phase == WorkflowPhase.RISK_VERIFICATION
    assert all(
        item.status is HypothesisStatus.PENDING
        for item in task.risk_hypotheses
    )
    # 零提交根因被归类为文本逃逸(读了资料、纯文本收尾)。
    diagnostics = [
        event
        for event in observations
        if event.category == "diagnostics"
        and event.name == "zero_submission"
    ]
    assert len(diagnostics) == 3
    assert all(
        event.details["cause"] == "text_escape"
        for event in diagnostics
    )
    assert all(
        event.details["tool_calls_total"] == 4
        for event in diagnostics
    )
    # 零提交会话不固化任何快照。
    assert not any(
        event.category == "checkpoint"
        and event.name == "agent_state_saved"
        for event in observations
    )


def test_zero_submission_session_is_not_restored_on_retry(
    tmp_path: Path,
) -> None:
    database = tmp_path / "workflow.sqlite3"
    first_observations: list[RuntimeObservation] = []
    first = _verification_executor(
        database,
        tmp_path / "reports",
        first_observations,
        lambda **kwargs: _ZeroSubmitAgent(**kwargs),
    )
    created = _create_verification_task(first, 2)
    with pytest.raises(AgentRetryExhausted):
        first.run_next(created.task_id)

    # 重跑换用会提交的 Agent:不得恢复上一轮的失败现场。
    retry_observations: list[RuntimeObservation] = []

    def retry_factory(**kwargs: Any) -> _DiscardThenExhaustedAgent:
        return _DiscardThenExhaustedAgent(
            **kwargs,
            hypothesis_ids=["HYP-001", "HYP-002"],
        )

    retried = _verification_executor(
        database,
        tmp_path / "reports",
        retry_observations,
        retry_factory,
    ).run_next(created.task_id)

    assert all(
        item.status is HypothesisStatus.DISCARDED
        for item in retried.risk_hypotheses
    )
    # 快照缺失触发权威业务状态回退,而非恢复失败对话。
    assert any(
        event.category == "recovery"
        and event.name == "business_state_fallback"
        for event in retry_observations
    )
    assert not any(
        event.category == "recovery"
        and event.name == "agent_state_restored"
        for event in retry_observations
    )


def test_exhausted_session_with_submissions_saves_checkpoint(
    tmp_path: Path,
) -> None:
    observations: list[RuntimeObservation] = []

    def factory(**kwargs: Any) -> _DiscardThenExhaustedAgent:
        return _DiscardThenExhaustedAgent(
            **kwargs,
            hypothesis_ids=["HYP-001", "HYP-002"],
        )

    executor = _verification_executor(
        tmp_path / "workflow.sqlite3",
        tmp_path / "reports",
        observations,
        factory,
    )
    created = _create_verification_task(executor, 2)
    task = executor.run_next(created.task_id)

    assert all(
        item.status is HypothesisStatus.DISCARDED
        for item in task.risk_hypotheses
    )
    # 轮次耗尽即使有提交也必须可见。
    exhausted = [
        event
        for event in observations
        if event.category == "agent"
        and event.details.get("finished_reason") == "exceed_max_iters"
    ]
    assert len(exhausted) == 1
    # 有提交的会话照常固化快照。
    assert any(
        event.category == "checkpoint"
        and event.name == "agent_state_saved"
        for event in observations
    )


def test_zero_submission_retry_injects_root_cause_guidance(
    tmp_path: Path,
) -> None:
    """同实例重跑时,上一轮零提交根因转化为消息内针对性引导。"""

    _ZeroSubmitAgent.received_messages.clear()
    observations: list[RuntimeObservation] = []
    executor = _verification_executor(
        tmp_path / "workflow.sqlite3",
        tmp_path / "reports",
        observations,
        lambda **kwargs: _ZeroSubmitAgent(**kwargs),
    )
    created = _create_verification_task(executor, 1)
    with pytest.raises(AgentRetryExhausted):
        executor.run_next(created.task_id)
    with pytest.raises(AgentRetryExhausted):
        executor.run_next(created.task_id)

    assert len(_ZeroSubmitAgent.received_messages) == 6
    first = json.loads(_ZeroSubmitAgent.received_messages[0])
    second = json.loads(_ZeroSubmitAgent.received_messages[1])
    # 首轮消息不带引导;重跑消息带文本逃逸的矫正引导。
    assert "retry_guidance" not in first
    assert "纯文本" in second["retry_guidance"]
    assert "受控提交" in second["retry_guidance"]


def test_rejected_submissions_session_keeps_checkpoint_for_retry(
    tmp_path: Path,
) -> None:
    """零提交但有提交尝试的会话保留现场,重跑可续接自愈。"""

    observations: list[RuntimeObservation] = []
    executor = _verification_executor(
        tmp_path / "workflow.sqlite3",
        tmp_path / "reports",
        observations,
        lambda **kwargs: _RejectedSubmitAgent(**kwargs),
    )
    created = _create_verification_task(executor, 1)
    with pytest.raises(AgentRetryExhausted):
        executor.run_next(created.task_id)
    task = executor.get_task(created.task_id)

    assert task.workflow_phase == WorkflowPhase.RISK_VERIFICATION
    diagnostics = [
        event
        for event in observations
        if event.category == "diagnostics"
        and event.name == "zero_submission"
    ]
    assert len(diagnostics) == 3
    assert all(
        event.details["cause"] == "submission_rejected"
        for event in diagnostics
    )
    assert all(
        event.details["submission_attempts"] >= 1
        for event in diagnostics
    )
    assert any(
        event.category == "checkpoint"
        and event.name == "agent_state_saved"
        for event in observations
    )


def test_hypothesis_zero_submission_session_skips_checkpoint(
    tmp_path: Path,
) -> None:
    observations: list[RuntimeObservation] = []
    executor = _hypothesis_executor(
        tmp_path / "workflow.sqlite3",
        tmp_path / "reports",
        observations,
        lambda **kwargs: _ZeroSubmitAgent(**kwargs),
    )
    created = executor.create_task(
        company_code="000005.SZ",
        company_name="深圳世纪星源股份有限公司",
        risk_hypotheses=[],
    )
    with pytest.raises(AgentRetryExhausted):
        executor.run_next(created.task_id)
    task = executor.get_task(created.task_id)

    assert task.workflow_phase == WorkflowPhase.RISK_HYPOTHESIS
    diagnostics = [
        event
        for event in observations
        if event.category == "diagnostics"
        and event.name == "zero_submission"
    ]
    assert len(diagnostics) == 3
    assert all(
        event.details["cause"] == "text_escape"
        for event in diagnostics
    )
    assert not any(
        event.category == "checkpoint"
        and event.name == "agent_state_saved"
        for event in observations
    )
