from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from agentscope.event import ToolResultEndEvent
from agentscope.message import ToolResultState
import pytest
from pydantic import SecretStr

from xunjianagent.config import RuntimeConfig
from xunjianagent.report_generation import LiveReportGenerationAgent
from xunjianagent.workflow import (
    AgentRetryExhausted,
    AssessmentTaskExecutor,
    AssessmentTaskView,
    FactClaimDraft,
    RiskHypothesisCompletion,
    RiskHypothesisInput,
    RiskPointStatus,
    RiskPointReviewSubmission,
    RiskPointSubmission,
    RiskVerificationCompletion,
    VerificationConclusionDraft,
    WorkflowStateError,
)
from xunjianagent.workflow.storage import SQLiteWorkflowStorage
from tests.workflow_test_support import (
    historical_case,
    quantitative_assessment,
    source_citation,
    supported_review,
)


def _config(agent_max_idle_attempts: int = 3) -> RuntimeConfig:
    return RuntimeConfig(
        base_url="https://model.example/v1",
        api_key=SecretStr("test-only-secret"),
        model_name="test-model",
        agent_max_idle_attempts=agent_max_idle_attempts,
    )


class _AcceptingRiskRunner:
    """把 pending 风险推进到 provisionally_confirmed。"""

    def run(
        self,
        task: AssessmentTaskView,
        submit: Callable[[object], AssessmentTaskView],
    ) -> None:
        for hypothesis in task.risk_hypotheses:
            if hypothesis.status == "pending":
                submit(
                    RiskPointSubmission(
                        hypothesis_id=hypothesis.hypothesis_id,
                        risk_point_id=None,
                        target_status=RiskPointStatus.PROVISIONALLY_CONFIRMED,
                        risk_type=None,
                        actor="test_setup",
                        conclusion=VerificationConclusionDraft(
                            overview="报告生成前置风险",
                            conclusion="前置结论。",
                            claims=(
                                FactClaimDraft(
                                    claim_id="CLAIM-SETUP",
                                    statement="前置事实主张。",
                                ),
                            ),
                            citations=(source_citation("CLAIM-SETUP"),),
                        ),
                    ),
                )
                submit(RiskHypothesisCompletion(hypothesis.hypothesis_id, "test_setup"))
        submit(RiskVerificationCompletion("test_setup"))


class _AcceptingEvidenceRunner:
    """把 provisionally_confirmed 风险推进到 accepted。"""

    def run(
        self,
        task: AssessmentTaskView,
        submit: Callable[[RiskPointReviewSubmission], AssessmentTaskView],
    ) -> None:
        for risk in task.risk_points:
            if risk.status == RiskPointStatus.PROVISIONALLY_CONFIRMED:
                submit(
                    RiskPointReviewSubmission(
                        risk_point_id=risk.risk_point_id,
                        expected_status=risk.status,
                        target_status=RiskPointStatus.ACCEPTED,
                        reason="前置采信。",
                        actor="test_setup",
                        fact_claim_reviews=(supported_review("CLAIM-SETUP"),),
                        historical_cases=(historical_case(),),
                    ),
                )


def _advance_to_report_generation(
    tmp_path: Path,
    *,
    observe: Callable[[Any], None] | None = None,
    agent_max_idle_attempts: int = 3,
) -> tuple[AssessmentTaskExecutor, str]:
    """构造任务并推进到 report_generation 阶段，返回执行器与任务号。"""

    executor = AssessmentTaskExecutor(
        state_database=tmp_path / "workflow.sqlite3",
        reports_directory=tmp_path / "reports",
        risk_verification_runner=_AcceptingRiskRunner(),
        evidence_tracing_runner=_AcceptingEvidenceRunner(),
        observe=observe,
        agent_max_idle_attempts=agent_max_idle_attempts,
    )
    created = executor.create_task(
        company_code="000038.SZ",
        company_name="测试公司",
        risk_hypotheses=[
            RiskHypothesisInput(
                hypothesis_id="RISK-REPORT-001",
                description="报告生成前置风险。",
            ),
        ],
        benchmark_report_type="年报",
        benchmark_year=2024,
    )
    SQLiteWorkflowStorage(tmp_path / "workflow.sqlite3").save_quantitative_assessment(
        created.task_id,
        quantitative_assessment(),
    )
    task = executor.run_next(created.task_id)
    assert task.workflow_phase.value == "evidence_tracing"
    task = executor.run_next(created.task_id)
    assert task.workflow_phase.value == "report_generation"
    return executor, created.task_id


class _FlakyReportAgent:
    """前若干次异常，之后通过唯一工具提交综合研判。"""

    def __init__(self, name: str, fail_times: int) -> None:
        self.name = name
        self._fail_times = fail_times
        self.call_count = 0
        self.state = SimpleNamespace(session_id="test-report-retry")

        self._toolkit: Any = None

    async def reply_stream(self, message: Any) -> Any:
        del message
        self.call_count += 1
        if self.call_count <= self._fail_times:
            raise RuntimeError(f"模拟报告生成第 {self.call_count} 次失败")
        submit = await self._toolkit.get_tool("submit_comprehensive_judgment")
        assert submit is not None
        await submit.call(
            reasoning="已采信风险成立，但整体影响有限。",
            core_risk_point_ids=[],
            quantitative_consistency="量化评估与定性研判一致。",
        )
        yield ToolResultEndEvent(
            reply_id="reply-1",
            tool_call_id="tool-1",
            state=ToolResultState.SUCCESS,
        )


class _CorrectingReportAgent(_FlakyReportAgent):
    """同一轮先提交非法编号，再修正后成功提交。"""

    async def reply_stream(self, message: Any) -> Any:
        del message
        self.call_count += 1
        submit = await self._toolkit.get_tool("submit_comprehensive_judgment")
        assert submit is not None
        with pytest.raises(WorkflowStateError, match="已采信"):
            await submit.call(
                reasoning="先尝试错误编号。",
                core_risk_point_ids=["RISK-NOT-EXISTS"],
                quantitative_consistency="量化评估与定性研判一致。",
            )
        accepted = await submit.call(
            reasoning="修正编号后完成综合研判。",
            core_risk_point_ids=[],
            quantitative_consistency="量化评估与定性研判一致。",
        )
        assert accepted.state is ToolResultState.SUCCESS
        yield ToolResultEndEvent(
            reply_id="reply-corrected",
            tool_call_id="tool-corrected",
            state=ToolResultState.SUCCESS,
        )


class _NaturalLanguageOnlyAgent(_FlakyReportAgent):
    """只返回自然语言，不调用受控提交工具。"""

    async def reply_stream(self, message: Any) -> Any:
        del message
        self.call_count += 1
        if False:
            yield None


class _SubmittingThenFailingAgent(_FlakyReportAgent):
    """工具成功后模拟流收尾异常。"""

    async def reply_stream(self, message: Any) -> Any:
        del message
        self.call_count += 1
        submit = await self._toolkit.get_tool("submit_comprehensive_judgment")
        assert submit is not None
        await submit.call(
            reasoning="成功提交后模拟消息流收尾异常。",
            core_risk_point_ids=[],
            quantitative_consistency="量化评估与定性研判一致。",
        )
        raise RuntimeError("模拟工具成功后的流收尾异常")
        if False:
            yield None


def test_report_generation_retries_and_eventually_succeeds(tmp_path: Path) -> None:
    events: list[Any] = []
    flaky_agent = _FlakyReportAgent("报告生成 Agent", fail_times=2)
    report_agent = LiveReportGenerationAgent(
        config=_config(agent_max_idle_attempts=4),
        observe=events.append,
        agent_factory=lambda **kwargs: _with_toolkit(flaky_agent, kwargs["toolkit"]),
    )
    executor, task_id = _advance_to_report_generation(
        tmp_path,
        observe=events.append,
        agent_max_idle_attempts=4,
    )
    executor._report_generation_runner = report_agent  # type: ignore[attr-defined]

    completed = executor.run_next(task_id)

    assert completed.workflow_phase.value == "completed"
    assert flaky_agent.call_count == 3  # 失败 2 次 + 成功 1 次
    assert completed.comprehensive_judgment is not None
    assert not (tmp_path / "reports").exists()
    retry_events = [
        e
        for e in events
        if e.category == "retry" and e.name == "agent_retry_scheduled"
    ]
    assert len(retry_events) == 2
    starts = [e for e in events if e.name == "agent_run_started"]
    finishes = [e for e in events if e.name == "agent_run_finished"]
    assert [event.details["run_attempt"] for event in starts] == [1, 2, 3]
    assert [event.details["run_attempt"] for event in finishes] == [1, 2, 3]
    assert [event.details["finished_reason"] for event in finishes] == [
        "error",
        "error",
        "completed",
    ]
    assert finishes[-1].details["submission_count"] == 1


def test_report_generation_raises_after_exhausting_attempts(
    tmp_path: Path,
) -> None:
    flaky_agent = _FlakyReportAgent("报告生成 Agent", fail_times=99)
    report_agent = LiveReportGenerationAgent(
        config=_config(agent_max_idle_attempts=2),
        observe=lambda _event: None,
        agent_factory=lambda **kwargs: _with_toolkit(flaky_agent, kwargs["toolkit"]),
    )
    executor, task_id = _advance_to_report_generation(
        tmp_path,
        agent_max_idle_attempts=2,
    )
    executor._report_generation_runner = report_agent  # type: ignore[attr-defined]

    with pytest.raises(AgentRetryExhausted, match="连续 2 次执行"):
        executor.run_next(task_id)

    assert flaky_agent.call_count == 2  # 恰好达到连续无进展上限


def test_report_generation_corrects_submission_in_same_agent_run(
    tmp_path: Path,
) -> None:
    correcting_agent = _CorrectingReportAgent("报告生成 Agent", fail_times=0)
    report_agent = LiveReportGenerationAgent(
        config=_config(agent_max_idle_attempts=2),
        agent_factory=lambda **kwargs: _with_toolkit(
            correcting_agent,
            kwargs["toolkit"],
        ),
    )
    executor, task_id = _advance_to_report_generation(
        tmp_path,
        agent_max_idle_attempts=2,
    )
    executor._report_generation_runner = report_agent  # type: ignore[attr-defined]

    completed = executor.run_next(task_id)

    assert completed.workflow_phase.value == "completed"
    assert correcting_agent.call_count == 1
    assert completed.comprehensive_judgment is not None
    assert completed.comprehensive_judgment.core_risk_point_ids == ()


def test_natural_language_without_submission_never_completes_report(
    tmp_path: Path,
) -> None:
    natural_language_agent = _NaturalLanguageOnlyAgent(
        "报告生成 Agent",
        fail_times=0,
    )
    report_agent = LiveReportGenerationAgent(
        config=_config(agent_max_idle_attempts=2),
        agent_factory=lambda **kwargs: _with_toolkit(
            natural_language_agent,
            kwargs["toolkit"],
        ),
    )
    executor, task_id = _advance_to_report_generation(
        tmp_path,
        agent_max_idle_attempts=2,
    )
    executor._report_generation_runner = report_agent  # type: ignore[attr-defined]

    with pytest.raises(AgentRetryExhausted, match="连续 2 次执行"):
        executor.run_next(task_id)

    failed = executor.get_task(task_id)
    assert failed.workflow_phase.value == "report_generation"
    assert failed.comprehensive_judgment is None
    assert natural_language_agent.call_count == 2


def test_successful_submission_ignores_later_stream_cleanup_failure(
    tmp_path: Path,
) -> None:
    submitting_agent = _SubmittingThenFailingAgent(
        "报告生成 Agent",
        fail_times=0,
    )
    report_agent = LiveReportGenerationAgent(
        config=_config(agent_max_idle_attempts=2),
        agent_factory=lambda **kwargs: _with_toolkit(
            submitting_agent,
            kwargs["toolkit"],
        ),
    )
    executor, task_id = _advance_to_report_generation(tmp_path)
    executor._report_generation_runner = report_agent  # type: ignore[attr-defined]

    completed = executor.run_next(task_id)

    assert completed.workflow_phase.value == "completed"
    assert submitting_agent.call_count == 1
    assert completed.comprehensive_judgment is not None


def test_executor_rejects_non_positive_agent_idle_attempts(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="正整数"):
        AssessmentTaskExecutor(
            state_database=tmp_path / "workflow.sqlite3",
            reports_directory=tmp_path / "reports",
            agent_max_idle_attempts=0,
        )


def _with_toolkit(agent: _FlakyReportAgent, toolkit: Any) -> _FlakyReportAgent:
    agent._toolkit = toolkit
    return agent
