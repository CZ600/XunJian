"""风险假设收敛规格的业务接缝测试。"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest
from agentscope.message import ToolResultState

from xunjianagent.risk_hypothesis.prompts import SYSTEM_PROMPT
from xunjianagent.tools.context import tool_context
from xunjianagent.tools.hypothesis_submission import submit_risk_hypothesis
from xunjianagent.tools.toc_sources import get_risk_type_details
from xunjianagent.workflow import (
    AssessmentTaskExecutor,
    ComprehensiveJudgmentSubmission,
    FactClaimDraft,
    HypothesisSubmission,
    HypothesisStatus,
    QuantitativeAssessmentView,
    RiskHypothesisInput,
    RiskHypothesisPhaseCompletion,
    RiskHypothesisCompletion,
    RiskPointStatus,
    RiskPointSubmission,
    RiskVerificationCompletion,
    VerificationConclusionDraft,
    WorkflowPhase,
    WorkflowStateError,
)
from xunjianagent.workflow.storage import SQLiteWorkflowStorage
from tests.workflow_test_support import source_citation


def _payload(chunk: object) -> dict:
    return json.loads(chunk.content[0].text)


def _conclusion(name: str) -> VerificationConclusionDraft:
    claim_id = f"CLAIM-{name}"
    return VerificationConclusionDraft(
        overview=name,
        conclusion=f"{name} 的验证结论。",
        claims=(FactClaimDraft(claim_id, "公司材料支持该项判断。"),),
        citations=(source_citation(claim_id),),
    )


def test_hypothesis_tool_accepts_primary_and_reports_cover_result() -> None:
    submissions: list[object] = []
    existing = SimpleNamespace(
        hypothesis_id="HYP-OLD",
        risk_type="财务风险",
        description="旧方向",
    )

    with tool_context(
        task=SimpleNamespace(risk_hypotheses=(existing,)),
        risk_hypotheses=(existing,),
        submit=submissions.append,
        submitted_hypothesis_ids=[],
    ):
        chunk = submit_risk_hypothesis(
            description="需从报表趋势与资产结构综合核查财务风险方向",
            risk_type="财务风险",
            reason="公司经营数据出现持续背离迹象。",
        )

    assert chunk.state is ToolResultState.SUCCESS
    result = _payload(chunk)
    assert result["action"] == "updated"
    assert result["hypothesis_id"] == "HYP-OLD"
    assert "已覆盖旧假设" in result["message"]
    assert len(submissions) == 1


def test_hypothesis_tool_rejects_secondary_type_without_calling_submit() -> None:
    called = False

    def submit(_command: object) -> None:
        nonlocal called
        called = True

    with tool_context(
        task=SimpleNamespace(risk_hypotheses=()),
        risk_hypotheses=(),
        submit=submit,
        submitted_hypothesis_ids=[],
    ):
        chunk = submit_risk_hypothesis(
            description="需核查收入方向",
            risk_type="收入异常",
            reason="公司收入结构出现异常迹象。",
        )

    assert chunk.state is ToolResultState.ERROR
    assert "一级标签" in chunk.content[0].text
    assert called is False


def test_primary_details_include_children_and_secondary_lookup_stays_compatible() -> None:
    primary = _payload(get_risk_type_details("财务风险"))
    assert primary["ok"] is True
    assert primary["granularity"] == "primary"
    assert primary["primary_category"] == "财务风险"
    assert any(item["standard_name"] == "毛利率异动" for item in primary["children"])
    assert all(item["navigation"] for item in primary["children"])

    secondary = _payload(get_risk_type_details("毛利率异动"))
    assert secondary["ok"] is True
    assert secondary["granularity"] == "secondary"
    assert secondary["members"]


class _SubmitAndCoverHypothesisRunner:
    def run(
        self,
        _task: object,
        submit: Callable[[object], object],
    ) -> None:
        submit(HypothesisSubmission(
            "HYP-FIRST",
            "旧财务方向",
            "财务风险",
            HypothesisStatus.PENDING,
            "首次触发",
            "test",
        ))
        submit(HypothesisSubmission(
            "HYP-SECOND",
            "更新后的财务综合方向",
            "财务风险",
            HypothesisStatus.PENDING,
            "新的公司特定触发",
            "test",
        ))
        submit(HypothesisSubmission(
            "HYP-GOV",
            "治理方向",
            "公司治理风险",
            HypothesisStatus.PENDING,
            "治理资料触发",
            "test",
        ))
        submit(RiskHypothesisPhaseCompletion("test"))


def test_same_primary_is_covered_without_creating_second_hypothesis(
    tmp_path: Path,
) -> None:
    executor = AssessmentTaskExecutor(
        state_database=tmp_path / "workflow.sqlite3",
        reports_directory=tmp_path / "reports",
        risk_hypothesis_runner=_SubmitAndCoverHypothesisRunner(),
    )
    task = executor.create_task(
        company_code="000001.SZ",
        company_name="测试公司",
        risk_hypotheses=[],
    )

    advanced = executor.run_next(task.task_id)

    assert advanced.workflow_phase is WorkflowPhase.RISK_VERIFICATION
    assert [(item.hypothesis_id, item.risk_type, item.description) for item in advanced.risk_hypotheses] == [
        ("HYP-FIRST", "财务风险", "更新后的财务综合方向"),
        ("HYP-GOV", "公司治理风险", "治理方向"),
    ]
    overwritten = [
        item for item in advanced.audit_records
        if item.event_type == "hypothesis_overwritten"
    ]
    assert len(overwritten) == 1
    assert overwritten[0].object_id == "HYP-FIRST"
    assert "已覆盖旧假设" in overwritten[0].reason
    assert "旧财务方向" in overwritten[0].reason
    assert "首次触发" in overwritten[0].reason
    assert "更新后的财务综合方向" in overwritten[0].reason
    assert "新的公司特定触发" in overwritten[0].reason


class _ZeroHypothesisRunner:
    def run(self, _task: object, submit: Callable[[object], object]) -> None:
        submit(RiskHypothesisPhaseCompletion("test"))


class _ReportRunner:
    def run(self, _task: object, submit: Callable[[object], object]) -> None:
        submit(ComprehensiveJudgmentSubmission(
            "没有形成风险假设，任务级风险较低。",
            (),
            "量化评估与定性研判一致。",
            "report_test",
        ))


def test_zero_hypothesis_completes_without_verification_agent(tmp_path: Path) -> None:
    prefetch_calls: list[str] = []
    state_database = tmp_path / "workflow.sqlite3"

    def prefetch(current_task: object) -> None:
        task_id = current_task.task_id
        prefetch_calls.append(task_id)
        SQLiteWorkflowStorage(state_database).save_quantitative_assessment(
            task_id,
            QuantitativeAssessmentView(
                report_type="年报",
                probability=0.2,
                threshold=0.5,
                prediction=0,
                top_features=(),
                benchmark_date="2022-04-30",
            ),
        )

    executor = AssessmentTaskExecutor(
        state_database=state_database,
        reports_directory=tmp_path / "reports",
        risk_hypothesis_runner=_ZeroHypothesisRunner(),
        report_generation_runner=_ReportRunner(),
        quantitative_assessment_prefetch=prefetch,
    )
    task = executor.create_task(
        company_code="000001.SZ",
        company_name="测试公司",
        risk_hypotheses=[],
        benchmark_year=2022,
    )

    completed = executor.run_to_completion(task.task_id)

    assert completed.workflow_phase is WorkflowPhase.COMPLETED
    assert completed.risk_hypotheses == ()
    assert completed.risk_points == ()
    assert prefetch_calls == [task.task_id]
    assert len(completed.quantitative_assessments) == 1
    assert completed.comprehensive_judgment is not None
    assert completed.comprehensive_judgment.quantitative_consistency == (
        "量化评估与定性研判一致。"
    )
    transitions = [
        (item.from_code, item.to_code)
        for item in completed.audit_records
        if item.event_type == "workflow_phase_changed"
    ]
    assert ("risk_hypothesis", "risk_verification") in transitions
    assert ("risk_verification", "report_generation") in transitions


class _InvalidHypothesisRunner:
    def run(self, _task: object, submit: Callable[[object], object]) -> None:
        submit(HypothesisSubmission(
            "HYP-INVALID",
            "错误粒度",
            "收入异常",
            HypothesisStatus.PENDING,
            "无效类型",
            "test",
        ))


def test_invalid_hypothesis_does_not_change_task_revision(tmp_path: Path) -> None:
    executor = AssessmentTaskExecutor(
        state_database=tmp_path / "workflow.sqlite3",
        reports_directory=tmp_path / "reports",
        risk_hypothesis_runner=_InvalidHypothesisRunner(),
    )
    task = executor.create_task(
        company_code="000001.SZ",
        company_name="测试公司",
        risk_hypotheses=[],
    )

    with pytest.raises(WorkflowStateError, match="一级标签"):
        executor.run_next(task.task_id)

    current = executor.get_task(task.task_id)
    assert current.revision == task.revision
    assert current.risk_hypotheses == ()


class _PrimaryVerificationRunner:
    def run(self, task: object, submit: Callable[[object], object]) -> None:
        hypothesis = task.risk_hypotheses[0]
        for name, risk_type in (("收入", "收入异常"), ("利润", "利润异常")):
            submit(RiskPointSubmission(
                hypothesis.hypothesis_id,
                None,
                RiskPointStatus.PROVISIONALLY_CONFIRMED,
                risk_type,
                "verification_test",
                _conclusion(name),
            ))
        submit(RiskHypothesisCompletion(hypothesis.hypothesis_id, "verification_test"))
        submit(RiskVerificationCompletion("verification_test"))


def test_primary_hypothesis_can_form_multiple_secondary_risk_points(
    tmp_path: Path,
) -> None:
    executor = AssessmentTaskExecutor(
        state_database=tmp_path / "workflow.sqlite3",
        reports_directory=tmp_path / "reports",
        risk_verification_runner=_PrimaryVerificationRunner(),
    )
    task = executor.create_task(
        company_code="000001.SZ",
        company_name="测试公司",
        risk_hypotheses=[
            RiskHypothesisInput(
                "HYP-FINANCE",
                "需核查财务方向",
                "财务舞弊风险",
            ),
        ],
    )

    verified = executor.run_next(task.task_id)

    assert len(verified.risk_points) == 2
    assert {item.risk_type for item in verified.risk_points} == {"收入异常", "利润异常"}
