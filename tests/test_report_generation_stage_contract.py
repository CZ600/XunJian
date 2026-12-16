"""报告生成阶段对外契约。"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from xunjianagent.workflow import (
    AssessmentTaskExecutor,
    AssessmentTaskView,
    ComprehensiveJudgmentSubmission,
    FactClaimDraft,
    RiskHypothesisCompletion,
    RiskHypothesisInput,
    RiskPointStatus,
    RiskPointReviewSubmission,
    RiskPointSubmission,
    RiskVerificationCommand,
    RiskVerificationCompletion,
    VerificationConclusionDraft,
    WorkflowPhase,
)
from xunjianagent.workflow.storage import SQLiteWorkflowStorage
from tests.workflow_test_support import (
    historical_case,
    quantitative_assessment,
    source_citation,
    supported_review,
)


class _ConfirmRisk:
    def run(
        self,
        task: AssessmentTaskView,
        submit: Callable[[RiskVerificationCommand], AssessmentTaskView],
    ) -> None:
        hypothesis = task.risk_hypotheses[0]
        submit(
            RiskPointSubmission(
                hypothesis_id=hypothesis.hypothesis_id,
                risk_point_id=None,
                target_status=RiskPointStatus.PROVISIONALLY_CONFIRMED,
                risk_type=None,
                actor="test_risk_agent",
                conclusion=VerificationConclusionDraft(
                    overview="收入确认依据不足",
                    conclusion="公司材料支持该风险点。",
                    claims=(FactClaimDraft("CLAIM-1", "存在已核验风险事实。"),),
                    citations=(source_citation("CLAIM-1"),),
                ),
            ),
        )
        submit(RiskHypothesisCompletion(hypothesis.hypothesis_id, "test_risk_agent"))
        submit(RiskVerificationCompletion("test_risk_agent"))


class _AcceptRisk:
    def run(
        self,
        task: AssessmentTaskView,
        submit: Callable[[RiskPointReviewSubmission], AssessmentTaskView],
    ) -> None:
        risk = task.risk_points[0]
        submit(
            RiskPointReviewSubmission(
                risk_point_id=risk.risk_point_id,
                expected_status=RiskPointStatus.PROVISIONALLY_CONFIRMED,
                target_status=RiskPointStatus.ACCEPTED,
                reason="独立复核后采信。",
                actor="test_evidence_agent",
                fact_claim_reviews=(supported_review("CLAIM-1"),),
                historical_cases=(historical_case(),),
            ),
        )


class _SubmitJudgment:
    calls = 0

    def run(
        self,
        task: AssessmentTaskView,
        submit: Callable[[ComprehensiveJudgmentSubmission], AssessmentTaskView],
    ) -> None:
        self.calls += 1
        submit(
            ComprehensiveJudgmentSubmission(
                reasoning="已采信风险事实成立，但影响范围有限。",
                core_risk_point_ids=(task.risk_points[0].risk_point_id,),
                quantitative_consistency="量化评估与定性研判一致。",
                actor="test_report_generation_agent",
            ),
        )


def test_report_stage_commits_judgment_without_generating_html(
    tmp_path: Path,
) -> None:
    report_agent = _SubmitJudgment()
    executor = AssessmentTaskExecutor(
        state_database=tmp_path / "workflow.sqlite3",
        reports_directory=tmp_path / "reports",
        risk_verification_runner=_ConfirmRisk(),
        evidence_tracing_runner=_AcceptRisk(),
        report_generation_runner=report_agent,
    )
    created = executor.create_task(
        company_code="000001.SZ",
        company_name="测试公司",
        risk_hypotheses=[RiskHypothesisInput("RISK-1", "收入确认依据不足")],
        benchmark_report_type="年报",
        benchmark_year=2024,
    )
    SQLiteWorkflowStorage(tmp_path / "workflow.sqlite3").save_quantitative_assessment(
        created.task_id,
        quantitative_assessment(),
    )
    executor.run_next(created.task_id)
    report_entry = executor.run_next(created.task_id)
    assert report_entry.workflow_phase is WorkflowPhase.REPORT_GENERATION

    completed = executor.run_until_phase_exit(
        created.task_id,
        WorkflowPhase.REPORT_GENERATION,
    )

    assert completed.workflow_phase is WorkflowPhase.COMPLETED
    assert completed.revision == report_entry.revision + 1
    assert report_agent.calls == 1
    assert completed.comprehensive_judgment is not None
    assert completed.comprehensive_judgment.core_risk_point_ids == (
        completed.risk_points[0].risk_point_id,
    )
    assert completed.report_path is None
    assert not (tmp_path / "reports").exists()
    assert [
        record.event_type
        for record in completed.audit_records
        if record.event_type == "comprehensive_judgment_submitted"
    ] == ["comprehensive_judgment_submitted"]


def test_submitted_judgment_allows_completion_without_html_projection(
    tmp_path: Path,
) -> None:
    report_agent = _SubmitJudgment()
    database = tmp_path / "workflow.sqlite3"
    reports = tmp_path / "reports"
    executor = AssessmentTaskExecutor(
        state_database=database,
        reports_directory=reports,
        risk_verification_runner=_ConfirmRisk(),
        evidence_tracing_runner=_AcceptRisk(),
        report_generation_runner=report_agent,
    )
    created = executor.create_task(
        company_code="000001.SZ",
        company_name="测试公司",
        risk_hypotheses=[RiskHypothesisInput("RISK-1", "收入确认依据不足")],
        benchmark_report_type="年报",
        benchmark_year=2024,
    )
    SQLiteWorkflowStorage(database).save_quantitative_assessment(
        created.task_id,
        quantitative_assessment(),
    )
    executor.run_next(created.task_id)
    entry = executor.run_next(created.task_id)

    completed = executor.run_next(created.task_id)

    assert completed.workflow_phase is WorkflowPhase.COMPLETED
    assert completed.revision == entry.revision + 1
    assert completed.comprehensive_judgment is not None
    assert report_agent.calls == 1
    assert not reports.exists()

    recovered_executor = AssessmentTaskExecutor(
        state_database=database,
        reports_directory=reports,
    )
    recovered = recovered_executor.run_next(created.task_id)

    assert recovered.workflow_phase is WorkflowPhase.COMPLETED
    assert recovered.revision == completed.revision

    RiskPointSubmission,
    RiskVerificationCommand,
    RiskVerificationCompletion,
