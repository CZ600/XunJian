"""最终报告风险等级的确定性生成行为。"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from xunjianagent.workflow import (
    AssessmentTaskExecutor,
    AssessmentTaskView,
    ComprehensiveJudgmentSubmission,
    QuantitativeAssessmentView,
    RiskHypothesisDiscard,
    RiskHypothesisInput,
    RiskVerificationCommand,
    RiskVerificationCompletion,
    WorkflowPhase,
    WorkflowStateError,
)
from xunjianagent.workflow.script_report import render_report
from xunjianagent.workflow.storage import SQLiteWorkflowStorage
from xunjianagent.tools.report_submission import submit_comprehensive_judgment_tool
from tests.workflow_test_support import quantitative_assessment


class _DiscardRisk:
    def run(
        self,
        task: AssessmentTaskView,
        submit: Callable[[RiskVerificationCommand], AssessmentTaskView],
    ) -> None:
        submit(
            RiskHypothesisDiscard(
                hypothesis_id=task.risk_hypotheses[0].hypothesis_id,
                discard_reason="测试中未形成具体风险点。",
                actor="test_risk_agent",
            ),
        )
        submit(RiskVerificationCompletion("test_risk_agent"))


class _SubmitWithoutLevels:
    def run(
        self,
        _task: AssessmentTaskView,
        submit: Callable[[ComprehensiveJudgmentSubmission], AssessmentTaskView],
    ) -> None:
        submit(
            ComprehensiveJudgmentSubmission(
                reasoning="本轮研判基于目标公司 2024 年年度报告。",
                core_risk_point_ids=(),
                quantitative_consistency="量化评估与定性研判一致。",
                actor="test_report_agent",
            ),
        )


def test_report_stage_derives_and_renders_binary_levels(
    tmp_path: Path,
) -> None:
    database = tmp_path / "workflow.sqlite3"
    executor = AssessmentTaskExecutor(
        state_database=database,
        reports_directory=tmp_path / "reports",
        risk_verification_runner=_DiscardRisk(),
        report_generation_runner=_SubmitWithoutLevels(),
    )
    created = executor.create_task(
        company_code="000001.SZ",
        company_name="测试公司",
        risk_hypotheses=[RiskHypothesisInput("RISK-1", "待核查方向")],
        benchmark_report_type="年报",
        benchmark_year=2024,
    )
    SQLiteWorkflowStorage(database).save_quantitative_assessment(
        created.task_id,
        quantitative_assessment(probability=0.5, threshold=0.5, prediction=1),
    )

    report_entry = executor.run_next(created.task_id)
    assert report_entry.workflow_phase is WorkflowPhase.REPORT_GENERATION
    completed = executor.run_next(created.task_id)

    assert completed.comprehensive_judgment is not None
    assert completed.comprehensive_judgment.inquiry_likelihood.value == "high"
    assert completed.comprehensive_judgment.overall_risk_level.value == "high"
    html = render_report(completed)
    assert "模型风险等级" in html
    assert "被问询可能性" not in html
    assert "模型风险等级　高" in html
    assert "综合风险等级　高" in html


@pytest.mark.parametrize(
    ("probability", "threshold", "prediction", "expected_model", "expected_composite"),
    [
        (0.4, 0.5, 0, "low", "low"),
        (0.9, 0.5, 0, "low", "high"),
        (0.4, 0.5, 1, "high", "low"),
        (0.5, 0.5, 1, "high", "high"),
    ],
)
def test_report_levels_follow_model_prediction_and_fusion_threshold(
    tmp_path: Path,
    probability: float,
    threshold: float,
    prediction: int,
    expected_model: str,
    expected_composite: str,
) -> None:
    database = tmp_path / "workflow.sqlite3"
    executor = AssessmentTaskExecutor(
        state_database=database,
        reports_directory=tmp_path / "reports",
        risk_verification_runner=_DiscardRisk(),
        report_generation_runner=_SubmitWithoutLevels(),
    )
    created = executor.create_task(
        company_code="000001.SZ",
        company_name="测试公司",
        risk_hypotheses=[RiskHypothesisInput("RISK-1", "待核查方向")],
        benchmark_report_type="年报",
        benchmark_year=2024,
    )
    SQLiteWorkflowStorage(database).save_quantitative_assessment(
        created.task_id,
        quantitative_assessment(
            probability=probability,
            threshold=threshold,
            prediction=prediction,
        ),
    )

    executor.run_next(created.task_id)
    completed = executor.run_next(created.task_id)

    assert completed.comprehensive_judgment is not None
    assert completed.comprehensive_judgment.inquiry_likelihood.value == expected_model
    assert completed.comprehensive_judgment.overall_risk_level.value == expected_composite


def test_report_levels_use_the_matching_report_period_assessment(
    tmp_path: Path,
) -> None:
    database = tmp_path / "workflow.sqlite3"
    executor = AssessmentTaskExecutor(
        state_database=database,
        reports_directory=tmp_path / "reports",
        risk_verification_runner=_DiscardRisk(),
        report_generation_runner=_SubmitWithoutLevels(),
    )
    created = executor.create_task(
        company_code="000001.SZ",
        company_name="测试公司",
        risk_hypotheses=[RiskHypothesisInput("RISK-1", "待核查方向")],
        benchmark_report_type="年报",
        benchmark_year=2024,
    )
    storage = SQLiteWorkflowStorage(database)
    storage.save_quantitative_assessment(
        created.task_id,
        QuantitativeAssessmentView(
            report_type="一季报",
            probability=0.9,
            threshold=0.5,
            prediction=1,
            benchmark_date="2024-05-01",
            top_features=(),
        ),
    )
    storage.save_quantitative_assessment(
        created.task_id,
        quantitative_assessment(probability=0.4, threshold=0.5, prediction=0),
    )

    executor.run_next(created.task_id)
    completed = executor.run_next(created.task_id)

    assert completed.comprehensive_judgment is not None
    assert completed.comprehensive_judgment.inquiry_likelihood.value == "low"
    assert completed.comprehensive_judgment.overall_risk_level.value == "low"


def test_report_stage_rejects_missing_matching_quantitative_assessment(
    tmp_path: Path,
) -> None:
    database = tmp_path / "workflow.sqlite3"
    executor = AssessmentTaskExecutor(
        state_database=database,
        reports_directory=tmp_path / "reports",
        risk_verification_runner=_DiscardRisk(),
        report_generation_runner=_SubmitWithoutLevels(),
    )
    created = executor.create_task(
        company_code="000001.SZ",
        company_name="测试公司",
        risk_hypotheses=[RiskHypothesisInput("RISK-1", "待核查方向")],
        benchmark_report_type="年报",
        benchmark_year=2024,
    )

    executor.run_next(created.task_id)
    with pytest.raises(WorkflowStateError, match="量化评估"):
        executor.run_next(created.task_id)

    assert executor.get_task(created.task_id).comprehensive_judgment is None


@pytest.mark.parametrize(
    ("probability", "threshold", "prediction", "message"),
    [
        (1.1, 0.5, 1, "问询概率"),
        (0.5, -0.1, 1, "判定阈值"),
        (0.5, 0.5, 2, "预测值"),
    ],
)
def test_report_stage_rejects_invalid_quantitative_values(
    tmp_path: Path,
    probability: float,
    threshold: float,
    prediction: int,
    message: str,
) -> None:
    database = tmp_path / "workflow.sqlite3"
    executor = AssessmentTaskExecutor(
        state_database=database,
        reports_directory=tmp_path / "reports",
        risk_verification_runner=_DiscardRisk(),
        report_generation_runner=_SubmitWithoutLevels(),
    )
    created = executor.create_task(
        company_code="000001.SZ",
        company_name="测试公司",
        risk_hypotheses=[RiskHypothesisInput("RISK-1", "待核查方向")],
        benchmark_report_type="年报",
        benchmark_year=2024,
    )
    SQLiteWorkflowStorage(database).save_quantitative_assessment(
        created.task_id,
        quantitative_assessment(
            probability=probability,
            threshold=threshold,
            prediction=prediction,
        ),
    )

    executor.run_next(created.task_id)
    with pytest.raises(WorkflowStateError, match=message):
        executor.run_next(created.task_id)
    assert executor.get_task(created.task_id).comprehensive_judgment is None


def test_report_submission_tool_does_not_expose_risk_level_arguments() -> None:
    properties = submit_comprehensive_judgment_tool.input_schema["properties"]

    assert set(properties) == {
        "reasoning",
        "core_risk_point_ids",
        "quantitative_consistency",
    }


def test_saved_levels_are_not_recomputed_when_assessment_changes(
    tmp_path: Path,
) -> None:
    database = tmp_path / "workflow.sqlite3"
    executor = AssessmentTaskExecutor(
        state_database=database,
        reports_directory=tmp_path / "reports",
        risk_verification_runner=_DiscardRisk(),
        report_generation_runner=_SubmitWithoutLevels(),
    )
    created = executor.create_task(
        company_code="000001.SZ",
        company_name="测试公司",
        risk_hypotheses=[RiskHypothesisInput("RISK-1", "待核查方向")],
        benchmark_report_type="年报",
        benchmark_year=2024,
    )
    storage = SQLiteWorkflowStorage(database)
    storage.save_quantitative_assessment(
        created.task_id,
        quantitative_assessment(probability=0.4, threshold=0.5, prediction=0),
    )
    executor.run_next(created.task_id)
    executor.run_next(created.task_id)

    storage.save_quantitative_assessment(
        created.task_id,
        quantitative_assessment(probability=0.9, threshold=0.5, prediction=1),
    )
    reread = executor.get_task(created.task_id)
    html = render_report(reread)

    assert reread.comprehensive_judgment is not None
    assert reread.comprehensive_judgment.inquiry_likelihood.value == "low"
    assert reread.comprehensive_judgment.overall_risk_level.value == "low"
    assert "模型风险等级　低" in html
    assert "综合风险等级　低" in html
