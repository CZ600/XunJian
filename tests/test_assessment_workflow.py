from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from xunjianagent.risk_hypothesis.prompts import workflow_message
from xunjianagent.workflow import (
    AgentRetryExhausted,
    AssessmentTaskExecutor,
    AssessmentTaskView,
    ComprehensiveJudgmentSubmission,
    FactClaimDraft,
    HypothesisStatus,
    HypothesisSubmission,
    QuantitativeAssessmentView,
    QuantitativeFeatureContributionView,
    ReportOutcome,
    RiskHypothesisCompletion,
    RiskHypothesisDiscard,
    RiskHypothesisPhaseCompletion,
    RiskPointSubmission,
    RiskVerificationCompletion,
    RiskPointReviewSubmission,
    RiskPointStatus,
    RiskPointView,
    StageOutcome,
    RiskHypothesisInput,
    VerificationConclusionDraft,
    WorkflowPhase,
    WorkflowStateError,
)
from xunjianagent.runtime_observation import RuntimeObservation
from xunjianagent.workflow.storage import SQLiteWorkflowStorage
from tests.workflow_test_support import (
    historical_case,
    quantitative_assessment,
    source_citation,
    supported_review,
)


def test_quantitative_assessment_is_persisted_with_task_state(
    tmp_path: Path,
) -> None:
    storage = SQLiteWorkflowStorage(tmp_path / "workflow.sqlite3")
    task = storage.create_task(
        company_code="000038.SZ",
        company_name="深圳大通实业股份有限公司",
        risk_hypotheses=[RiskHypothesisInput("RISK-LGBM-001", "量化评估持久化测试。")],
    )
    assessment = QuantitativeAssessmentView(
        report_type="年报",
        probability=0.526207,
        threshold=0.239282,
        prediction=1,
        top_features=(
            QuantitativeFeatureContributionView(
                rank=1,
                feature="hist_recency_weighted",
                gain=1.0,
                split=66.0,
                cn_name="近期问询加权强度",
                meaning="近期被问询的加权强度。",
            ),
        ),
    )

    storage.save_quantitative_assessment(task.task_id, assessment)
    loaded = storage.get_task(task.task_id)

    assert loaded.quantitative_assessments == (assessment,)


def test_create_task_persists_benchmark_report_period(tmp_path: Path) -> None:
    """创建任务时固化的基准报告期（报告类型 + 披露年）持久化并读回。"""
    storage = SQLiteWorkflowStorage(tmp_path / "workflow.sqlite3")
    task = storage.create_task(
        company_code="002399.SZ",
        company_name="海普瑞",
        risk_hypotheses=[],
        benchmark_report_type="年报",
        benchmark_year=2024,
    )

    loaded = storage.get_task(task.task_id)
    assert loaded.benchmark_report_type == "年报"
    assert loaded.benchmark_year == 2024


def test_legacy_task_without_benchmark_stays_none_at_storage(
    tmp_path: Path,
) -> None:
    """旧任务（升级前创建、无基准列值）在存储层保持 None，由执行层回填。"""
    storage = SQLiteWorkflowStorage(tmp_path / "workflow.sqlite3")
    task = storage.create_task(
        company_code="002399.SZ",
        company_name="海普瑞",
        risk_hypotheses=[],
        benchmark_year=None,
    )
    assert storage.get_task(task.task_id).benchmark_year is None


def test_executor_resolves_benchmark_on_create_and_backfills_on_read(
    tmp_path: Path,
) -> None:
    """执行层：创建时经解析器固化基准；存量无基准任务读取时惰性回填。

    回填只发生在返回视图，不写库：再次用存储层直读仍是 None。
    """
    database = tmp_path / "workflow.sqlite3"
    storage = SQLiteWorkflowStorage(database)
    # 模拟旧任务：存储层直接创建，未固化基准
    legacy = storage.create_task(
        company_code="002399.SZ",
        company_name="海普瑞",
        risk_hypotheses=[],
        benchmark_year=None,
    )
    assert legacy.benchmark_year is None

    def resolver(company_code: str, report_type: str) -> int | None:
        assert company_code == "002399.SZ"
        assert report_type == "年报"
        return 2024

    executor = AssessmentTaskExecutor(
        state_database=database,
        reports_directory=tmp_path / "reports",
        benchmark_resolver=resolver,
    )
    backfilled = executor.get_task(legacy.task_id)
    assert backfilled.benchmark_year == 2024
    # 不写库：存储层直读仍为 None
    assert storage.get_task(legacy.task_id).benchmark_year is None

    # 新建任务：创建时即固化
    created = executor.create_task(
        company_code="002399.SZ",
        company_name="海普瑞",
        risk_hypotheses=[],
    )
    assert created.benchmark_year == 2024


def test_executor_releases_state_database_after_public_calls(
    tmp_path: Path,
) -> None:
    state_database = tmp_path / "workflow.sqlite3"
    moved_database = tmp_path / "moved-workflow.sqlite3"
    executor = AssessmentTaskExecutor(
        state_database=state_database,
        reports_directory=tmp_path / "reports",
    )
    executor.create_task(
        company_code="000038.SZ",
        company_name="深圳大通实业股份有限公司",
        risk_hypotheses=[RiskHypothesisInput("RISK-HANDLE-001", "连接释放测试。")],
    )

    state_database.replace(moved_database)

    assert moved_database.is_file()


class _NarrationOnlyBehavior:
    def run(self, task: AssessmentTaskView, submit: Callable[..., object]) -> None:
        del task, submit


class _StaleSubmissionBehavior(_NarrationOnlyBehavior):
    def run(self, task: AssessmentTaskView, submit: Callable[..., object]) -> None:
        del task
        submit(
            RiskHypothesisDiscard(
                hypothesis_id="OTHER-TASK-HYPOTHESIS",
                discard_reason="不应落库的原因",
                actor="deterministic_test_agent",
            ),
        )


class _BatchRiskVerificationRunner:
    def __init__(self) -> None:
        self.run_count = 0
        self.visible_risk_ids: list[str] = []

    def run(
        self,
        task: AssessmentTaskView,
        submit: Callable[[object], AssessmentTaskView],
    ) -> None:
        self.run_count += 1
        self.visible_risk_ids = [
            item.hypothesis_id for item in task.risk_hypotheses
            if item.status == "pending"
        ]
        for hypothesis_id in self.visible_risk_ids:
            submit(
                RiskHypothesisDiscard(
                    hypothesis_id=hypothesis_id,
                    discard_reason=f"{hypothesis_id} 的受控测试丢弃。",
                    actor="batch_risk_verification_test_agent",
                ),
            )
        submit(RiskVerificationCompletion("batch_risk_verification_test_agent"))


class _OneRiskPerRunRunner:
    def __init__(self) -> None:
        self.visible_risk_ids_by_run: list[list[str]] = []

    def run(
        self,
        task: AssessmentTaskView,
        submit: Callable[[object], AssessmentTaskView],
    ) -> None:
        pending = [
            item for item in task.risk_hypotheses if item.status == "pending"
        ]
        self.visible_risk_ids_by_run.append(
            [item.hypothesis_id for item in pending],
        )
        hypothesis = pending[0]
        submit(
            RiskHypothesisDiscard(
                hypothesis_id=hypothesis.hypothesis_id,
                discard_reason="本次执行只处理一项，以验证再次调度。",
                actor="one_risk_per_run_test_agent",
            ),
        )


class _EvidenceTracingRunner:
    def run(
        self,
        task: AssessmentTaskView,
        submit: Callable[[RiskPointReviewSubmission], AssessmentTaskView],
    ) -> None:
        risk = next(
            item
            for item in task.risk_points
            if item.status == RiskPointStatus.PROVISIONALLY_CONFIRMED
        )
        submit(
            RiskPointReviewSubmission(
                risk_point_id=risk.risk_point_id,
                expected_status=RiskPointStatus.PROVISIONALLY_CONFIRMED,
                target_status=RiskPointStatus.ACCEPTED,
                reason="独立复核已确认当前结论的事实与推理链。",
                actor="evidence_tracing_test_agent",
                fact_claim_reviews=tuple(
                    supported_review(claim.claim_id)
                    for claim in risk.conclusions[-1].claims
                ),
                historical_cases=(historical_case(),),
            ),
        )


class _InitialConfirmingRunner:
    def run(
        self,
        task: AssessmentTaskView,
        submit: Callable[[object], AssessmentTaskView],
    ) -> None:
        pending = next(
            (item for item in task.risk_hypotheses if item.status == "pending"),
            None,
        )
        risk = next(
            (item for item in task.risk_points if item.status == RiskPointStatus.RETURNED),
            None,
        )
        identity = pending.hypothesis_id if pending is not None else risk.risk_point_id
        submit(
            RiskPointSubmission(
                hypothesis_id=pending.hypothesis_id if pending is not None else None,
                risk_point_id=risk.risk_point_id if risk is not None else None,
                target_status=RiskPointStatus.PROVISIONALLY_CONFIRMED,
                risk_type=None,
                actor="risk_verification_test_agent",
                conclusion=VerificationConclusionDraft(
                    overview="公司材料呈现需复核风险",
                    conclusion="公司材料支持当前风险需要进一步复核。",
                    claims=(
                        FactClaimDraft(
                            claim_id=f"{identity}-CLAIM",
                            statement="公司材料呈现需要进一步复核的事实。",
                        ),
                    ),
                    citations=(source_citation(f"{identity}-CLAIM"),),
                ),
            ),
        )
        if pending is not None:
            submit(RiskHypothesisCompletion(pending.hypothesis_id, "risk_verification_test_agent"))
        submit(RiskVerificationCompletion("risk_verification_test_agent"))


class _ReportGenerationRunner:
    def run(self, task: AssessmentTaskView, submit: Callable[..., object]) -> None:
        assert all(
            risk.status in {RiskPointStatus.ACCEPTED, RiskPointStatus.DISCARDED}
            for risk in task.risk_points
        )
        submit(
            ComprehensiveJudgmentSubmission(
                reasoning="测试综合研判。",
                core_risk_point_ids=(),
                quantitative_consistency="量化评估与定性研判一致。",
                actor="report_generation_test_agent",
            ),
        )


def test_dedicated_evidence_and_report_runners_advance_converged_task(
    tmp_path: Path,
) -> None:
    executor = AssessmentTaskExecutor(
        state_database=tmp_path / "workflow.sqlite3",
        reports_directory=tmp_path / "reports",
        risk_verification_runner=_InitialConfirmingRunner(),
        evidence_tracing_runner=_EvidenceTracingRunner(),
        report_generation_runner=_ReportGenerationRunner(),
    )
    created = executor.create_task(
        company_code="000038.SZ",
        company_name="深圳大通实业股份有限公司",
        risk_hypotheses=[
            RiskHypothesisInput(
                "RISK-RUNNER-001",
                "验证独立证据溯源与报告运行器接缝。",
            ),
        ],
        benchmark_report_type="年报",
        benchmark_year=2024,
    )
    SQLiteWorkflowStorage(tmp_path / "workflow.sqlite3").save_quantitative_assessment(
        created.task_id,
        quantitative_assessment(),
    )

    completed = executor.run_to_completion(created.task_id)

    assert completed.workflow_phase == "completed"
    assert completed.risk_points[0].status == "accepted"
    assert completed.comprehensive_judgment is not None
    assert not (tmp_path / "reports").exists()


class _ReturnOnceEvidenceRunner:
    def run(
        self,
        task: AssessmentTaskView,
        submit: Callable[[RiskPointReviewSubmission], AssessmentTaskView],
    ) -> None:
        risk = next(
            item
            for item in task.risk_points
            if item.status == RiskPointStatus.PROVISIONALLY_CONFIRMED
        )
        submit(
            RiskPointReviewSubmission(
                risk_point_id=risk.risk_point_id,
                expected_status=RiskPointStatus.PROVISIONALLY_CONFIRMED,
                target_status=(
                    RiskPointStatus.RETURNED
                    if len(risk.conclusions) == 1
                    else RiskPointStatus.ACCEPTED
                ),
                reason=(
                    "首版推理链需要收窄。"
                    if len(risk.conclusions) == 1
                    else "第二版已经修正首版推理跳跃。"
                ),
                actor="evidence_tracing_test_agent",
                fact_claim_reviews=tuple(
                    supported_review(claim.claim_id)
                    for claim in risk.conclusions[-1].claims
                ),
                historical_cases=(historical_case(),),
            ),
        )


def test_returned_evidence_reenters_verification_and_appends_conclusion_version(
    tmp_path: Path,
) -> None:
    executor = AssessmentTaskExecutor(
        state_database=tmp_path / "workflow.sqlite3",
        reports_directory=tmp_path / "reports",
        risk_verification_runner=_InitialConfirmingRunner(),
        evidence_tracing_runner=_ReturnOnceEvidenceRunner(),
        report_generation_runner=_ReportGenerationRunner(),
    )
    created = executor.create_task(
        company_code="000038.SZ",
        company_name="深圳大通实业股份有限公司",
        risk_hypotheses=[
            RiskHypothesisInput(
                "RISK-RETURN-001",
                "首版结论需要打回并由下一轮修正。",
            ),
        ],
        benchmark_report_type="年报",
        benchmark_year=2024,
    )
    SQLiteWorkflowStorage(tmp_path / "workflow.sqlite3").save_quantitative_assessment(
        created.task_id,
        quantitative_assessment(),
    )

    completed = executor.run_to_completion(created.task_id)

    point = completed.risk_points[0]
    assert point.status == "accepted"
    assert [item.version for item in point.conclusions] == [1, 2]
    assert [
        record.to_code
        for record in completed.audit_records
        if record.object_id == point.risk_point_id
        and record.event_type == "risk_point_state_changed"
    ] == [
        "provisionally_confirmed",
        "returned",
        "provisionally_confirmed",
        "accepted",
    ]


def test_pending_risks_schedule_the_main_agent_again(
    tmp_path: Path,
) -> None:
    runner = _OneRiskPerRunRunner()
    executor = AssessmentTaskExecutor(
        state_database=tmp_path / "workflow.sqlite3",
        reports_directory=tmp_path / "reports",
        risk_verification_runner=runner,
        report_generation_runner=_ReportGenerationRunner(),
    )
    created = executor.create_task(
        company_code="000038.SZ",
        company_name="深圳大通实业股份有限公司",
        risk_hypotheses=[
            RiskHypothesisInput("RISK-RESCHEDULE-001", "第一项风险。"),
            RiskHypothesisInput("RISK-RESCHEDULE-002", "第二项风险。"),
        ],
        benchmark_report_type="年报",
        benchmark_year=2024,
    )
    SQLiteWorkflowStorage(tmp_path / "workflow.sqlite3").save_quantitative_assessment(
        created.task_id,
        quantitative_assessment(),
    )

    after_first_run = executor.run_next(created.task_id)
    after_second_run = executor.run_next(created.task_id)
    advanced_without_agent = executor.run_next(created.task_id)

    # Agent 级重试在同一次阶段执行内处理剩余对象，阶段随后直接进入报告生成。
    assert after_first_run.workflow_phase == "report_generation"
    assert after_first_run.revision == 3
    assert after_second_run.workflow_phase == "completed"
    assert advanced_without_agent.workflow_phase == "completed"
    assert advanced_without_agent.revision == 4
    assert runner.visible_risk_ids_by_run == [
        ["RISK-RESCHEDULE-001", "RISK-RESCHEDULE-002"],
        ["RISK-RESCHEDULE-002"],
    ]

    completed = executor.run_to_completion(created.task_id)
    assert completed.workflow_phase == "completed"
    assert completed.comprehensive_judgment is not None
    assert not (tmp_path / "reports").exists()


def test_run_until_phase_exit_stops_before_running_the_next_phase(
    tmp_path: Path,
) -> None:
    runner = _OneRiskPerRunRunner()
    executor = AssessmentTaskExecutor(
        state_database=tmp_path / "workflow.sqlite3",
        reports_directory=tmp_path / "reports",
        risk_verification_runner=runner,
        report_generation_runner=_ReportGenerationRunner(),
    )
    created = executor.create_task(
        company_code="000038.SZ",
        company_name="深圳大通实业股份有限公司",
        risk_hypotheses=[
            RiskHypothesisInput("RISK-BOUNDARY-001", "第一项风险。"),
            RiskHypothesisInput("RISK-BOUNDARY-002", "第二项风险。"),
        ],
    )

    stopped = executor.run_until_phase_exit(
        created.task_id,
        WorkflowPhase.RISK_VERIFICATION,
    )

    assert stopped.workflow_phase == WorkflowPhase.REPORT_GENERATION
    assert stopped.report_path is None
    assert len(runner.visible_risk_ids_by_run) == 2


def test_run_until_phase_exit_stops_when_evidence_returns_to_verification(
    tmp_path: Path,
) -> None:
    executor = AssessmentTaskExecutor(
        state_database=tmp_path / "workflow.sqlite3",
        reports_directory=tmp_path / "reports",
        risk_verification_runner=_InitialConfirmingRunner(),
        evidence_tracing_runner=_ReturnOnceEvidenceRunner(),
        report_generation_runner=_ReportGenerationRunner(),
    )
    created = executor.create_task(
        company_code="000038.SZ",
        company_name="深圳大通实业股份有限公司",
        risk_hypotheses=[RiskHypothesisInput("RISK-RETURN-BOUNDARY", "需要独立复核。")],
    )
    evidence_task = executor.run_until_phase_exit(
        created.task_id,
        WorkflowPhase.RISK_VERIFICATION,
    )

    stopped = executor.run_until_phase_exit(
        evidence_task.task_id,
        WorkflowPhase.EVIDENCE_TRACING,
    )

    assert stopped.workflow_phase == WorkflowPhase.RISK_VERIFICATION
    assert stopped.risk_points[0].status == RiskPointStatus.RETURNED


def test_workflow_emits_structured_operational_events(
    tmp_path: Path,
) -> None:
    observations: list[RuntimeObservation] = []
    executor = AssessmentTaskExecutor(
        state_database=tmp_path / "workflow.sqlite3",
        reports_directory=tmp_path / "reports",
        risk_verification_runner=_BatchRiskVerificationRunner(),
        report_generation_runner=_ReportGenerationRunner(),
        observe=observations.append,
    )
    created = executor.create_task(
        company_code="000038.SZ",
        company_name="深圳大通实业股份有限公司",
        risk_hypotheses=[RiskHypothesisInput("RISK-EVENT-001", "事件契约测试。")],
    )

    executor.run_until_phase_exit(
        created.task_id,
        WorkflowPhase.RISK_VERIFICATION,
    )

    by_name = {event.name: event for event in observations}
    started = by_name["workflow_stage_started"]
    assert started.details["task_id"] == created.task_id
    assert started.details["phase"] == "risk_verification"
    assert started.details["phase_attempt"] == 1
    assert started.details["stage_run_id"]
    finished = by_name["workflow_stage_finished"]
    assert finished.details["stage_run_id"] == started.details["stage_run_id"]
    assert finished.details["phase"] == "risk_verification"
    assert finished.details["status"] == "completed"
    assert finished.details["duration_seconds"] >= 0
    execution_changes = [
        event.details["to"]
        for event in observations
        if event.name == "execution_condition_changed"
    ]
    assert execution_changes == ["running", "ready"]
    assert by_name["risk_point_state_changed"].details == {
        "task_id": created.task_id,
        "revision": 2,
        "command": "RiskVerificationCompletion",
    }
    assert by_name["workflow_phase_changed"].details["from"] == (
        "risk_verification"
    )
    assert by_name["workflow_phase_changed"].details["to"] == (
        "report_generation"
    )


def test_workflow_emits_structured_exception_event(
    tmp_path: Path,
) -> None:
    observations: list[RuntimeObservation] = []

    class _FailingRunner:
        def run(self, *_args: object) -> None:
            raise RuntimeError("受控失败")

    executor = AssessmentTaskExecutor(
        state_database=tmp_path / "workflow.sqlite3",
        reports_directory=tmp_path / "reports",
        risk_verification_runner=_FailingRunner(),
        observe=observations.append,
    )
    created = executor.create_task(
        company_code="000038.SZ",
        company_name="深圳大通实业股份有限公司",
        risk_hypotheses=[RiskHypothesisInput("RISK-FAIL-001", "异常事件测试。")],
    )

    with pytest.raises(AgentRetryExhausted, match="连续 3 次执行"):
        executor.run_next(created.task_id)

    failed = next(
        event for event in observations
        if event.name == "workflow_stage_failed"
    )
    assert failed.details["task_id"] == created.task_id
    assert failed.details["phase"] == "risk_verification"
    assert failed.details["error_type"] == "AgentRetryExhausted"
    assert "连续 3 次执行" in failed.details["error_message"]
    execution_changes = [
        event.details["to"]
        for event in observations
        if event.name == "execution_condition_changed"
    ]
    assert execution_changes == ["running", "retryable_failure"]
    finished = next(
        event for event in observations
        if event.name == "workflow_stage_finished"
    )
    assert finished.details["status"] == "failed"
    assert finished.details["error_type"] == "AgentRetryExhausted"


def test_workflow_emits_events_for_preflight_and_idle_failures(
    tmp_path: Path,
) -> None:
    preflight_events: list[RuntimeObservation] = []
    missing_runner_executor = AssessmentTaskExecutor(
        state_database=tmp_path / "missing-runner.sqlite3",
        reports_directory=tmp_path / "reports",
        observe=preflight_events.append,
    )
    missing_runner_task = missing_runner_executor.create_task(
        company_code="000038.SZ",
        company_name="深圳大通实业股份有限公司",
        risk_hypotheses=[RiskHypothesisInput("RISK-PREFLIGHT", "前置校验失败。")],
    )

    with pytest.raises(WorkflowStateError, match="缺少风险验证阶段行为"):
        missing_runner_executor.run_next(missing_runner_task.task_id)

    assert preflight_events[-1].name == "workflow_stage_failed"
    assert preflight_events[-1].details["phase"] == "risk_verification"

    class _IdleRunner:
        def run(self, *_args: object) -> None:
            return

    idle_events: list[RuntimeObservation] = []
    idle_executor = AssessmentTaskExecutor(
        state_database=tmp_path / "idle.sqlite3",
        reports_directory=tmp_path / "reports",
        risk_verification_runner=_IdleRunner(),
        observe=idle_events.append,
    )
    idle_task = idle_executor.create_task(
        company_code="000038.SZ",
        company_name="深圳大通实业股份有限公司",
        risk_hypotheses=[RiskHypothesisInput("RISK-IDLE", "连续空转失败。")],
    )

    with pytest.raises(AgentRetryExhausted, match="连续 3 次执行"):
        idle_executor.run_to_completion(idle_task.task_id)

    idle_failure = next(
        event for event in reversed(idle_events)
        if event.name == "workflow_stage_failed"
    )
    assert idle_failure.details["phase"] == "risk_verification"
    assert idle_failure.details["error_type"] == "AgentRetryExhausted"
    starts = [
        event for event in idle_events
        if event.name == "workflow_stage_started"
    ]
    finishes = [
        event for event in idle_events
        if event.name == "workflow_stage_finished"
    ]
    assert [event.details["phase_attempt"] for event in starts] == [1]
    assert [event.details["stage_run_id"] for event in finishes] == [
        event.details["stage_run_id"] for event in starts
    ]
    assert [
        event.name
        for event in idle_events
        if event.name.startswith("agent_retry_")
    ] == [
        "agent_retry_scheduled",
        "agent_retry_scheduled",
        "agent_retry_exhausted",
    ]


def test_one_risk_verification_run_can_submit_multiple_visible_risks(
    tmp_path: Path,
) -> None:
    runner = _BatchRiskVerificationRunner()
    executor = AssessmentTaskExecutor(
        state_database=tmp_path / "workflow.sqlite3",
        reports_directory=tmp_path / "reports",
        risk_verification_runner=runner,
        report_generation_runner=_ReportGenerationRunner(),
    )
    created = executor.create_task(
        company_code="000038.SZ",
        company_name="深圳大通实业股份有限公司",
        risk_hypotheses=[
            RiskHypothesisInput(
                hypothesis_id="RISK-BATCH-001",
                description="第一项等待同一次主 Agent 执行处理的风险。",
            ),
            RiskHypothesisInput(
                hypothesis_id="RISK-BATCH-002",
                description="第二项等待同一次主 Agent 执行处理的风险。",
            ),
        ],
        benchmark_report_type="年报",
        benchmark_year=2024,
    )
    SQLiteWorkflowStorage(tmp_path / "workflow.sqlite3").save_quantitative_assessment(
        created.task_id,
        quantitative_assessment(),
    )

    after_run = executor.run_next(created.task_id)

    assert runner.run_count == 1
    assert runner.visible_risk_ids == ["RISK-BATCH-001", "RISK-BATCH-002"]
    assert after_run.revision == 3
    # 全部风险在验证阶段被丢弃后已收敛，不应再进入证据溯源，
    # 而是直接推进到报告生成阶段。
    assert after_run.workflow_phase == "report_generation"
    assert [item.status for item in after_run.risk_hypotheses] == [
        "discarded",
        "discarded",
    ]

    completed = executor.run_to_completion(created.task_id)
    assert completed.workflow_phase == "completed"
    assert completed.comprehensive_judgment is not None
    assert not (tmp_path / "reports").exists()


def _create_controlled_task(
    tmp_path: Path,
    stage_behavior: _NarrationOnlyBehavior,
) -> tuple[AssessmentTaskExecutor, AssessmentTaskView]:
    executor = AssessmentTaskExecutor(
        state_database=tmp_path / "workflow.sqlite3",
        reports_directory=tmp_path / "reports",
        risk_verification_runner=stage_behavior,
    )
    task = executor.create_task(
        company_code="000038.SZ",
        company_name="深圳大通实业股份有限公司",
        risk_hypotheses=[
            RiskHypothesisInput(
                hypothesis_id="RISK-CONTROLLED-001",
                description="用于验证受控提交边界的静态风险。",
            ),
        ],
    )
    return executor, task


def test_natural_language_outcome_cannot_advance_business_state(
    tmp_path: Path,
) -> None:
    executor, created = _create_controlled_task(
        tmp_path,
        _NarrationOnlyBehavior(),
    )

    with pytest.raises(AgentRetryExhausted):
        executor.run_next(created.task_id)
    after_narration = executor.get_task(created.task_id)

    assert after_narration.workflow_phase == "risk_verification"
    assert after_narration.execution_condition == "retryable_failure"
    assert after_narration.revision == 0
    assert after_narration.risk_hypotheses[0].status == "pending"
    assert [
        record
        for record in after_narration.audit_records
        if record.event_type != "execution_condition_changed"
    ] == list(created.audit_records)
    assert [
        (record.from_code, record.to_code)
        for record in after_narration.audit_records
        if record.event_type == "execution_condition_changed"
    ] == [("ready", "running"), ("running", "retryable_failure")]


def test_rejected_submission_keeps_business_write_and_audit_atomic(
    tmp_path: Path,
) -> None:
    executor, created = _create_controlled_task(
        tmp_path,
        _StaleSubmissionBehavior(),
    )

    with pytest.raises(WorkflowStateError, match="不可处理该风险假设"):
        executor.run_next(created.task_id)

    after_failure = executor.get_task(created.task_id)
    assert after_failure.workflow_phase == "risk_verification"
    assert after_failure.execution_condition == "retryable_failure"
    assert after_failure.revision == 0
    assert after_failure.risk_hypotheses[0].status == "pending"
    assert [
        record
        for record in after_failure.audit_records
        if record.event_type != "execution_condition_changed"
    ] == list(created.audit_records)
    assert [
        (record.from_code, record.to_code)
        for record in after_failure.audit_records
        if record.event_type == "execution_condition_changed"
    ] == [
        ("ready", "running"),
        ("running", "retryable_failure"),
    ]


class _HypothesisOnlyRunner:
    """只提交一条假设、不收口的假设阶段 runner（模拟会话中断现场）。"""

    def run(self, _task: AssessmentTaskView, submit: Callable) -> None:
        submit(
            HypothesisSubmission(
                hypothesis_id="HYP-RECOVER-001",
                description="需核查收入确认方向。",
                risk_type="财务舞弊风险",
                expected_status=HypothesisStatus.PENDING,
                reason="宏观资料存在异常变动。",
                actor="live_risk_hypothesis_agent",
            ),
        )


def _hypothesis_executor(tmp_path: Path, runner: object) -> AssessmentTaskExecutor:
    return AssessmentTaskExecutor(
        state_database=tmp_path / "workflow.sqlite3",
        reports_directory=tmp_path / "reports",
        risk_hypothesis_runner=runner,
    )


def test_hypothesis_submission_alone_does_not_advance_phase(
    tmp_path: Path,
) -> None:
    executor = _hypothesis_executor(tmp_path, _HypothesisOnlyRunner())
    created = executor.create_task(
        company_code="000038.SZ",
        company_name="深圳大通实业股份有限公司",
        risk_hypotheses=[],
    )

    with pytest.raises(AgentRetryExhausted):
        executor.run_next(created.task_id)
    updated = executor.get_task(created.task_id)

    assert updated.workflow_phase == "risk_hypothesis"
    assert [
        item.hypothesis_id for item in updated.risk_hypotheses
    ] == ["HYP-RECOVER-001"]
    assert not [
        record
        for record in updated.audit_records
        if record.event_type == "workflow_phase_changed"
    ]
    assert updated.execution_condition == "retryable_failure"


def test_hypothesis_phase_completion_allows_zero_hypothesis(
    tmp_path: Path,
) -> None:
    class _EmptyCompleteRunner:
        def run(self, _task: AssessmentTaskView, submit: Callable) -> None:
            submit(
                RiskHypothesisPhaseCompletion(
                    actor="live_risk_hypothesis_agent",
                ),
            )

    executor = _hypothesis_executor(tmp_path, _EmptyCompleteRunner())
    created = executor.create_task(
        company_code="000038.SZ",
        company_name="深圳大通实业股份有限公司",
        risk_hypotheses=[],
    )

    updated = executor.run_next(created.task_id)
    assert updated.workflow_phase == "risk_verification"
    assert updated.risk_hypotheses == ()


def test_hypothesis_phase_completion_advances_to_verification(
    tmp_path: Path,
) -> None:
    class _SubmitAndCompleteRunner:
        def run(self, _task: AssessmentTaskView, submit: Callable) -> None:
            submit(
                HypothesisSubmission(
                    hypothesis_id="HYP-CLOSE-001",
                    description="需核查收入确认方向。",
                    risk_type="财务舞弊风险",
                    expected_status=HypothesisStatus.PENDING,
                    reason="宏观资料存在异常变动。",
                    actor="live_risk_hypothesis_agent",
                ),
            )
            updated = submit(
                RiskHypothesisPhaseCompletion(
                    actor="live_risk_hypothesis_agent",
                ),
            )
            assert updated.workflow_phase == "risk_verification"

    executor = _hypothesis_executor(tmp_path, _SubmitAndCompleteRunner())
    created = executor.create_task(
        company_code="000038.SZ",
        company_name="深圳大通实业股份有限公司",
        risk_hypotheses=[],
    )

    updated = executor.run_next(created.task_id)

    assert updated.workflow_phase == "risk_verification"
    phase_changes = [
        record
        for record in updated.audit_records
        if record.event_type == "workflow_phase_changed"
    ]
    assert len(phase_changes) == 1
    assert "已显式完成" in phase_changes[0].reason
    assert "1 条待验证假设" in phase_changes[0].reason


def test_workflow_message_lists_existing_hypotheses_for_recovery(
    tmp_path: Path,
) -> None:
    executor = _hypothesis_executor(tmp_path, _HypothesisOnlyRunner())
    created = executor.create_task(
        company_code="000038.SZ",
        company_name="深圳大通实业股份有限公司",
        risk_hypotheses=[],
    )
    # 提交未收口 → 任务停在假设阶段且已有 PENDING 假设（中断恢复现场）。
    with pytest.raises(AgentRetryExhausted):
        executor.run_next(created.task_id)
    interrupted = executor.get_task(created.task_id)

    message = json.loads(workflow_message(interrupted).content[0].text)
    assert [
        item["hypothesis_id"]
        for item in message["existing_hypotheses"]["items"]
    ] == ["HYP-RECOVER-001"]
    assert "同一一级标签再次提交会覆盖旧假设" in message["existing_hypotheses"]["guidance"]

    fresh = executor.create_task(
        company_code="000038.SZ",
        company_name="深圳大通实业股份有限公司",
        risk_hypotheses=[],
    )
    fresh_message = json.loads(workflow_message(fresh).content[0].text)
    assert "existing_hypotheses" not in fresh_message
