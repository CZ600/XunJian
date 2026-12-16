"""SKIPPED 处置结果与跳过命令的验收测试。

对应 .scratch/planner-executor-split/issues/05-skipped-status.md：
理由必填、跳过后阶段推进、与 DISCARDED 语义区分。
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from xunjianagent.workflow import (
    AssessmentTaskExecutor,
    AssessmentTaskView,
    ComprehensiveJudgmentSubmission,
    HypothesisStatus,
    RiskHypothesisInput,
    RiskHypothesisSkip,
    RiskVerificationCompletion,
    WorkflowPhase,
    WorkflowStateError,
)


class _SkipAllRunner:
    def run(
        self,
        task: AssessmentTaskView,
        submit: Callable[..., object],
    ) -> None:
        for item in task.risk_hypotheses:
            if item.status == HypothesisStatus.PENDING:
                submit(
                    RiskHypothesisSkip(
                        hypothesis_id=item.hypothesis_id,
                        skip_reason="本轮材料不足，无法覆盖该方向。",
                        actor="skip_test_agent",
                    ),
                )
        submit(RiskVerificationCompletion("skip_test_agent"))


class _SkipWithoutReasonRunner:
    def run(
        self,
        task: AssessmentTaskView,
        submit: Callable[..., object],
    ) -> None:
        item = task.risk_hypotheses[0]
        submit(
            RiskHypothesisSkip(
                hypothesis_id=item.hypothesis_id,
                skip_reason="   ",
                actor="skip_test_agent",
            ),
        )


class _DoubleSkipRunner:
    def run(
        self,
        task: AssessmentTaskView,
        submit: Callable[..., object],
    ) -> None:
        item = task.risk_hypotheses[0]
        first = RiskHypothesisSkip(
            hypothesis_id=item.hypothesis_id,
            skip_reason="第一次跳过。",
            actor="skip_test_agent",
        )
        submit(first)
        submit(first)


class _ReportGenerationRunner:
    def run(self, task: AssessmentTaskView, submit: Callable[..., object]) -> None:
        del task
        submit(
            ComprehensiveJudgmentSubmission(
                reasoning="测试综合研判。",
                core_risk_point_ids=(),
                quantitative_consistency="量化评估与定性研判一致。",
                actor="report_generation_test_agent",
            ),
        )


def _create_task(
    tmp_path: Path,
    runner: object,
) -> tuple[AssessmentTaskExecutor, AssessmentTaskView]:
    executor = AssessmentTaskExecutor(
        state_database=tmp_path / "workflow.sqlite3",
        reports_directory=tmp_path / "reports",
        risk_verification_runner=runner,  # type: ignore[arg-type]
        report_generation_runner=_ReportGenerationRunner(),
    )
    created = executor.create_task(
        company_code="000038.SZ",
        company_name="深圳大通实业股份有限公司",
        risk_hypotheses=[
            RiskHypothesisInput("RISK-SKIP-001", "跳过路径测试方向一。"),
            RiskHypothesisInput("RISK-SKIP-002", "跳过路径测试方向二。"),
        ],
    )
    return executor, created


def test_skip_without_reason_is_rejected(tmp_path: Path) -> None:
    executor, created = _create_task(tmp_path, _SkipWithoutReasonRunner())

    with pytest.raises(WorkflowStateError, match="必须填写 skip_reason"):
        executor.run_until_phase_exit(created.task_id, WorkflowPhase.RISK_VERIFICATION)

    after = executor.get_task(created.task_id)
    assert after.risk_hypotheses[0].status == HypothesisStatus.PENDING


def test_skip_closes_pending_and_advances_phase(tmp_path: Path) -> None:
    executor, created = _create_task(tmp_path, _SkipAllRunner())

    final = executor.run_until_phase_exit(
        created.task_id,
        WorkflowPhase.RISK_VERIFICATION,
    )

    # 无风险点形成：验证完成后直接进入报告阶段（SKIPPED 不阻塞推进）
    assert final.workflow_phase == WorkflowPhase.REPORT_GENERATION
    statuses = {item.status for item in final.risk_hypotheses}
    assert statuses == {HypothesisStatus.SKIPPED}
    for item in final.risk_hypotheses:
        assert item.discard_reason == "本轮材料不足，无法覆盖该方向。"

    # 审计与 DISCARDED 区分：事件与目标状态不同
    skip_records = [
        record
        for record in final.audit_records
        if record.event_type == "risk_hypothesis_skipped"
    ]
    assert len(skip_records) == 2
    assert all(
        record.to_code == HypothesisStatus.SKIPPED for record in skip_records
    )
    assert not [
        record
        for record in final.audit_records
        if record.event_type == "risk_hypothesis_discarded"
    ]


def test_cannot_skip_twice(tmp_path: Path) -> None:
    executor, created = _create_task(tmp_path, _DoubleSkipRunner())

    with pytest.raises(WorkflowStateError, match="只能跳过 pending"):
        executor.run_until_phase_exit(created.task_id, WorkflowPhase.RISK_VERIFICATION)

    after = executor.get_task(created.task_id)
    assert after.risk_hypotheses[0].status == HypothesisStatus.SKIPPED
    assert after.revision == 1  # 第一次跳过已落库，第二次被拒


def test_status_enum_parses_legacy_values() -> None:
    assert HypothesisStatus("pending") is HypothesisStatus.PENDING
    assert HypothesisStatus("discarded") is HypothesisStatus.DISCARDED
    assert HypothesisStatus("skipped") is HypothesisStatus.SKIPPED
