"""从正式状态库构建只包含目标阶段入口业务状态的隔离案例。"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, replace
from pathlib import Path

from xunjianagent.workflow import (
    AssessmentTaskView,
    HypothesisStatus,
    RiskHypothesisInput,
    RiskHypothesisView,
    RiskPointStatus,
    RiskPointView,
    WorkflowPhase,
)
from xunjianagent.workflow.storage import SQLiteWorkflowStorage


class StageCaseError(ValueError):
    """源数据无法无歧义形成目标阶段入口。"""


@dataclass(frozen=True, slots=True)
class StageCase:
    source_database: Path
    source_task: AssessmentTaskView
    isolated_task: AssessmentTaskView


def build_stage_case(
    *,
    stage: str,
    source_database: Path,
    target_storage: SQLiteWorkflowStorage,
    source_task_id: str | None = None,
    custom_risks: tuple[RiskHypothesisInput, ...] | None = None,
) -> StageCase:
    try:
        source_storage = SQLiteWorkflowStorage.open_read_only(source_database)
        source_task = _select_source_task(source_storage, source_task_id)
        phase, hypotheses, points = _project(stage, source_task, custom_risks)
        isolated_task = target_storage.create_projected_risk_point_task(
            source=source_task,
            workflow_phase=phase,
            risk_hypotheses=hypotheses,
            risk_points=points,
            quantitative_assessments=(
                () if stage == "risk-verification"
                else source_task.quantitative_assessments
            ),
        )
    except StageCaseError:
        raise
    except (KeyError, sqlite3.Error) as error:
        raise StageCaseError(str(error)) from error
    return StageCase(source_database, source_task, isolated_task)


def _select_source_task(
    storage: SQLiteWorkflowStorage,
    task_id: str | None,
) -> AssessmentTaskView:
    if task_id is not None:
        try:
            return storage.get_task(task_id)
        except KeyError as error:
            raise StageCaseError(f"源状态库中未找到研判任务：{task_id}") from error
    tasks = storage.list_tasks(archived=False)
    if not tasks:
        raise StageCaseError("源状态库中没有未归档研判任务")
    return tasks[0]


def _project(
    stage: str,
    source: AssessmentTaskView,
    custom_risks: tuple[RiskHypothesisInput, ...] | None,
) -> tuple[
    WorkflowPhase,
    tuple[RiskHypothesisView, ...],
    tuple[RiskPointView, ...],
]:
    if stage == "risk-verification":
        if (
            custom_risks is None
            and source.workflow_phase == WorkflowPhase.RISK_VERIFICATION
        ):
            if not source.risk_hypotheses and not source.risk_points:
                raise StageCaseError("源任务没有可用于风险验证的业务对象")
            return (
                WorkflowPhase.RISK_VERIFICATION,
                source.risk_hypotheses,
                source.risk_points,
            )
        inputs = custom_risks or tuple(
            RiskHypothesisInput(
                item.hypothesis_id,
                item.description,
                item.risk_type,
                item.reason,
            )
            for item in source.risk_hypotheses
        )
        if not inputs:
            raise StageCaseError("源任务没有可用于风险验证的风险假设")
        _ensure_unique_hypothesis_ids(inputs)
        hypotheses = tuple(
            RiskHypothesisView(
                hypothesis_id=item.hypothesis_id,
                description=item.description,
                risk_type=item.risk_type,
                reason=item.reason,
                status=HypothesisStatus.PENDING,
            )
            for item in inputs
        )
        return WorkflowPhase.RISK_VERIFICATION, hypotheses, ()
    if custom_risks is not None:
        raise StageCaseError(f"阶段 {stage} 不接受自定义风险文件")
    if stage == "evidence-tracing":
        points = tuple(
            _copy_latest_conclusion(
                point,
                status=(
                    RiskPointStatus.DISCARDED
                    if point.status == RiskPointStatus.DISCARDED
                    else RiskPointStatus.PROVISIONALLY_CONFIRMED
                ),
                company_only=True,
            )
            for point in source.risk_points
        )
        if not any(
            item.status == RiskPointStatus.PROVISIONALLY_CONFIRMED
            for item in points
        ):
            raise StageCaseError("源任务没有需要证据溯源的风险点")
        return WorkflowPhase.EVIDENCE_TRACING, source.risk_hypotheses, points
    if stage == "report-generation":
        if any(
            item.status not in {RiskPointStatus.ACCEPTED, RiskPointStatus.DISCARDED}
            for item in source.risk_points
        ):
            raise StageCaseError("源任务风险点尚未收敛，无法进入报告生成")
        return (
            WorkflowPhase.REPORT_GENERATION,
            source.risk_hypotheses,
            tuple(
                _copy_latest_conclusion(item, status=item.status, company_only=False)
                for item in source.risk_points
            ),
        )
    raise StageCaseError(f"阶段 {stage} 不使用源任务案例")


def _copy_latest_conclusion(
    point: RiskPointView,
    *,
    status: RiskPointStatus,
    company_only: bool,
) -> RiskPointView:
    if not point.conclusions:
        raise StageCaseError(f"风险点 {point.risk_point_id} 缺少验证结论")
    conclusion = point.conclusions[-1]
    return replace(
        point,
        status=status,
        conclusions=(
            replace(
                conclusion,
                version=1,
                fact_claim_reviews=(
                    () if company_only else conclusion.fact_claim_reviews
                ),
                historical_cases=(
                    () if company_only else conclusion.historical_cases
                ),
            ),
        ),
    )


def _ensure_unique_hypothesis_ids(
    hypotheses: tuple[RiskHypothesisInput, ...],
) -> None:
    identifiers = [item.hypothesis_id for item in hypotheses]
    if len(identifiers) != len(set(identifiers)):
        raise StageCaseError("风险文件中的风险假设编号不能重复")
