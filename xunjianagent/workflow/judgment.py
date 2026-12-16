"""综合研判等级的确定性计算。"""

from __future__ import annotations

from dataclasses import replace
from datetime import date
import math

from xunjianagent.workflow.fusion import compute_composite_score
from xunjianagent.workflow.types import (
    AssessmentTaskView,
    InquiryLikelihood,
    OverallRiskLevel,
    QuantitativeAssessmentView,
    WorkflowStateError,
)


def _assessment_year(assessment: QuantitativeAssessmentView) -> int | None:
    if not assessment.benchmark_date:
        return None
    try:
        return date.fromisoformat(assessment.benchmark_date[:10]).year
    except (TypeError, ValueError):
        return None


def matching_quantitative_assessment(
    task: AssessmentTaskView,
) -> QuantitativeAssessmentView:
    """返回与任务基准报告期匹配的唯一量化评估。"""

    if task.benchmark_year is None:
        raise WorkflowStateError(
            "研判任务未确定基准报告期，无法生成风险等级",
        )
    matches = tuple(
        assessment
        for assessment in task.quantitative_assessments
        if (
            assessment.report_type == task.benchmark_report_type
            and _assessment_year(assessment) == task.benchmark_year
        )
    )
    if not matches:
        raise WorkflowStateError(
            "缺少与研判任务基准报告期匹配的量化评估，无法生成风险等级",
        )
    if len(matches) > 1:
        raise WorkflowStateError(
            "研判任务存在多条匹配的量化评估，无法确定风险等级",
        )
    return matches[0]


def derive_comprehensive_judgment_levels(
    task: AssessmentTaskView,
) -> tuple[InquiryLikelihood, OverallRiskLevel]:
    """从匹配的 LightGBM 预测和融合概率生成二元等级。"""

    assessment = matching_quantitative_assessment(task)
    if assessment.prediction not in (0, 1):
        raise WorkflowStateError("量化评估的 LightGBM 预测值无效，无法生成风险等级")
    if not _is_probability(assessment.threshold):
        raise WorkflowStateError("量化评估的判定阈值无效，无法生成风险等级")
    if not _is_probability(assessment.probability):
        raise WorkflowStateError("量化评估的问询概率无效，无法生成风险等级")

    # 让融合计算只消费已经按任务基准报告期匹配的那条评估。
    task_for_fusion = replace(task, quantitative_assessments=(assessment,))
    composite = compute_composite_score(task_for_fusion)
    if composite.probability is None:
        raise WorkflowStateError("融合问询概率不可用，无法生成风险等级")
    return (
        InquiryLikelihood.HIGH
        if assessment.prediction == 1
        else InquiryLikelihood.LOW,
        OverallRiskLevel.HIGH
        if composite.probability >= assessment.threshold
        else OverallRiskLevel.LOW,
    )


def _is_probability(value: object) -> bool:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    return math.isfinite(value) and 0.0 <= value <= 1.0
