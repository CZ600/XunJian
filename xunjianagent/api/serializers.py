"""领域视图到公开 API DTO 的转换。"""

from __future__ import annotations

from xunjianagent.api.schemas import (
    AssessmentTaskResponse,
    AssessmentTaskSummaryResponse,
    AuditRecordResponse,
    ComprehensiveJudgmentResponse,
    HistoricalCaseResponse,
    SourceCitationResponse,
    FactClaimResponse,
    QuantitativeAssessmentResponse,
    QuantitativeFeatureContributionResponse,
    RiskHypothesisResponse,
    RiskPointResponse,
    RiskPointSummaryResponse,
    SourceLocatorResponse,
    TaskRunResponse,
    VerificationConclusionResponse,
)
from xunjianagent.api.run_manager import RunSnapshot
from xunjianagent.workflow import AssessmentTaskSummaryView, AssessmentTaskView


def serialize_task(task: AssessmentTaskView) -> AssessmentTaskResponse:
    """序列化任务，同时隐藏服务器本地报告路径。"""

    return AssessmentTaskResponse(
        task_id=task.task_id,
        company_code=task.company_code,
        company_name=task.company_name,
        workflow_phase=task.workflow_phase,
        execution_condition=task.execution_condition,
        revision=task.revision,
        archived_at=task.archived_at,
        risk_hypotheses=[
            RiskHypothesisResponse(
                hypothesis_id=item.hypothesis_id,
                description=item.description,
                risk_type=item.risk_type,
                reason=item.reason,
                status=item.status,
                discard_reason=item.discard_reason,
            )
            for item in task.risk_hypotheses
        ],
        risk_points=[
            RiskPointResponse(
                risk_point_id=risk.risk_point_id,
                hypothesis_id=risk.hypothesis_id,
                risk_type=risk.risk_type,
                status=risk.status,
                conclusions=[
                    VerificationConclusionResponse(
                        version=conclusion.version,
                        overview=conclusion.overview,
                        conclusion=conclusion.conclusion,
                        claims=[
                            FactClaimResponse(
                                claim_id=claim.claim_id,
                                statement=claim.statement,
                                citations=[
                                    SourceCitationResponse(
                                        source_id=citation.source_id,
                                        purpose=citation.purpose,
                                        title=citation.title,
                                        locator=SourceLocatorResponse(
                                            document_reference=(
                                                citation.locator.document_reference
                                            ),
                                            page_numbers=list(
                                                citation.locator.page_numbers,
                                            ),
                                            printed_pages=list(
                                                citation.locator.printed_pages,
                                            ),
                                            section=citation.locator.section,
                                            passage_reference=(
                                                citation.locator.passage_reference
                                            ),
                                        ),
                                        quote=citation.quote,
                                        content_fingerprint=(
                                            citation.content_fingerprint
                                        ),
                                    )
                                    for citation in conclusion.citations
                                    if citation.claim_id == claim.claim_id
                                ],
                            )
                            for claim in conclusion.claims
                        ],
                        historical_cases=[
                            HistoricalCaseResponse(
                                source_id=case.source_id,
                                title=case.title,
                                locator=SourceLocatorResponse(
                                    document_reference=case.locator.document_reference,
                                    page_numbers=list(case.locator.page_numbers),
                                    printed_pages=list(case.locator.printed_pages),
                                    section=case.locator.section,
                                    passage_reference=case.locator.passage_reference,
                                ),
                                quote=case.quote,
                                content_fingerprint=case.content_fingerprint,
                                similarity_note=case.similarity_note,
                            )
                            for case in conclusion.historical_cases
                        ],
                    )
                    for conclusion in risk.conclusions
                ],
            )
            for risk in task.risk_points
        ],
        audit_records=[
            AuditRecordResponse(
                event_type=record.event_type,
                object_id=record.object_id,
                from_code=record.from_code,
                to_code=record.to_code,
                reason=record.reason,
                actor=record.actor,
                revision=record.revision,
                conclusion_id=record.conclusion_id,
            )
            for record in task.audit_records
        ],
        quantitative_assessments=[
            QuantitativeAssessmentResponse(
                report_type=assessment.report_type,
                probability=assessment.probability,
                threshold=assessment.threshold,
                prediction=assessment.prediction,
                top_features=[
                    QuantitativeFeatureContributionResponse(
                        rank=feature.rank,
                        feature=feature.feature,
                        gain=feature.gain,
                        split=feature.split,
                        cn_name=feature.cn_name,
                        meaning=feature.meaning,
                    )
                    for feature in assessment.top_features
                ],
                benchmark_date=assessment.benchmark_date,
            )
            for assessment in task.quantitative_assessments
        ],
        comprehensive_judgment=(
            ComprehensiveJudgmentResponse(
                inquiry_likelihood=task.comprehensive_judgment.inquiry_likelihood,
                overall_risk_level=task.comprehensive_judgment.overall_risk_level,
                reasoning=task.comprehensive_judgment.reasoning,
                core_risk_point_ids=list(
                    task.comprehensive_judgment.core_risk_point_ids,
                ),
                quantitative_consistency=task.comprehensive_judgment.quantitative_consistency,
            )
            if task.comprehensive_judgment is not None
            else None
        ),
        benchmark_report_type=task.benchmark_report_type,
        benchmark_year=task.benchmark_year,
        report_available=(
            task.workflow_phase == "completed"
            and task.comprehensive_judgment is not None
        ),
    )


def serialize_task_summary(
    task: AssessmentTaskSummaryView,
) -> AssessmentTaskSummaryResponse:
    """序列化列表页任务概要。"""

    return AssessmentTaskSummaryResponse(
        task_id=task.task_id,
        company_code=task.company_code,
        company_name=task.company_name,
        workflow_phase=task.workflow_phase,
        execution_condition=task.execution_condition,
        revision=task.revision,
        archived_at=task.archived_at,
        risk_points=[
            RiskPointSummaryResponse(
                risk_point_id=item.risk_point_id,
                risk_type=item.risk_type,
                status=item.status,
            )
            for item in task.risk_points
        ],
        report_available=task.report_available,
        benchmark_report_type=task.benchmark_report_type,
        benchmark_year=task.benchmark_year,
    )


def serialize_run(run: RunSnapshot) -> TaskRunResponse:
    """序列化进程内后台运行快照。"""

    return TaskRunResponse(
        run_id=run.run_id,
        task_id=run.task_id,
        state=run.state,
        requested_at=run.requested_at,
        started_at=run.started_at,
        finished_at=run.finished_at,
        error_type=run.error_type,
        error_message=run.error_message,
        interruption_requested_at=run.interruption_requested_at,
        interruption_reason=run.interruption_reason,
    )
