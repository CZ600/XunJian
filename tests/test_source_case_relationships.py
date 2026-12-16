from __future__ import annotations

import pytest
import sqlite3

from xunjianagent.api.serializers import serialize_task
from xunjianagent.sources import (
    SourceExcerpt,
    SourceIdentity,
    SourceKind,
    SourceLocator,
)
from xunjianagent.workflow import (
    EvidencePurpose,
    AssessmentTaskExecutor,
    FactClaimReviewDraft,
    FactClaimReviewResult,
    FactClaimDraft,
    HistoricalCaseDraft,
    RiskHypothesisInput,
    RiskHypothesisCompletion,
    RiskPointSubmission,
    RiskPointStatus,
    RiskPointReviewSubmission,
    SourceCitationDraft,
    VerificationConclusionDraft,
    WorkflowPhase,
    WorkflowStateError,
)


def _selection(kind: SourceKind):
    return SourceExcerpt(
        identity=SourceIdentity(kind=kind, source_id=f"{kind.value}-1"),
        title="测试材料",
        quoted_text="可审计原文",
        locator=SourceLocator(document_reference="doc", page_numbers=(7,)),
        content_fingerprint="source-fingerprint",
    ).select_quote()


def test_source_citation_only_accepts_company_material() -> None:
    citation = SourceCitationDraft.from_selection(
        _selection(SourceKind.COMPANY),
        claim_id="CLAIM-1",
        purpose=EvidencePurpose.SUPPORT,
    )

    assert citation.claim_id == "CLAIM-1"
    assert citation.source_id == "company-1"
    with pytest.raises(WorkflowStateError, match="来源引用只能使用公司材料"):
        SourceCitationDraft.from_selection(
            _selection(SourceKind.HISTORICAL_CASE),
            claim_id="CLAIM-1",
            purpose=EvidencePurpose.SUPPORT,
        )


def test_historical_case_is_conclusion_level_support() -> None:
    case = HistoricalCaseDraft.from_selection(
        _selection(SourceKind.HISTORICAL_CASE),
        similarity_note="现金流表现相似",
    )

    assert case.source_id == "historical_case-1"
    assert case.similarity_note == "现金流表现相似"
    assert not hasattr(case, "claim_id")
    assert not hasattr(case, "purpose")


def test_fact_claim_review_requires_explanation_only_when_not_supported() -> None:
    supported = FactClaimReviewDraft(
        claim_id="CLAIM-1",
        result=FactClaimReviewResult.SUPPORTED,
        explanation=None,
    )
    assert supported.explanation is None

    for result in (
        FactClaimReviewResult.CONTRADICTED,
        FactClaimReviewResult.INSUFFICIENT,
    ):
        with pytest.raises(WorkflowStateError, match="必须填写复核说明"):
            FactClaimReviewDraft(
                claim_id="CLAIM-1",
                result=result,
                explanation="  ",
            )


def test_storage_keeps_source_reviews_and_cases_in_separate_relations(tmp_path) -> None:
    database = tmp_path / "workflow.sqlite3"
    executor = AssessmentTaskExecutor(
        state_database=database,
        reports_directory=tmp_path / "reports",
    )
    task = executor.create_task(
        company_code="000001.SZ",
        company_name="测试公司",
        risk_hypotheses=[RiskHypothesisInput("RISK-1", "测试风险")],
    )
    material = SourceExcerpt(
        identity=SourceIdentity(SourceKind.COMPANY, "company-1"),
        title="测试材料",
        quoted_text="第一段可审计原文。第二段可审计原文。",
        locator=SourceLocator("doc", (7,)),
        content_fingerprint="source-fingerprint",
    )
    source = SourceCitationDraft.from_selection(
        material.select_quote("第一段可审计原文。"),
        claim_id="CLAIM-1",
        purpose=EvidencePurpose.SUPPORT,
    )
    second_source = SourceCitationDraft.from_selection(
        material.select_quote("第二段可审计原文。"),
        claim_id="CLAIM-1",
        purpose=EvidencePurpose.SUPPORT,
    )
    executor._storage.commit_risk_point_submission(
        task=task,
        submission=RiskPointSubmission(
            hypothesis_id="RISK-1",
            risk_point_id=None,
            target_status=RiskPointStatus.PROVISIONALLY_CONFIRMED,
            risk_type=None,
            actor="test",
            conclusion=VerificationConclusionDraft(
                overview="测试风险点",
                conclusion="测试结论",
                claims=(FactClaimDraft("CLAIM-1", "测试事实"),),
                citations=(source, second_source),
            ),
        ),
    )
    task = executor.get_task(task.task_id)
    point = task.risk_points[0]
    executor._storage.complete_risk_hypothesis(
        task=task,
        command=RiskHypothesisCompletion("RISK-1", "test"),
    )
    task = executor.get_task(task.task_id)
    executor._storage.advance_risk_verification(task=task, actor="test")
    task = executor.get_task(task.task_id)
    executor._storage.commit_risk_point_review(
        task=task,
        submission=RiskPointReviewSubmission(
            risk_point_id=point.risk_point_id,
            expected_status=RiskPointStatus.PROVISIONALLY_CONFIRMED,
            target_status=RiskPointStatus.ACCEPTED,
            reason="推理链复核：事实支持结论；修订要求：无",
            actor="test",
            expected_conclusion_version=1,
            fact_claim_reviews=(
                FactClaimReviewDraft(
                    claim_id="CLAIM-1",
                    result=FactClaimReviewResult.SUPPORTED,
                ),
            ),
            historical_cases=(
                HistoricalCaseDraft.from_selection(
                    _selection(SourceKind.HISTORICAL_CASE),
                ),
            ),
        ),
        target_phase=WorkflowPhase.REPORT_GENERATION,
    )

    conclusion = executor.get_task(task.task_id).risk_points[0].conclusions[0]
    assert len(conclusion.citations) == 2
    assert len(conclusion.fact_claim_reviews) == 1
    assert len(conclusion.historical_cases) == 1
    with sqlite3.connect(database) as connection:
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'",
            )
        }
    assert {"sources", "source_citations", "fact_claim_reviews", "historical_cases"} <= tables
    assert "evidence_sources" not in tables
    assert "claim_evidence_citations" not in tables

    response = serialize_task(executor.get_task(task.task_id)).model_dump(mode="json")
    api_conclusion = response["risk_points"][0]["conclusions"][0]
    assert "citations" not in api_conclusion
    assert len(api_conclusion["claims"][0]["citations"]) == 2
    assert "source_kind" not in api_conclusion["claims"][0]["citations"][0]


def test_storage_rejects_provisional_conclusion_without_support_source(tmp_path) -> None:
    executor = AssessmentTaskExecutor(
        state_database=tmp_path / "workflow.sqlite3",
        reports_directory=tmp_path / "reports",
    )
    task = executor.create_task(
        company_code="000001.SZ",
        company_name="测试公司",
        risk_hypotheses=[RiskHypothesisInput("RISK-1", "测试风险")],
    )

    with pytest.raises(WorkflowStateError, match="至少关联一条来源引用"):
        executor._storage.commit_risk_point_submission(
            task=task,
            submission=RiskPointSubmission(
                hypothesis_id="RISK-1",
                risk_point_id=None,
                target_status=RiskPointStatus.PROVISIONALLY_CONFIRMED,
                risk_type=None,
                actor="test",
                conclusion=VerificationConclusionDraft(
                    overview="测试风险点",
                    conclusion="测试结论",
                    claims=(FactClaimDraft("CLAIM-1", "测试事实"),),
                    citations=(),
                ),
            ),
        )
