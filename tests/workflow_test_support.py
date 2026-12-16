from __future__ import annotations

from xunjianagent.sources import SourceExcerpt, SourceIdentity, SourceKind, SourceLocator
from xunjianagent.workflow import (
    EvidencePurpose,
    FactClaimReviewDraft,
    FactClaimReviewResult,
    HistoricalCaseDraft,
    QuantitativeAssessmentView,
    QuantitativeFeatureContributionView,
    SourceCitationDraft,
)


def source_citation(claim_id: str) -> SourceCitationDraft:
    excerpt = SourceExcerpt(
        identity=SourceIdentity(SourceKind.COMPANY, f"source:{claim_id}"),
        title="测试公司材料",
        quoted_text="用于测试工作流约束的公司材料原文。",
        locator=SourceLocator("test-company-document", (1,)),
        content_fingerprint=f"fingerprint:{claim_id}",
    )
    return SourceCitationDraft.from_selection(
        excerpt.select_quote(),
        claim_id=claim_id,
        purpose=EvidencePurpose.SUPPORT,
    )


def supported_review(claim_id: str) -> FactClaimReviewDraft:
    return FactClaimReviewDraft(claim_id, FactClaimReviewResult.SUPPORTED)


def historical_case(source_id: str = "case:test") -> HistoricalCaseDraft:
    excerpt = SourceExcerpt(
        identity=SourceIdentity(SourceKind.HISTORICAL_CASE, source_id),
        title="测试历史案例",
        quoted_text="用于测试工作流约束的历史案例原文。",
        locator=SourceLocator("test-case-document", (1,)),
        content_fingerprint=f"fingerprint:{source_id}",
    )
    return HistoricalCaseDraft.from_selection(excerpt.select_quote())


def quantitative_assessment(
    *,
    report_type: str = "年报",
    probability: float = 0.8,
    threshold: float = 0.5,
    prediction: int = 1,
    benchmark_date: str = "2024-12-31",
) -> QuantitativeAssessmentView:
    return QuantitativeAssessmentView(
        report_type=report_type,
        probability=probability,
        threshold=threshold,
        prediction=prediction,
        benchmark_date=benchmark_date,
        top_features=(
            QuantitativeFeatureContributionView(
                rank=1,
                feature="test_feature",
                gain=1.0,
                split=1.0,
                cn_name="测试特征",
                meaning="测试特征含义。",
            ),
        ),
    )
