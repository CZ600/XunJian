"""确定性融合模块的验收测试（手算对照）。

对应 .scratch/risk-prior/issues/02-online-lookup-and-fusion.md。
验证证据质量公式、同分类聚合、跨分类求和、对数几率融合与三态降级。
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from xunjianagent.sources import SourceLocator
from xunjianagent.workflow import (
    AssessmentTaskView,
    EvidencePurpose,
    ExecutionCondition,
    FactClaimReviewResult,
    FactClaimReviewView,
    FactClaimView,
    HistoricalCaseView,
    QuantitativeAssessmentView,
    RiskPointStatus,
    RiskPointView,
    SourceCitationView,
    VerificationConclusionView,
    WorkflowPhase,
)
from xunjianagent.workflow.fusion import (
    DEFAULT_WEIGHTS,
    FusionWeights,
    compute_composite_score,
    evidence_quality,
)

# ---- 先验表 fixture：3 个分类 5 个 TAG ----

_HEADER = (
    "kind,tag,tag_key,primary_category,n_docs,n_companies,"
    "p_composition,beta_raw,beta\n"
)
_ROWS = (
    "tag,毛利率异动,毛利率异动,财务风险,50,30,0.1,0.3,0.8\n"
    "tag,流动性与偿债能力,流动性与偿债能力,财务风险,60,40,0.12,0.4,1.0\n"
    "tag,收入异常,收入异常,财务风险,30,20,0.06,0.1,0.5\n"
    "tag,资产减值计提,资产减值计提,会计合规风险,100,60,0.2,1.0,1.5\n"
    "tag,资金体外循环 / 占用嫌疑,资金体外循环/占用嫌疑,财务舞弊风险,80,40,0.16,0.6,1.2\n"
    "category,财务风险,财务风险,财务风险,300,200,0.6,1.8,1.8\n"
    "category,会计合规风险,会计合规风险,会计合规风险,210,150,0.42,1.5,1.5\n"
    "category,财务舞弊风险,财务舞弊风险,财务舞弊风险,170,120,0.34,1.3,1.3\n"
)
_FALLBACK_BETA = (0.8 + 1.0 + 0.5 + 1.5 + 1.2) / 5


@pytest.fixture()
def prior_csv(tmp_path: Path) -> Path:
    path = tmp_path / "risk_prior.csv"
    path.write_text(_HEADER + _ROWS, encoding="utf-8-sig")
    return path


# ---- 视图构造 ----

def _citation(claim_id: str, purpose: EvidencePurpose) -> SourceCitationView:
    return SourceCitationView(
        claim_id=claim_id,
        source_id=f"source:{claim_id}",
        purpose=purpose,
        title="测试公司材料",
        locator=SourceLocator("test-document", (1,)),
        quote="用于测试的公司材料原文。",
        content_fingerprint=f"fingerprint:{claim_id}",
    )


def _conclusion(
    *,
    n_claims: int = 1,
    supported: int = 0,
    contradicted: int = 0,
    support_citation: bool = True,
    historical_case: bool = True,
) -> VerificationConclusionView:
    reviews: list[FactClaimReviewView] = []
    for index in range(supported):
        reviews.append(
            FactClaimReviewView(f"C{index}", FactClaimReviewResult.SUPPORTED),
        )
    for index in range(contradicted):
        reviews.append(
            FactClaimReviewView(
                f"X{index}",
                FactClaimReviewResult.CONTRADICTED,
                explanation="测试反驳",
            ),
        )
    claims = tuple(
        FactClaimView(f"C{index}", "测试事实主张。")
        for index in range(n_claims)
    )
    citations = (
        (_citation("C0", EvidencePurpose.SUPPORT),) if support_citation else ()
    )
    cases = (
        (HistoricalCaseView(
            source_id="case:test",
            title="测试历史案例",
            locator=SourceLocator("test-case", (1,)),
            quote="测试案例原文。",
            content_fingerprint="case-fingerprint",
        ),) if historical_case else ()
    )
    return VerificationConclusionView(
        version=1,
        overview="测试风险",
        conclusion="测试结论。",
        claims=claims,
        citations=citations,
        fact_claim_reviews=tuple(reviews),
        historical_cases=cases,
    )


def _risk(
    risk_point_id: str,
    risk_type: str,
    status: RiskPointStatus = RiskPointStatus.ACCEPTED,
    conclusion: VerificationConclusionView | None = None,
    *,
    no_conclusion: bool = False,
) -> RiskPointView:
    return RiskPointView(
        risk_point_id=risk_point_id,
        hypothesis_id=None,
        status=status,
        risk_type=risk_type,
        conclusions=() if no_conclusion else (conclusion or _conclusion(),),
    )


def _task(
    risks: tuple[RiskPointView, ...],
    probability: float | None = 0.25,
) -> AssessmentTaskView:
    quantitative = (
        (QuantitativeAssessmentView(
            report_type="年报",
            probability=probability,
            threshold=0.19,
            prediction=0,
            top_features=(),
        ),) if probability is not None else ()
    )
    return AssessmentTaskView(
        task_id="TASK-1",
        company_code="000036.SZ",
        company_name="测试公司",
        workflow_phase=WorkflowPhase.REPORT_GENERATION,
        execution_condition=ExecutionCondition.READY,
        revision=1,
        archived_at=None,
        risk_hypotheses=(),
        risk_points=risks,
        audit_records=(),
        report_path=None,
        quantitative_assessments=quantitative,
    )


def _full_quality() -> VerificationConclusionView:
    """q = 0.2 + 0.5×1 + 0.15 + 0.15 = 1.0 的满证据结论。"""
    return _conclusion(
        n_claims=1, supported=1,
        support_citation=True, historical_case=True,
    )


# ---- 证据质量 ----

def test_evidence_quality_hand_computed() -> None:
    full = evidence_quality(_full_quality())
    assert full == pytest.approx(1.0)

    # 2 主张：1 supported 1 无复核；无案例、无 support 引用
    partial = evidence_quality(_conclusion(
        n_claims=2, supported=1,
        support_citation=False, historical_case=False,
    ))
    assert partial == pytest.approx(0.2 + 0.5 * 0.5)

    # 2 复核：1 supported 1 contradicted，无案例无引用
    mixed = evidence_quality(_conclusion(
        n_claims=2, supported=1, contradicted=1,
        support_citation=False, historical_case=False,
    ))
    assert mixed == pytest.approx(0.2 + 0.25 - 0.2)

    # 全反驳被截断到 0
    contradicted_all = evidence_quality(_conclusion(
        n_claims=2, contradicted=2,
        support_citation=False, historical_case=False,
    ))
    assert contradicted_all == 0.0


# ---- 单风险融合（手算对照） ----

def test_single_risk_fusion_hand_computed(prior_csv: Path) -> None:
    risk = _risk("RP-1", "资金体外循环 / 占用嫌疑", conclusion=_full_quality())
    score = compute_composite_score(_task((risk,)), csv_path=prior_csv)

    assert score.source == "model+risk"
    # Δ = β×q = 1.2×1.0；默认风险权重为 0.1；logit(0.25) = ln(1/3)
    assert score.risk_logit == pytest.approx(1.2)
    fused_logit = math.log(0.25 / 0.75) + 0.1 * 1.2
    assert score.probability == pytest.approx(
        1 / (1 + math.exp(-fused_logit)),
    )
    component = score.components[0]
    assert component.matched
    assert component.delta == pytest.approx(1.2)
    assert component.aggregated == pytest.approx(1.2)
    assert component.primary_category == "财务舞弊风险"


# ---- 聚合规则 ----

def test_same_category_top2_decay_aggregation(prior_csv: Path) -> None:
    """同分类 3 条：Δ 排序 1.0 / 0.8 / 0.5 → 计入 1.0 + 0.5×0.8 + 0。"""
    risks = (
        _risk("RP-1", "流动性与偿债能力", conclusion=_full_quality()),
        _risk("RP-2", "毛利率异动", conclusion=_full_quality()),
        _risk("RP-3", "收入异常", conclusion=_full_quality()),
    )
    score = compute_composite_score(
        _task(risks, probability=None), csv_path=prior_csv,
    )
    by_id = {c.risk_point_id: c for c in score.components}
    assert by_id["RP-1"].aggregated == pytest.approx(1.0)
    assert by_id["RP-2"].aggregated == pytest.approx(0.4)
    assert by_id["RP-3"].aggregated == 0.0
    assert score.risk_logit == pytest.approx(1.4)
    assert score.source == "risk"


def test_cross_category_sum(prior_csv: Path) -> None:
    """跨分类不衰减：财务 1.0 + 会计合规 1.5 + 舞弊 1.2 直接相加。"""
    risks = (
        _risk("RP-1", "流动性与偿债能力", conclusion=_full_quality()),
        _risk("RP-2", "资产减值计提", conclusion=_full_quality()),
        _risk("RP-3", "资金体外循环/占用嫌疑", conclusion=_full_quality()),
    )
    score = compute_composite_score(
        _task(risks, probability=None), csv_path=prior_csv,
    )
    assert score.risk_logit == pytest.approx(1.0 + 1.5 + 1.2)


def test_discarded_and_empty_conclusion_excluded(prior_csv: Path) -> None:
    risks = (
        _risk("RP-1", "资产减值计提", status=RiskPointStatus.DISCARDED),
        _risk("RP-2", "资产减值计提", no_conclusion=True),
    )
    score = compute_composite_score(_task(risks), csv_path=prior_csv)
    assert score.components == ()
    assert score.source == "model"
    assert score.probability == pytest.approx(0.25)


def test_unmatched_type_uses_global_fallback(prior_csv: Path) -> None:
    risk = _risk("RP-1", "目录外的自由文本类型", conclusion=_full_quality())
    score = compute_composite_score(_task((risk,)), csv_path=prior_csv)
    component = score.components[0]
    assert not component.matched
    assert component.beta == pytest.approx(_FALLBACK_BETA)
    assert component.aggregated == pytest.approx(_FALLBACK_BETA)
    assert any("未命中先验表" in note for note in score.notes)


# ---- 降级 ----

def test_prior_table_missing_degrades_to_model(tmp_path: Path) -> None:
    risks = (_risk("RP-1", "资产减值计提", conclusion=_full_quality()),)
    score = compute_composite_score(
        _task(risks), csv_path=tmp_path / "absent.csv",
    )
    assert score.source == "model"
    assert score.probability == pytest.approx(0.25)
    assert any("退化为纯模型概率" in note for note in score.notes)


def test_no_quantitative_uses_risk_only(prior_csv: Path) -> None:
    risks = (_risk("RP-1", "资产减值计提", conclusion=_full_quality()),)
    score = compute_composite_score(
        _task(risks, probability=None), csv_path=prior_csv,
    )
    assert score.source == "risk"
    assert score.model_probability is None
    assert score.probability == pytest.approx(1 / (1 + math.exp(-0.1 * 1.5)))
    assert any("无量化评估" in note for note in score.notes)


def test_no_source_no_probability(prior_csv: Path) -> None:
    score = compute_composite_score(
        _task((), probability=None), csv_path=prior_csv,
    )
    assert score.source == "none"
    assert score.probability is None


def test_custom_weights_intercept_applied(prior_csv: Path) -> None:
    risks = (_risk("RP-1", "资产减值计提", conclusion=_full_quality()),)
    weights = FusionWeights(w_model=0.5, w_risk=2.0, intercept=0.3)
    score = compute_composite_score(
        _task(risks), csv_path=prior_csv, weights=weights,
    )
    fused = 0.5 * math.log(0.25 / 0.75) + 2.0 * 1.5 + 0.3
    assert score.probability == pytest.approx(1 / (1 + math.exp(-fused)))
    assert score.weights == weights
    assert DEFAULT_WEIGHTS == FusionWeights()
