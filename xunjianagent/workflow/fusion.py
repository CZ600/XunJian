"""融合打分：把已采信风险的先验权重与量化概率在对数几率空间确定性叠加。

设计要点（v1，详见 ``.scratch/risk-prior/spec.md``）：

- 量纲统一：模型侧用 ``logit(p)``，风险侧每条已采信风险贡献
  ``Δ = β_tag × q``；β 来自 ``risk_prior.csv``（构成比口径），
  q 由结论中的事实主张复核、引用用途与历史案例确定性计算。
- 聚合规则：同一一级分类内按 Δ 降序取前 2 条、第 2 条乘衰减 ρ
  （同簇风险强共现，逐条独立相加会重复计分），跨分类直接求和。
- 融合公式：``logit(P) = w_m·logit(p_model) + w_a·ΣΔ + w_0``。
  当前权重为 (1, 0.1, 0)
- v1 只输出连续概率与分量分解，不输出定级档位（分档阈值需历史分布
  标定，未标定不冒充标定）。
- 三态降级：先验表缺失 → 纯模型；量化评估缺失 → 纯定性增量；
  两者皆缺 → 不产出融合概率。全部确定性、可单测。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from xunjianagent.workflow.types import (
    AssessmentTaskView,
    EvidencePurpose,
    FactClaimReviewResult,
    RiskPointStatus,
    RiskPointView,
    VerificationConclusionView,
)

# 查表层（xunjianagent.risk_hypothesis.risk_prior）必须延迟导入：其包初始化
# 会装载风险假设 live Agent，后者又导入 workflow 包，顶层导入会形成循环。

TOP_K = 2
"""同分类内计入聚合的风险条数上限。"""

DECAY = 0.5
"""同分类内第 2 条起的贡献衰减系数。"""

FUSION_CALIBER = (
    "batch-001 可行性标定（正 91 / 负 343 家）：融合权重 (1,0.1,0)；"
    "先验为双臂对数比 log(P(TAG|问询公司)/P(TAG|未问询公司))，公司级"
    "Jeffreys 平滑 + 分类锚收缩 K=40，绝对量级 >0 偏问询侧；"
    "年报判定阈值 0.4164。该批次标签同时参与权重计算与效果核算，"
    "当前结果用于可行性验证。"
)


@dataclass(frozen=True, slots=True)
class FusionWeights:
    """融合公式的三个系数。"""

    w_model: float = 1.0
    w_risk: float = 0.1
    intercept: float = 0.0


DEFAULT_WEIGHTS = FusionWeights()


@dataclass(frozen=True, slots=True)
class RiskContribution:
    """单条已采信风险在融合中的贡献分解。"""

    risk_point_id: str
    overview: str
    risk_type: str
    primary_category: str | None
    beta: float
    quality: float
    delta: float
    """聚合前的单条贡献 β×q。"""

    aggregated: float
    """聚合后实际计入分类和的量（同分类 top-2 之外的条目为 0）。"""

    matched: bool
    """risk_type 是否命中先验表 TAG 行。"""


@dataclass(frozen=True, slots=True)
class CompositeScore:
    """一次任务的确定性融合结果。"""

    source: str
    """信号来源：model+risk / model / risk / none。"""

    probability: float | None
    """融合问询概率；两源皆缺时为 None。"""

    model_probability: float | None
    """量化评估的原始概率（未融合）。"""

    risk_logit: float
    """风险侧聚合后的对数几率增量合计。"""

    components: tuple[RiskContribution, ...]
    """全部已采信风险的贡献分解（按聚合后计入量降序）。"""

    notes: tuple[str, ...]
    """降级与口径说明（报告须如实展示）。"""

    weights: FusionWeights


def evidence_quality(conclusion: VerificationConclusionView) -> float:
    """从结论的结构化证据字段确定性计算质量系数 q（0~1）。

    ``q = 0.2 + 0.5×supported率 + 0.15×有历史案例 + 0.15×有support引用
    − 0.4×contradicted率``，截断到 [0, 1]。事实主张未经复核（无
    fact_claim_reviews）时 supported/contradicted 率均取 0，即只有基础分
    与引用、案例项。
    """
    reviews = conclusion.fact_claim_reviews
    supported = sum(
        1 for r in reviews if r.result is FactClaimReviewResult.SUPPORTED
    )
    contradicted = sum(
        1 for r in reviews if r.result is FactClaimReviewResult.CONTRADICTED
    )
    n_claims = max(len(reviews), len(conclusion.claims), 1)
    has_case = bool(conclusion.historical_cases)
    has_support_citation = any(
        citation.purpose is EvidencePurpose.SUPPORT
        for citation in conclusion.citations
    )
    quality = (
        0.2
        + 0.5 * (supported / n_claims)
        + 0.15 * has_case
        + 0.15 * has_support_citation
        - 0.4 * (contradicted / n_claims)
    )
    return min(1.0, max(0.0, quality))


def _current_conclusion(risk: RiskPointView) -> VerificationConclusionView | None:
    return risk.conclusions[-1] if risk.conclusions else None


def _risk_contributions(
    task: AssessmentTaskView,
    csv_path: Path | None,
) -> tuple[tuple[RiskContribution, ...], tuple[str, ...]]:
    """计算每条已采信风险的 Δ 并完成分类内聚合。

    返回 (贡献分解, 说明)。先验表缺失时不进入本函数（调用方降级）。
    未命中 TAG 行的 risk_type 使用全局回退权重并各自独立成组（无分类
    可聚，避免未知类型之间互相衰减）。
    """
    from xunjianagent.risk_hypothesis.risk_prior import (
        global_fallback_beta,
        lookup_risk_prior,
    )

    notes: list[str] = []
    fallback_beta: float | None = None
    raw: list[RiskContribution] = []
    for risk in task.risk_points:
        if risk.status is not RiskPointStatus.ACCEPTED:
            continue
        conclusion = _current_conclusion(risk)
        if conclusion is None:
            continue
        entry = lookup_risk_prior(risk.risk_type, csv_path=csv_path)
        if entry is not None:
            beta = entry.beta
            category: str | None = entry.primary_category
            matched = True
        else:
            if fallback_beta is None:
                fallback_beta = global_fallback_beta(csv_path)
            beta = fallback_beta
            category = None
            matched = False
        quality = evidence_quality(conclusion)
        raw.append(
            RiskContribution(
                risk_point_id=risk.risk_point_id,
                overview=risk.overview,
                risk_type=risk.risk_type,
                primary_category=category,
                beta=beta,
                quality=quality,
                delta=beta * quality,
                aggregated=0.0,
                matched=matched,
            ),
        )

    unmatched = [item for item in raw if not item.matched]
    if unmatched:
        notes.append(
            f"{len(unmatched)} 条已采信风险的类型未命中先验表，"
            "已按全局平均权重计入",
        )

    groups: dict[str, list[RiskContribution]] = {}
    for index, item in enumerate(raw):
        key = item.primary_category or f"__solo_{index}"
        groups.setdefault(key, []).append(item)
    aggregated: list[RiskContribution] = []
    for members in groups.values():
        ranked = sorted(members, key=lambda item: item.delta, reverse=True)
        for rank, item in enumerate(ranked):
            factor = DECAY ** rank if rank < TOP_K else 0.0
            aggregated.append(
                RiskContribution(
                    **{**_contribution_fields(item), "aggregated": item.delta * factor},
                ),
            )
    aggregated.sort(key=lambda item: item.aggregated, reverse=True)
    return tuple(aggregated), tuple(notes)


def _contribution_fields(item: RiskContribution) -> dict[str, object]:
    return {
        "risk_point_id": item.risk_point_id,
        "overview": item.overview,
        "risk_type": item.risk_type,
        "primary_category": item.primary_category,
        "beta": item.beta,
        "quality": item.quality,
        "delta": item.delta,
        "aggregated": item.aggregated,
        "matched": item.matched,
    }


def _logit(p: float) -> float:
    p = min(1.0 - 1e-9, max(1e-9, p))
    return math.log(p / (1.0 - p))


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def compute_composite_score(
    task: AssessmentTaskView,
    *,
    csv_path: Path | None = None,
    weights: FusionWeights = DEFAULT_WEIGHTS,
) -> CompositeScore:
    """确定性计算任务的融合问询概率与分量分解。"""
    from xunjianagent.risk_hypothesis.risk_prior import RiskPriorError

    notes: list[str] = [FUSION_CALIBER]
    quantitative = (
        task.quantitative_assessments[0]
        if task.quantitative_assessments
        else None
    )
    model_probability = quantitative.probability if quantitative else None

    contributions: tuple[RiskContribution, ...] = ()
    prior_available = True
    try:
        contributions, prior_notes = _risk_contributions(task, csv_path)
        notes.extend(prior_notes)
    except RiskPriorError as error:
        prior_available = False
        notes.append(f"风险先验权重表不可用，本轮退化为纯模型概率：{error}")

    has_model = model_probability is not None
    has_risk = prior_available and any(
        item.aggregated != 0.0 for item in contributions
    )
    risk_logit = sum(item.aggregated for item in contributions)

    fused_logit: float | None = None
    if has_model:
        fused_logit = weights.w_model * _logit(model_probability)  # type: ignore[arg-type]
        if has_risk:
            fused_logit += weights.w_risk * risk_logit
            source = "model+risk"
        else:
            source = "model"
            if prior_available:
                notes.append("已采信风险未产生净增量，融合分等于模型概率")
    elif has_risk:
        fused_logit = weights.w_risk * risk_logit
        source = "risk"
        notes.append("本轮无量化评估，融合分仅由定性风险增量构成")
    else:
        source = "none"

    if not prior_available and not has_model:
        notes.append("先验表与量化评估均不可用，未产出融合概率")

    if fused_logit is not None:
        fused_logit += weights.intercept
    probability = _sigmoid(fused_logit) if fused_logit is not None else None
    return CompositeScore(
        source=source,
        probability=probability,
        model_probability=model_probability,
        risk_logit=risk_logit,
        components=contributions,
        notes=tuple(notes),
        weights=weights,
    )
