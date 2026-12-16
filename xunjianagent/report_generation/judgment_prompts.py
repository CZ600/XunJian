"""报告生成 Agent 的提示词与收敛状态投影。"""

from __future__ import annotations

import json
import re
from dataclasses import replace
from typing import Any

from agentscope.message import Msg, UserMsg

from xunjianagent.workflow import AssessmentTaskView, VerificationConclusionView
from xunjianagent.workflow.fusion import (
    CompositeScore,
    RiskContribution,
    compute_composite_score,
)
from xunjianagent.workflow.judgment import matching_quantitative_assessment


SYSTEM_PROMPT = """
你是询鉴的报告生成 Agent。工作流会提供已经收敛的完整研判任务，包括全部
已采信和已丢弃风险、事实证据、来源、历史案例及已有量化评估。

你的唯一职责是形成任务级综合研判，并调用唯一的
submit_comprehensive_judgment 工具提交。你不撰写报告正文；系统会在提交后
根据业务状态确定性生成正式 HTML。自然语言回复没有业务效果。

研判要求：

1. reasoning 第一句必须说明本轮研判基于输入的 report_period_hint（目标报告期），
   如“本报告基于目标公司 2024 年年度报告作出研判”；无该提示时从已采信风险
   的报告引用标题推断，仍无法确定则如实写明未能确认报告期，不得编造。随后解释
   定性风险、证据及其相互关系如何支撑整体判断，不要机械罗列。
2. core_risk_point_ids 只选择输入中明确标为 accepted 的风险点编号；可为空；不得重复，
   不得选择 discarded 风险。集合不表达排名。
3. quantitative_consistency 独立说明量化评估与定性研判是否一致；存在差异时说明
   差异原因，不得编造输入中没有的数据。
4. 除输入中专门提供的风险编号外，不得在文字字段中暴露任务号、修订号、
   事实主张编号、来源身份、内容指纹、数据库字段名等内部标识。
5. 工具校验失败时，根据错误修正参数并在同一次执行中重新提交。首次成功提交后
   阶段立即结束，无需再回复。
6. composite_fusion 提供量化评估与已采信风险的融合结果，供你在
   quantitative_consistency 中说明定性证据与量化信号是否相互印证；components
   按计入量降序。
""".strip()


def workflow_message(task: AssessmentTaskView) -> Msg:
    """投影研判所需业务语义，仅额外暴露风险假设编号。"""

    quantitative = matching_quantitative_assessment(task)
    task_for_fusion = replace(task, quantitative_assessments=(quantitative,))
    citation_titles = [
        citation.title
        for risk in task.risk_points
        for conclusion in risk.conclusions
        for citation in conclusion.citations
    ]
    risks = []
    for risk in task.risk_points:
        payload = _risk_payload(task, risk.risk_point_id)
        payload["risk_point_id"] = risk.risk_point_id
        risks.append(payload)
    return UserMsg(
        name="workflow",
        content=json.dumps(
            {
                "company_code": task.company_code,
                "company_name": task.company_name,
                "report_period_hint": (
                    _benchmark_period_hint(task)
                    or _infer_report_period(citation_titles)
                ),
                "quantitative_assessments": [
                    {
                        "report_type": quantitative.report_type,
                        "probability": quantitative.probability,
                        "threshold": quantitative.threshold,
                        "prediction": quantitative.prediction,
                        "benchmark_date": quantitative.benchmark_date,
                        "top_features": [
                            {
                                "rank": feature.rank,
                                "gain": feature.gain,
                                "cn_name": feature.cn_name,
                                "meaning": feature.meaning,
                            }
                            for feature in quantitative.top_features
                        ],
                    },
                ],
                "composite_fusion": _fusion_payload(
                    compute_composite_score(task_for_fusion),
                ),
                "risks": risks,
            },
            ensure_ascii=False,
        ),
    )


_FUSION_TOP_COMPONENTS = 8
"""投影给报告 Agent 的风险贡献分解条数上限（防 context 膨胀）。"""


def _fusion_payload(score: CompositeScore) -> dict[str, object]:
    """把确定性融合结果投影为报告 Agent 可读的参考信号。"""
    return {
        "source": score.source,
        "probability": _round(score.probability),
        "model_probability": _round(score.model_probability),
        "risk_logit": round(score.risk_logit, 4),
        "components": [
            {
                "risk_point_id": item.risk_point_id,
                "risk_type": item.risk_type,
                "beta": round(item.beta, 4),
                "evidence_quality": round(item.quality, 4),
                "delta": round(item.delta, 4),
                "aggregated": round(item.aggregated, 4),
                "matched": item.matched,
            }
            for item in score.components[:_FUSION_TOP_COMPONENTS]
        ],
    }


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, 4)


def _risk_payload(task: AssessmentTaskView, risk_point_id: str) -> dict[str, object]:
    risk = next(
        item for item in task.risk_points
        if item.risk_point_id == risk_point_id
    )
    current = risk.conclusions[-1] if risk.conclusions else None
    decision_reasons = [
        record.reason
        for record in reversed(task.audit_records)
        if record.object_id == risk_point_id
        and record.event_type == "risk_point_state_changed"
        and record.to_code in {"accepted", "discarded"}
    ][:1]
    return {
        "risk_point_id": risk.risk_point_id,
        "overview": risk.overview,
        "status": risk.status.value,
        "decision_reasons": _clean_reasons(decision_reasons),
        "current_conclusion": _conclusion_payload(current),
    }


def _conclusion_payload(
    conclusion: VerificationConclusionView | None,
) -> dict[str, object] | None:
    if conclusion is None:
        return None
    citations_by_claim_id: dict[str, list[Any]] = {}
    for citation in conclusion.citations:
        citations_by_claim_id.setdefault(citation.claim_id, []).append(citation)
    return {
        "conclusion": conclusion.conclusion,
        "claims": [
            {
                "statement": claim.statement,
                "citations": [
                    {
                        "purpose": citation.purpose.value,
                        "title": citation.title,
                        "page_numbers": list(citation.locator.page_numbers),
                        "quote": citation.quote,
                    }
                    for citation in citations_by_claim_id.get(claim.claim_id, [])
                ],
            }
            for claim in conclusion.claims
        ],
        "historical_cases": [
            {
                "title": case.title,
                "page_numbers": list(case.locator.page_numbers),
                "quote": case.quote,
                "similarity_note": case.similarity_note,
            }
            for case in conclusion.historical_cases
        ],
    }


_INTERNAL_TOKEN_PATTERNS = (
    re.compile(r"\brow_index\b\s*[:=]?\s*\d+", re.IGNORECASE),
    re.compile(r"\bdocument_id\b\s*[:=]?", re.IGNORECASE),
)


def _clean_reasons(raw_reasons: list[str]) -> list[str]:
    cleaned: list[str] = []
    for reason in raw_reasons:
        text = reason
        for pattern in _INTERNAL_TOKEN_PATTERNS:
            text = pattern.sub("", text)
        text = " ".join(text.split()).strip(" ;；,，")
        if text:
            cleaned.append(text)
    return cleaned


_YEAR_REPORT_PATTERN = re.compile(r"(20\d{2})\s*年\s*年?度?\s*报告")


def _benchmark_period_hint(task: AssessmentTaskView) -> str | None:
    if task.benchmark_year is None:
        return None
    if task.benchmark_report_type == "年报":
        return f"{task.benchmark_year - 1} 年度"
    return f"{task.benchmark_year} 年{task.benchmark_report_type}"


def _infer_report_period(titles: list[str]) -> str | None:
    for title in titles:
        match = _YEAR_REPORT_PATTERN.search(title)
        if match:
            return f"{match.group(1)} 年度"
    return None
