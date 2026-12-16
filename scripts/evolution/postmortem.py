"""过程归因器与复盘记录（三维评分 + 漏报阶段归因）。

对应 ``.scratch/self-evolution/issues/06``。三维判定（spec"判定维度"）：
校准、覆盖、质量分开记账，避免把"证据扎实的已采信风险因公司补救而
未被问询"误判为错误。漏报归因沿业务审计记录与风险假设丢弃理由回放
风险生命周期，定位到四个出口之一：从未假设 / 假设被丢弃 / 验证后丢弃 /
溯源打回后丢弃；打回未收敛单独记 ``returned_open``，不与四出口混淆。
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from xunjianagent.risk_hypothesis.risk_prior import normalize_tag_name
from xunjianagent.workflow.types import (
    AssessmentTaskView,
    FactClaimReviewResult,
    RiskPointStatus,
)

from scripts.evolution.reason_diff import CATEGORY_MISS
from scripts.evolution.store import (
    DEFAULT_EVOLUTION_DATABASE,
    PostmortemRow,
    TaskOutcomeRow,
    EvolutionStore,
)

EXIT_NEVER_HYPOTHESIZED = "never_hypothesized"
EXIT_HYPOTHESIS_DISCARDED = "hypothesis_discarded"
EXIT_VERIFICATION_DISCARDED = "verification_discarded"
EXIT_RETURNED_DISCARDED = "returned_discarded"
EXIT_RETURNED_OPEN = "returned_open"
EXIT_OTHER = "other"


@dataclass(frozen=True, slots=True)
class HypothesisFact:
    """归因用的风险假设事实。"""

    hypothesis_id: str
    tag_key: str
    status: str
    discard_reason: str | None


@dataclass(frozen=True, slots=True)
class PointFact:
    """归因用的风险点事实。"""

    risk_point_id: str
    tag_key: str
    status: str
    conclusion_versions: int
    was_returned: bool


def facts_from_view(
    view: AssessmentTaskView,
) -> tuple[list[HypothesisFact], list[PointFact]]:
    """从任务视图提取归因事实（含全部状态，不限于已采信）。"""
    hypotheses = [
        HypothesisFact(
            hypothesis_id=item.hypothesis_id,
            tag_key=normalize_tag_name(item.risk_type or ""),
            status=item.status.value,
            discard_reason=item.discard_reason,
        )
        for item in view.risk_hypotheses
    ]
    points = [
        PointFact(
            risk_point_id=point.risk_point_id,
            tag_key=normalize_tag_name(point.risk_type or ""),
            status=point.status.value,
            conclusion_versions=len(point.conclusions),
            was_returned=_was_returned(view, point.risk_point_id),
        )
        for point in view.risk_points
    ]
    return hypotheses, points


def _was_returned(view: AssessmentTaskView, risk_point_id: str) -> bool:
    return any(
        record.event_type == "risk_point_state_changed"
        and record.object_id == risk_point_id
        and ("returned" in {record.from_code, record.to_code})
        for record in view.audit_records
    )


def attribute_miss(
    tag_key: str,
    hypotheses: list[HypothesisFact],
    points: list[PointFact],
) -> dict[str, object]:
    """对单个漏报标签定位生命周期出口，附可复核证据。"""
    tag_hypotheses = [
        item for item in hypotheses if item.tag_key == tag_key and tag_key
    ]
    tag_points = [item for item in points if item.tag_key == tag_key and tag_key]
    if not tag_hypotheses and not tag_points:
        exit_code = EXIT_NEVER_HYPOTHESIZED
    elif not tag_points:
        exit_code = EXIT_HYPOTHESIS_DISCARDED
    elif all(item.status == RiskPointStatus.DISCARDED.value for item in tag_points):
        if any(item.was_returned or item.conclusion_versions > 1 for item in tag_points):
            exit_code = EXIT_RETURNED_DISCARDED
        else:
            exit_code = EXIT_VERIFICATION_DISCARDED
    elif any(item.status == RiskPointStatus.RETURNED.value for item in tag_points):
        exit_code = EXIT_RETURNED_OPEN
    else:
        exit_code = EXIT_OTHER
    return {
        "tag_key": tag_key,
        "exit": exit_code,
        "evidence": {
            "hypotheses": [
                {
                    "hypothesis_id": item.hypothesis_id,
                    "status": item.status,
                    "discard_reason": item.discard_reason,
                }
                for item in tag_hypotheses
            ],
            "risk_points": [
                {
                    "risk_point_id": item.risk_point_id,
                    "status": item.status,
                    "conclusion_versions": item.conclusion_versions,
                    "was_returned": item.was_returned,
                }
                for item in tag_points
            ],
        },
    }


def _actual_inquired(outcome: "TaskOutcomeRow | dict[str, Any] | None") -> bool | None:
    """兼容独立库行（dict）与内存行（TaskOutcomeRow）两种形态。"""
    if outcome is None:
        return None
    if isinstance(outcome, dict):
        value = outcome.get("actual_inquired")
    else:
        value = outcome.actual_inquired
    return bool(value) if value is not None else None


def build_calibration(
    view: AssessmentTaskView,
    outcome: "TaskOutcomeRow | dict[str, Any] | None",
) -> dict[str, object]:
    """校准维度：量化概率与综合研判对真实结局。"""
    quantitative = (
        view.quantitative_assessments[-1] if view.quantitative_assessments else None
    )
    judgment = view.comprehensive_judgment
    return {
        "actual_inquired": _actual_inquired(outcome),
        "has_quantitative": quantitative is not None,
        "model_probability": (
            quantitative.probability if quantitative is not None else None
        ),
        "model_prediction": (
            quantitative.prediction if quantitative is not None else None
        ),
        "judgment_likelihood": (
            judgment.inquiry_likelihood.value if judgment is not None else None
        ),
        "overall_risk_level": (
            judgment.overall_risk_level.value if judgment is not None else None
        ),
    }


def build_coverage(
    diffs: list[dict[str, object]],
    diff_stats: dict[str, Any] | None = None,
) -> dict[str, object]:
    """覆盖维度：聚合原因比对结果（命中率以真实侧为分母）。"""
    hit = sum(row["category"] == "hit" for row in diffs)
    miss = sum(row["category"] == CATEGORY_MISS for row in diffs)
    false_alarm = sum(row["category"] == "false_alarm" for row in diffs)
    coverage: dict[str, object] = {
        "hit": hit,
        "miss": miss,
        "false_alarm": false_alarm,
        "hit_rate": (hit / (hit + miss)) if (hit + miss) > 0 else None,
    }
    if diff_stats:
        unclassified = list(diff_stats.get("unclassified_predicted") or [])
        coverage["unclassified_predicted_count"] = len(unclassified)
    return coverage


def build_quality(view: AssessmentTaskView) -> dict[str, object]:
    """质量维度：已采信风险点的证据链指标（与结局无关）。"""
    accepted = [
        point
        for point in view.risk_points
        if point.status is RiskPointStatus.ACCEPTED
    ]
    claim_total = 0
    review_counts = {
        result.value: 0 for result in FactClaimReviewResult
    }
    claims_with_citation = 0
    case_count = 0
    version_total = 0
    for point in accepted:
        version_total += len(point.conclusions)
        if not point.conclusions:
            continue
        conclusion = point.conclusions[-1]
        cited_claim_ids = {citation.claim_id for citation in conclusion.citations}
        for claim in conclusion.claims:
            claim_total += 1
            if claim.claim_id in cited_claim_ids:
                claims_with_citation += 1
        for review in conclusion.fact_claim_reviews:
            review_counts[review.result.value] += 1
        case_count += len(conclusion.historical_cases)
    reviewed_total = sum(review_counts.values())
    return {
        "accepted_risk_count": len(accepted),
        "claim_total": claim_total,
        "claims_with_citation": claims_with_citation,
        "citation_coverage": (
            claims_with_citation / claim_total if claim_total else None
        ),
        "reviewed_claim_count": reviewed_total,
        "review_rate": reviewed_total / claim_total if claim_total else None,
        "supported_claim_count": review_counts[
            FactClaimReviewResult.SUPPORTED.value
        ],
        "contradicted_claim_count": review_counts[
            FactClaimReviewResult.CONTRADICTED.value
        ],
        "insufficient_claim_count": review_counts[
            FactClaimReviewResult.INSUFFICIENT.value
        ],
        "historical_case_count": case_count,
        "avg_conclusion_versions": (
            version_total / len(accepted) if accepted else None
        ),
    }


def build_postmortem(
    *,
    view: AssessmentTaskView,
    outcome: "TaskOutcomeRow | dict[str, Any] | None",
    diffs: list[dict[str, object]],
    run_kind: str,
    diff_stats: dict[str, object] | None = None,
) -> PostmortemRow:
    """组装单任务复盘记录（确定性模板摘要，不调模型）。"""
    calibration = build_calibration(view, outcome)
    coverage = build_coverage(diffs, diff_stats)
    quality = build_quality(view)
    hypotheses, points = facts_from_view(view)
    attribution = [
        attribute_miss(str(row["tag_key"]), hypotheses, points)
        for row in diffs
        if row["category"] == CATEGORY_MISS
    ]
    exits = ",".join(
        f"{item['exit']}({item['tag_key']})" for item in attribution
    )
    actual = calibration["actual_inquired"]
    actual_text = (
        "被问询" if actual else ("未被问询" if actual is not None else "结局未知")
    )
    summary = (
        f"复盘 {view.task_id}（{view.company_code} 基准 "
        f"{view.benchmark_report_type}/{view.benchmark_year}）：真实结局{actual_text}；"
        f"覆盖 命中{coverage['hit']}/漏报{coverage['miss']}/误报"
        f"{coverage['false_alarm']}；"
        f"已采信 {quality['accepted_risk_count']} 项风险、"
        f"{quality['claim_total']} 条事实主张"
        f"（引用覆盖 {quality['citation_coverage']}）；"
        f"漏报出口：{exits or '无'}。"
    )
    return PostmortemRow(
        task_id=view.task_id,
        run_kind=run_kind,
        calibration=calibration,
        coverage=coverage,
        quality=quality,
        attribution=attribution,
        summary=summary,
    )


def run_postmortem(
    *,
    view: AssessmentTaskView,
    evolution_database: Path,
    run_kind: str = "backtest",
) -> PostmortemRow:
    """从独立库读取该任务的结局与比对结果，生成复盘并写回。"""
    with EvolutionStore(evolution_database) as store:
        outcome = store.get_outcome(view.task_id)
        diffs = store.list_reason_diffs(view.task_id)
    row = build_postmortem(
        view=view,
        outcome=outcome,
        diffs=diffs,
        run_kind=run_kind,
    )
    with EvolutionStore(evolution_database) as store:
        store.record_postmortem(row)
    return row


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="过程归因与复盘：三维评分 + 漏报阶段归因（确定性，不调模型）",
    )
    parser.add_argument("--workflow-db", type=Path, required=True)
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--evolution-db", type=Path, default=DEFAULT_EVOLUTION_DATABASE)
    parser.add_argument("--run-kind", default="backtest")
    return parser


def main() -> None:
    arguments = _parser().parse_args()
    from xunjianagent.workflow.storage import SQLiteWorkflowStorage

    storage = SQLiteWorkflowStorage(arguments.workflow_db, read_only=True)
    view = storage.get_task(arguments.task_id)
    row = run_postmortem(
        view=view,
        evolution_database=arguments.evolution_db,
        run_kind=arguments.run_kind,
    )
    print(f"[复盘] {row.summary}")


if __name__ == "__main__":
    main()
