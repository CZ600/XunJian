"""提案生成器：模式达阈值后起草改进提案（回路第⑤步，规则式确定性）。

对应 ``.scratch/self-evolution/issues/10``。从 ``experience_patterns`` 逐条
评估，达阈值即起草提案（status=draft）。提案键
``{proposal_type}:{rule}:{pattern_key}:{run_kind}`` 去重：

- 同键存在未终态（draft/submitted）或已流转（approved/applied）提案 → 跳过；
- 同键最新提案已 rejected，但模式计数较提案证据里的计数增长 → 允许重新
  起草（系统变更后新证据可翻案），否则跳过。

提案类型与动作（第四期执行闭环消费）：

- 语义级（semantic）：假设/验证/溯源阶段的目录覆盖与证据标准问题；
  固定走人工 PR + 开发 E2E（AGENTS.md 纪律）。
- 数据级（data）：``rebuild_risk_prior``（先验构成比重算）与
  ``fusion_calibration``（融合权重标定，risk-prior v3 落地前为未实现动作）。
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scripts.evolution.store import (
    DEFAULT_EVOLUTION_DATABASE,
    PROPOSAL_STATUS_REJECTED,
    PROPOSAL_TYPE_DATA,
    PROPOSAL_TYPE_SEMANTIC,
    EvolutionStore,
)

# 漏报阶段出口 → 受影响研判阶段与建议方向。
_MISS_EXIT_TARGETS: dict[str, tuple[str, str]] = {
    "never_hypothesized": (
        "risk_hypothesis",
        "风险假设阶段从未提出该目录的假设，考虑在假设提示词/目录提示中强化覆盖",
    ),
    "hypothesis_discarded": (
        "risk_hypothesis",
        "该目录假设在假设阶段被丢弃，复核丢弃理由是否系统性偏严",
    ),
    "verification_discarded": (
        "risk_verification",
        "该目录风险在验证后被丢弃，复核验证阶段的证据标准是否系统性偏高",
    ),
    "returned_discarded": (
        "evidence_tracing",
        "该目录风险在溯源打回后丢弃，复核溯源阶段的回边与证据要求",
    ),
    "returned_open": (
        "evidence_tracing",
        "该目录风险打回后未收敛，关注溯源阶段的重验闭环",
    ),
    "other": (
        "workflow",
        "该目录漏报无法定位到具体出口，需人工回放任务过程",
    ),
}

_EVIDENCE_TASK_LIMIT = 20


@dataclass(frozen=True, slots=True)
class GeneratorThresholds:
    """各规则触发阈值（模式计数达到即起草）。"""

    miss: int = 3
    false_alarm: int = 3
    calibration: int = 3
    quality: int = 3


def _source_nature(run_kind: str) -> str:
    if run_kind == "live":
        return "真实任务"
    return "回测样本（宽松档，年份/行业分布与真实任务有偏移）"


def _rule_for(pattern: dict[str, Any]) -> str:
    direction = pattern["pattern_key"].split("/")[1]
    if direction == "miss":
        return f"coverage-miss-{pattern['stage']}"
    if direction == "false_alarm":
        return "coverage-false-alarm"
    if direction in ("overprediction", "underprediction"):
        return f"calibration-{direction}"
    return f"quality-{direction}"


def _threshold_for(pattern: dict[str, Any], thresholds: GeneratorThresholds) -> int:
    dimension = pattern["dimension"]
    direction = pattern["pattern_key"].split("/")[1]
    if dimension == "coverage":
        return thresholds.false_alarm if direction == "false_alarm" else thresholds.miss
    if dimension == "calibration":
        return thresholds.calibration
    return thresholds.quality


def _draft_for_pattern(pattern: dict[str, Any]) -> dict[str, Any] | None:
    """把单条模式翻译成提案（标题/问题/建议/类型/动作）；无规则命中返回 None。"""
    pattern_key = pattern["pattern_key"]
    parts = pattern_key.split("/")
    dimension, direction, stage, scope = parts[0], parts[1], parts[2], parts[3]
    run_kind = pattern["run_kind"]
    count = pattern["occurrence_count"]
    nature = _source_nature(run_kind)

    if dimension == "coverage" and direction == "miss":
        target_stage, suggestion = _MISS_EXIT_TARGETS.get(
            stage,
            ("workflow", "漏报缺少复盘归因，先补齐复盘再评估"),
        )
        return {
            "proposal_type": PROPOSAL_TYPE_SEMANTIC,
            "rule": f"coverage-miss-{stage}",
            "content": {
                "title": f"目录「{scope}」漏报集中于出口 {stage}（{count} 次）",
                "problem": (
                    f"{nature}中有 {count} 个任务的目录「{scope}」出现漏报，"
                    f"阶段出口归因为 {stage}。"
                ),
                "suggestion": f"{suggestion}。语义级变更固定走人工 PR + 开发 E2E。",
                "affected_stage": target_stage,
            },
        }

    if dimension == "coverage" and direction == "false_alarm":
        return {
            "proposal_type": PROPOSAL_TYPE_DATA,
            "rule": "coverage-false-alarm",
            "content": {
                "title": f"目录「{scope}」误报集中（{count} 次）",
                "problem": (
                    f"{nature}中有 {count} 个任务采信了目录「{scope}」的风险点，"
                    "但真实问询条目未涉及该目录。"
                ),
                "suggestion": (
                    "复核该目录的先验构成比与假设阶段引用强度，"
                    "重算先验时评估是否下调。"
                ),
                "affected_stage": "risk_hypothesis",
            },
            "action": "rebuild_risk_prior",
        }

    if dimension == "calibration" and direction in ("overprediction", "underprediction"):
        label = "预测偏高（误报方向）" if direction == "overprediction" else "预测偏低（漏报方向）"
        return {
            "proposal_type": PROPOSAL_TYPE_DATA,
            "rule": f"calibration-{direction}",
            "content": {
                "title": f"量化预测{label}（{count} 个任务）",
                "problem": (
                    f"{nature}中有 {count} 个任务的量化预测方向与真实结局相反"
                    f"（{label}）。"
                ),
                "suggestion": (
                    "把这批任务作为融合权重标定的配对样本输入"
                    "（risk-prior v3 stacking 标定）。"
                ),
                "affected_stage": "report_generation",
            },
            "action": "fusion_calibration",
        }

    if dimension == "quality" and direction == "citation_gap":
        return {
            "proposal_type": PROPOSAL_TYPE_SEMANTIC,
            "rule": "quality-citation-gap",
            "content": {
                "title": f"已采信风险主张引用覆盖不足（{count} 个任务）",
                "problem": (
                    f"{nature}中有 {count} 个任务的已采信风险主张引用覆盖率"
                    "低于阈值。"
                ),
                "suggestion": (
                    "复核证据溯源阶段的引用产出标准与工具可用性。"
                    "语义级变更固定走人工 PR + 开发 E2E。"
                ),
                "affected_stage": "evidence_tracing",
            },
        }

    if dimension == "quality" and direction == "review_gap":
        return {
            "proposal_type": PROPOSAL_TYPE_SEMANTIC,
            "rule": "quality-review-gap",
            "content": {
                "title": f"事实主张复核率不足（{count} 个任务）",
                "problem": (
                    f"{nature}中有 {count} 个任务的事实主张复核率低于阈值。"
                ),
                "suggestion": (
                    "复核风险验证阶段的事实主张复核要求与提示词。"
                    "语义级变更固定走人工 PR + 开发 E2E。"
                ),
                "affected_stage": "risk_verification",
            },
        }

    return None  # hit/correct 等正向模式不产提案


def _should_skip(store: EvolutionStore, proposal_key: str, count: int) -> bool:
    """同键去重：未终态/已流转跳过；rejected 且计数未增长也跳过。"""
    existing = store.find_proposals_by_key(proposal_key)
    if not existing:
        return False
    latest = existing[-1]
    if latest["status"] != PROPOSAL_STATUS_REJECTED:
        return True
    recorded = latest["evidence"].get("occurrence_count")
    return recorded is not None and count <= recorded


def generate_proposals(
    store: EvolutionStore,
    *,
    thresholds: GeneratorThresholds | None = None,
) -> dict[str, Any]:
    """扫描全部经验模式起草提案，返回 {created, skipped} 报告。"""
    resolved = thresholds or GeneratorThresholds()
    created: list[dict[str, Any]] = []
    skipped = 0
    for pattern in store.list_patterns():
        draft = _draft_for_pattern(pattern)
        if draft is None:
            continue
        threshold = _threshold_for(pattern, resolved)
        if pattern["occurrence_count"] < threshold:
            continue
        proposal_key = (
            f"{draft['proposal_type']}:{draft['rule']}:"
            f"{pattern['pattern_key']}:{pattern['run_kind']}"
        )
        if _should_skip(store, proposal_key, pattern["occurrence_count"]):
            skipped += 1
            continue
        evidence: dict[str, Any] = {
            "pattern_key": pattern["pattern_key"],
            "run_kind": pattern["run_kind"],
            "occurrence_count": pattern["occurrence_count"],
            "evidence_task_ids": pattern["evidence_task_ids"][:_EVIDENCE_TASK_LIMIT],
            "stats": pattern["stats"],
            "threshold": threshold,
            "source_nature": _source_nature(pattern["run_kind"]),
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        if "action" in draft:
            evidence["action"] = draft["action"]
        proposal_id = store.create_proposal(
            proposal_type=draft["proposal_type"],
            content=draft["content"],
            evidence=evidence,
            proposal_key=proposal_key,
        )
        created.append(
            {"proposal_id": proposal_id, "proposal_key": proposal_key},
        )
    return {"created": created, "skipped": skipped}


def run_proposal_generation(
    *,
    evolution_database: Path = DEFAULT_EVOLUTION_DATABASE,
    thresholds: GeneratorThresholds | None = None,
    submit: bool = False,
) -> dict[str, Any]:
    """生成（可选提交）提案，返回可序列化运行报告。"""
    with EvolutionStore(evolution_database) as store:
        report = generate_proposals(store, thresholds=thresholds)
        if submit:
            for item in report["created"]:
                store.submit_proposal(item["proposal_id"])
        return report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="提案生成器：经验模式达阈值 → improvement_proposals（draft）",
    )
    parser.add_argument("--evolution-db", type=Path, default=DEFAULT_EVOLUTION_DATABASE)
    parser.add_argument(
        "--submit",
        action="store_true",
        help="新建草稿直接提交审查（draft→submitted）",
    )
    parser.add_argument("--miss-threshold", type=int, default=3)
    parser.add_argument("--false-alarm-threshold", type=int, default=3)
    parser.add_argument("--calibration-threshold", type=int, default=3)
    parser.add_argument("--quality-threshold", type=int, default=3)
    return parser


def main() -> None:
    arguments = _parser().parse_args()
    thresholds = GeneratorThresholds(
        miss=arguments.miss_threshold,
        false_alarm=arguments.false_alarm_threshold,
        calibration=arguments.calibration_threshold,
        quality=arguments.quality_threshold,
    )
    report = run_proposal_generation(
        evolution_database=arguments.evolution_db,
        thresholds=thresholds,
        submit=arguments.submit,
    )
    print(f"[提案] 新建 {len(report['created'])} 条，去重跳过 {report['skipped']} 条")
    for item in report["created"]:
        print(f"[提案]   #{item['proposal_id']} {item['proposal_key']}")
    if arguments.submit:
        print("[提案] 新建草稿已提交审查（submitted）")


if __name__ == "__main__":
    main()
