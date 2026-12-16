"""经验聚合器：跨任务把结局/比对/复盘聚合成经验模式（回路第④步）。

对应 ``.scratch/self-evolution/issues/09``。聚合是确定性重算：每次运行全量
读取 ``task_outcomes`` + ``reason_diffs`` + ``postmortems``，按模式键
``{dimension}/{direction}/{stage}/{scope}`` 分桶，经
``EvolutionStore.replace_patterns`` 全量覆写（幂等）。经验按 ``run_kind``
分开统计（spec 已知 trade-off：回测与真实任务分布有偏移）。

分桶口径：

- 覆盖维度：miss 按 目录标签×阶段出口（复盘 attribution 的四出口 +
  returned_open/other；无复盘归因时记 ``-``）、false_alarm/hit 按目录标签。
- 校准维度：量化预测（0/1）对真实结局的方向桶 correct/overprediction/
  underprediction；无量化记录或结局未知的任务不计入。
- 质量维度：引用覆盖率/复核率低于阈值且确有主张的任务 → citation_gap /
  review_gap（与结局无关，spec"判定维度"的质量口径）。
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from scripts.evolution.store import (
    DEFAULT_EVOLUTION_DATABASE,
    ExperiencePatternRow,
    EvolutionStore,
)

DIMENSION_COVERAGE = "coverage"
DIMENSION_CALIBRATION = "calibration"
DIMENSION_QUALITY = "quality"

STAGE_NONE = "-"
STAGE_REPORT_GENERATION = "report_generation"
STAGE_RISK_VERIFICATION = "risk_verification"
STAGE_EVIDENCE_TRACING = "evidence_tracing"

DEFAULT_CITATION_THRESHOLD = 0.8
DEFAULT_REVIEW_THRESHOLD = 1.0
DEFAULT_EVIDENCE_LIMIT = 50

# 教训注入后关联模式新增命中达到该数即标 retire 候选（未起效信号）。
DEFAULT_RETIRE_DELTA_THRESHOLD = 2


class _PatternAccumulator:
    """按（维度/方向/阶段/范围/run_kind）收集证据任务与统计数。

    ``rows()`` 按模式键排序输出，保证聚合结果确定。
    """

    def __init__(self, evidence_limit: int) -> None:
        self._evidence_limit = evidence_limit
        self._buckets: dict[
            tuple[str, str, str, str, str],
            dict[str, Any],
        ] = {}

    def add(
        self,
        *,
        dimension: str,
        direction: str,
        stage: str,
        scope: str,
        run_kind: str,
        task_id: str,
        stat: dict[str, Any],
    ) -> None:
        key = (dimension, direction, stage, scope, run_kind)
        bucket = self._buckets.setdefault(key, {"task_ids": [], "stats": []})
        if task_id not in bucket["task_ids"]:
            bucket["task_ids"].append(task_id)
        bucket["stats"].append(stat)

    def rows(self) -> list[ExperiencePatternRow]:
        result: list[ExperiencePatternRow] = []
        for key, bucket in sorted(self._buckets.items()):
            dimension, direction, stage, scope, run_kind = key
            stats = _summarize_stats(bucket["stats"])
            stats["scope"] = scope
            result.append(
                ExperiencePatternRow(
                    pattern_key=f"{dimension}/{direction}/{stage}/{scope}",
                    dimension=dimension,
                    stage=stage,
                    run_kind=run_kind,
                    occurrence_count=len(bucket["task_ids"]),
                    evidence_task_ids=tuple(
                        bucket["task_ids"][: self._evidence_limit],
                    ),
                    stats=stats,
                ),
            )
        return result


def _summarize_stats(stats: list[dict[str, Any]]) -> dict[str, Any]:
    """把证据任务级统计压成模式级汇总（均值，保留 4 位小数）。"""
    summary: dict[str, Any] = {}
    for name in ("model_probability", "citation_coverage", "review_rate"):
        values = [row[name] for row in stats if name in row]
        if values:
            summary[f"avg_{name}"] = round(sum(values) / len(values), 4)
    return summary


def aggregate_patterns(
    store: EvolutionStore,
    *,
    citation_threshold: float = DEFAULT_CITATION_THRESHOLD,
    review_threshold: float = DEFAULT_REVIEW_THRESHOLD,
    evidence_limit: int = DEFAULT_EVIDENCE_LIMIT,
) -> list[ExperiencePatternRow]:
    """全量重算经验模式。调用方负责 ``replace_patterns`` 覆写入库。"""
    outcomes = {row["task_id"]: row for row in store.list_outcomes()}
    postmortems = {row["task_id"]: row for row in store.list_postmortems()}

    run_kinds: dict[str, str] = {
        task_id: row["run_kind"] for task_id, row in outcomes.items()
    }
    for task_id, postmortem in postmortems.items():
        run_kinds.setdefault(task_id, postmortem["run_kind"])

    accumulator = _PatternAccumulator(evidence_limit)

    # ---- 覆盖维度（原因比对 × 复盘归因出口） ----
    diff_task_ids = {
        task_id
        for task_id in _iter_all_diff_tasks(store)
        if task_id in run_kinds
    }
    for task_id in sorted(set(run_kinds) & (diff_task_ids | set(postmortems))):
        diffs = store.list_reason_diffs(task_id)
        if not diffs:
            continue
        attribution_exits = {
            str(item["tag_key"]): str(item["exit"])
            for item in postmortems.get(task_id, {}).get("attribution", [])
        }
        for diff in diffs:
            tag_key = str(diff["tag_key"])
            category = str(diff["category"])
            if category == "miss":
                accumulator.add(
                    dimension=DIMENSION_COVERAGE,
                    direction="miss",
                    stage=attribution_exits.get(tag_key, STAGE_NONE),
                    scope=tag_key,
                    run_kind=run_kinds[task_id],
                    task_id=task_id,
                    stat={},
                )
            elif category in ("false_alarm", "hit"):
                accumulator.add(
                    dimension=DIMENSION_COVERAGE,
                    direction=category,
                    stage=STAGE_NONE,
                    scope=tag_key,
                    run_kind=run_kinds[task_id],
                    task_id=task_id,
                    stat={},
                )

    # ---- 校准维度（量化预测 0/1 对真实结局） ----
    for task_id in sorted(postmortems):
        calibration = postmortems[task_id]["calibration"]
        prediction = calibration.get("model_prediction")
        actual = calibration.get("actual_inquired")
        if prediction is None or actual is None:
            # 无量化记录或结局未知：校准维度不记账（spec 判定维度口径）。
            continue
        if bool(prediction) is bool(actual):
            direction = "correct"
        elif bool(prediction):
            direction = "overprediction"
        else:
            direction = "underprediction"
        probability = calibration.get("model_probability")
        accumulator.add(
            dimension=DIMENSION_CALIBRATION,
            direction=direction,
            stage=STAGE_REPORT_GENERATION,
            scope="quantitative_model",
            run_kind=run_kinds[task_id],
            task_id=task_id,
            stat={"model_probability": probability}
            if probability is not None
            else {},
        )

    # ---- 质量维度（证据链指标，与结局无关） ----
    for task_id in sorted(postmortems):
        quality = postmortems[task_id]["quality"]
        if not quality.get("claim_total"):
            continue
        citation_coverage = quality.get("citation_coverage")
        if citation_coverage is not None and citation_coverage < citation_threshold:
            accumulator.add(
                dimension=DIMENSION_QUALITY,
                direction="citation_gap",
                stage=STAGE_EVIDENCE_TRACING,
                scope="accepted_risk_claims",
                run_kind=run_kinds[task_id],
                task_id=task_id,
                stat={"citation_coverage": citation_coverage},
            )
        review_rate = quality.get("review_rate")
        if review_rate is not None and review_rate < review_threshold:
            accumulator.add(
                dimension=DIMENSION_QUALITY,
                direction="review_gap",
                stage=STAGE_RISK_VERIFICATION,
                scope="accepted_risk_claims",
                run_kind=run_kinds[task_id],
                task_id=task_id,
                stat={"review_rate": review_rate},
            )

    return accumulator.rows()


def _iter_all_diff_tasks(store: EvolutionStore) -> set[str]:
    """枚举有原因比对记录的任务（无独立清单接口，按结局/复盘任务查）。"""
    task_ids: set[str] = set()
    for outcome in store.list_outcomes():
        if store.list_reason_diffs(outcome["task_id"]):
            task_ids.add(outcome["task_id"])
    for postmortem in store.list_postmortems():
        if store.get_outcome(postmortem["task_id"]) is None and (
            store.list_reason_diffs(postmortem["task_id"])
        ):
            task_ids.add(postmortem["task_id"])
    return task_ids


def evaluate_lesson_retire_candidates(
    store: EvolutionStore,
    *,
    delta_threshold: int = DEFAULT_RETIRE_DELTA_THRESHOLD,
) -> list[int]:
    """评估 active 记忆条目的 retire 候选（教训效果跟踪）。

    判定口径（memory-and-skill-evolution spec"已定决策·效果跟踪"）：条目
    批准时记录的模式计数基准（``evidence.approved_occurrence_count``）与
    当前聚合计数之差 ≥ ``delta_threshold``，说明教训注入后该模式仍在持续
    命中新任务（未起效）→ 标候选回审查台人工决定退休。候选只是标记，
    退休仍须人工；模式已消失（聚合覆写后不存在）视为计数 0，候选清除。
    """
    candidate_ids: list[int] = []
    for lesson in store.list_lessons(status="active"):
        approved_count = lesson["evidence"].get("approved_occurrence_count")
        if approved_count is None:
            continue
        current = 0
        matches = store.list_patterns(
            pattern_key=lesson["pattern_key"],
            run_kind=lesson["run_kind"],
        )
        if matches:
            current = int(matches[0]["occurrence_count"])
        if current - int(approved_count) >= delta_threshold:
            candidate_ids.append(lesson["lesson_id"])
    store.mark_retire_candidates(candidate_ids)
    return candidate_ids


def run_aggregation(
    *,
    evolution_database: Path = DEFAULT_EVOLUTION_DATABASE,
    citation_threshold: float = DEFAULT_CITATION_THRESHOLD,
    review_threshold: float = DEFAULT_REVIEW_THRESHOLD,
    evidence_limit: int = DEFAULT_EVIDENCE_LIMIT,
) -> dict[str, Any]:
    """聚合并覆写入库，返回可序列化运行报告。"""
    with EvolutionStore(evolution_database) as store:
        rows = aggregate_patterns(
            store,
            citation_threshold=citation_threshold,
            review_threshold=review_threshold,
            evidence_limit=evidence_limit,
        )
        store.replace_patterns(rows)
        retire_candidates = evaluate_lesson_retire_candidates(store)
        by_dimension: dict[str, int] = {}
        by_run_kind: dict[str, int] = {}
        for row in rows:
            by_dimension[row.dimension] = by_dimension.get(row.dimension, 0) + 1
            by_run_kind[row.run_kind] = by_run_kind.get(row.run_kind, 0) + 1
        return {
            "patterns_total": len(rows),
            "by_dimension": by_dimension,
            "by_run_kind": by_run_kind,
            "lesson_retire_candidates": len(retire_candidates),
            "calibers": {
                "citation_threshold": citation_threshold,
                "review_threshold": review_threshold,
                "evidence_limit": evidence_limit,
            },
        }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="经验聚合器：结局/比对/复盘 → experience_patterns（全量覆写）",
    )
    parser.add_argument("--evolution-db", type=Path, default=DEFAULT_EVOLUTION_DATABASE)
    parser.add_argument(
        "--citation-threshold",
        type=float,
        default=DEFAULT_CITATION_THRESHOLD,
        help="引用覆盖率低于该阈值记 citation_gap（默认 0.8）",
    )
    parser.add_argument(
        "--review-threshold",
        type=float,
        default=DEFAULT_REVIEW_THRESHOLD,
        help="复核率低于该阈值记 review_gap（默认 1.0）",
    )
    parser.add_argument(
        "--evidence-limit",
        type=int,
        default=DEFAULT_EVIDENCE_LIMIT,
        help="每条模式保留的证据任务上限（默认 50）",
    )
    return parser


def main() -> None:
    arguments = _parser().parse_args()
    report = run_aggregation(
        evolution_database=arguments.evolution_db,
        citation_threshold=arguments.citation_threshold,
        review_threshold=arguments.review_threshold,
        evidence_limit=arguments.evidence_limit,
    )
    print(f"[聚合] 经验模式共 {report['patterns_total']} 条")
    for dimension, count in sorted(report["by_dimension"].items()):
        print(f"[聚合]   {dimension}: {count}")
    for run_kind, count in sorted(report["by_run_kind"].items()):
        print(f"[聚合]   run_kind={run_kind}: {count}")
    print(f"[聚合] 已覆写 {arguments.evolution_db}")


if __name__ == "__main__":
    main()
