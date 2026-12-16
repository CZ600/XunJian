"""经验聚合器的确定性测试（不访问网络、不调真实模型）。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from scripts.evolution.aggregate import aggregate_patterns
from scripts.evolution.store import (
    PostmortemRow,
    ReasonDiffRow,
    TaskOutcomeRow,
    EvolutionStore,
    WINDOW_CONSISTENT,
)


def _record_task(
    store: EvolutionStore,
    *,
    task_id: str,
    run_kind: str,
    actual_inquired: bool,
    diffs: list[tuple[str, str]],
    calibration: dict[str, Any] | None = None,
    quality: dict[str, Any] | None = None,
    attribution: list[dict[str, Any]] | None = None,
) -> None:
    """写入一个任务的结局、比对与复盘三件套。"""
    store.record_outcome(
        TaskOutcomeRow(
            task_id=task_id,
            run_kind=run_kind,
            company_code="000038.SZ",
            benchmark_report_type="年报",
            benchmark_year=2021,
            actual_inquired=actual_inquired,
            window_check=WINDOW_CONSISTENT,
        ),
    )
    store.record_reason_diffs(
        task_id,
        [
            ReasonDiffRow(
                task_id=task_id,
                tag_key=tag_key,
                predicted=category != "miss",
                actual=category != "false_alarm",
                category=category,
            )
            for tag_key, category in diffs
        ],
    )
    store.record_postmortem(
        PostmortemRow(
            task_id=task_id,
            run_kind=run_kind,
            calibration=calibration
            or {
                "actual_inquired": actual_inquired,
                "model_prediction": None,
                "model_probability": None,
            },
            coverage={},
            quality=quality
            or {"claim_total": 4, "citation_coverage": 1.0, "review_rate": 1.0},
            attribution=attribution or [],
            summary="测试复盘",
        ),
    )


def _patterns_by_key(store: EvolutionStore) -> dict[str, dict[str, Any]]:
    return {row["pattern_key"]: row for row in store.list_patterns()}


def test_覆盖维度按出口与方向分桶(tmp_path: Path) -> None:
    with EvolutionStore(tmp_path / "evolution.sqlite3") as store:
        _record_task(
            store,
            task_id="T1",
            run_kind="backtest",
            actual_inquired=True,
            diffs=[("商誉减值", "miss"), ("存货跌价", "false_alarm")],
            attribution=[
                {"tag_key": "商誉减值", "exit": "never_hypothesized", "evidence": []},
            ],
        )
        _record_task(
            store,
            task_id="T2",
            run_kind="backtest",
            actual_inquired=True,
            diffs=[("商誉减值", "miss"), ("业绩承诺", "hit")],
            attribution=[
                {"tag_key": "商誉减值", "exit": "never_hypothesized", "evidence": []},
            ],
        )
        _record_task(
            store,
            task_id="T3",
            run_kind="backtest",
            actual_inquired=False,
            diffs=[("商誉减值", "hit")],
        )

        rows = aggregate_patterns(store)
        keyed = {row.pattern_key: row for row in rows}

        miss = keyed["coverage/miss/never_hypothesized/商誉减值"]
        assert miss.occurrence_count == 2
        assert miss.evidence_task_ids == ("T1", "T2")
        assert miss.dimension == "coverage"
        assert miss.stage == "never_hypothesized"

        false_alarm = keyed["coverage/false_alarm/-/存货跌价"]
        assert false_alarm.occurrence_count == 1

        hit = keyed["coverage/hit/-/商誉减值"]
        assert hit.occurrence_count == 1
        assert keyed["coverage/hit/-/业绩承诺"].occurrence_count == 1

        # T3 无复盘：不产生任何模式（除比对桶外无归因），hit 桶仍在
        assert "T3" not in miss.evidence_task_ids


def test_校准维度方向桶与排除口径(tmp_path: Path) -> None:
    with EvolutionStore(tmp_path / "evolution.sqlite3") as store:
        # 漏报方向：预测不问询（0）但实际被问询
        _record_task(
            store,
            task_id="T1",
            run_kind="backtest",
            actual_inquired=True,
            diffs=[],
            calibration={
                "actual_inquired": True,
                "model_prediction": 0,
                "model_probability": 0.22,
            },
        )
        # 误报方向：预测问询（1）但实际未被问询
        _record_task(
            store,
            task_id="T2",
            run_kind="backtest",
            actual_inquired=False,
            diffs=[],
            calibration={
                "actual_inquired": False,
                "model_prediction": 1,
                "model_probability": 0.91,
            },
        )
        # 方向正确
        _record_task(
            store,
            task_id="T3",
            run_kind="backtest",
            actual_inquired=True,
            diffs=[],
            calibration={
                "actual_inquired": True,
                "model_prediction": 1,
                "model_probability": 0.66,
            },
        )
        # 无量化记录：不计入校准维度
        _record_task(
            store,
            task_id="T4",
            run_kind="backtest",
            actual_inquired=True,
            diffs=[],
            calibration={
                "actual_inquired": True,
                "model_prediction": None,
                "model_probability": None,
            },
        )

        rows = aggregate_patterns(store)
        keyed = {(row.pattern_key, row.run_kind): row for row in rows}
        under = keyed[
            ("calibration/underprediction/report_generation/quantitative_model", "backtest")
        ]
        assert under.occurrence_count == 1
        assert under.evidence_task_ids == ("T1",)
        assert under.stats["avg_model_probability"] == 0.22

        over = keyed[
            ("calibration/overprediction/report_generation/quantitative_model", "backtest")
        ]
        assert over.occurrence_count == 1
        assert over.stats["avg_model_probability"] == 0.91

        correct = keyed[
            ("calibration/correct/report_generation/quantitative_model", "backtest")
        ]
        assert correct.evidence_task_ids == ("T3",)


def test_质量维度阈值与run_kind分离(tmp_path: Path) -> None:
    with EvolutionStore(tmp_path / "evolution.sqlite3") as store:
        _record_task(
            store,
            task_id="T1",
            run_kind="backtest",
            actual_inquired=True,
            diffs=[],
            quality={
                "claim_total": 4,
                "citation_coverage": 0.5,
                "review_rate": 1.0,
            },
        )
        _record_task(
            store,
            task_id="T2",
            run_kind="live",
            actual_inquired=True,
            diffs=[],
            quality={
                "claim_total": 4,
                "citation_coverage": 0.75,
                "review_rate": 0.5,
            },
        )
        # 无主张：质量维度不记账
        _record_task(
            store,
            task_id="T3",
            run_kind="backtest",
            actual_inquired=False,
            diffs=[],
            quality={"claim_total": 0, "citation_coverage": None, "review_rate": None},
        )

        rows = aggregate_patterns(store)
        # 模式键不含 run_kind（同一键按 run_kind 分行），键控需带 run_kind
        keyed = {(row.pattern_key, row.run_kind): row for row in rows}

        citation_backtest = keyed[
            (
                "quality/citation_gap/evidence_tracing/accepted_risk_claims",
                "backtest",
            )
        ]
        # T2 引用覆盖率 0.75 < 0.8 但属 live 桶，backtest 桶只含 T1
        assert citation_backtest.evidence_task_ids == ("T1",)

        store.replace_patterns(rows)
        citation_live = store.list_patterns(
            dimension="quality",
            run_kind="live",
        )
        assert len(citation_live) == 2  # citation_gap + review_gap
        review_live = keyed[
            (
                "quality/review_gap/risk_verification/accepted_risk_claims",
                "live",
            )
        ]
        assert review_live.evidence_task_ids == ("T2",)


def test_聚合覆写幂等(tmp_path: Path) -> None:
    with EvolutionStore(tmp_path / "evolution.sqlite3") as store:
        _record_task(
            store,
            task_id="T1",
            run_kind="backtest",
            actual_inquired=True,
            diffs=[("商誉减值", "miss")],
            attribution=[
                {"tag_key": "商誉减值", "exit": "never_hypothesized", "evidence": []},
            ],
        )
        first = aggregate_patterns(store)
        store.replace_patterns(first)
        second = aggregate_patterns(store)
        store.replace_patterns(second)

        assert [row.pattern_key for row in first] == [row.pattern_key for row in second]
        listed = store.list_patterns()
        assert len(listed) == len(second)
        keyed = _patterns_by_key(store)
        assert (
            keyed["coverage/miss/never_hypothesized/商誉减值"]["occurrence_count"] == 1
        )


def test_证据任务上限截断(tmp_path: Path) -> None:
    with EvolutionStore(tmp_path / "evolution.sqlite3") as store:
        for index in range(5):
            _record_task(
                store,
                task_id=f"T{index}",
                run_kind="backtest",
                actual_inquired=True,
                diffs=[("商誉减值", "miss")],
                attribution=[
                    {
                        "tag_key": "商誉减值",
                        "exit": "never_hypothesized",
                        "evidence": [],
                    },
                ],
            )
        rows = aggregate_patterns(store, evidence_limit=3)
        miss = [
            row
            for row in rows
            if row.pattern_key == "coverage/miss/never_hypothesized/商誉减值"
        ][0]
        assert miss.occurrence_count == 5
        assert len(miss.evidence_task_ids) == 3
