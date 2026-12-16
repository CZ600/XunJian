"""提案生成器的确定性测试（不访问网络、不调真实模型）。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from scripts.evolution.proposals import (
    GeneratorThresholds,
    generate_proposals,
    run_proposal_generation,
)
from scripts.evolution.store import (
    ExperiencePatternRow,
    PROPOSAL_STATUS_DRAFT,
    PROPOSAL_STATUS_REJECTED,
    PROPOSAL_STATUS_SUBMITTED,
    EvolutionStore,
)


def _pattern(
    pattern_key: str,
    *,
    run_kind: str = "backtest",
    occurrence_count: int = 3,
    evidence_task_ids: tuple[str, ...] = ("T1", "T2", "T3"),
    stats: dict[str, Any] | None = None,
) -> ExperiencePatternRow:
    dimension, direction, stage, scope = pattern_key.split("/")
    return ExperiencePatternRow(
        pattern_key=pattern_key,
        dimension=dimension,
        stage=stage,
        run_kind=run_kind,
        occurrence_count=occurrence_count,
        evidence_task_ids=evidence_task_ids,
        stats=stats or {},
    )


def _seed(store: EvolutionStore, patterns: list[ExperiencePatternRow]) -> None:
    store.replace_patterns(patterns)


def test_漏报规则按出口产出语义级提案(tmp_path: Path) -> None:
    with EvolutionStore(tmp_path / "evolution.sqlite3") as store:
        _seed(
            store,
            [
                _pattern("coverage/miss/never_hypothesized/商誉减值"),
                _pattern("coverage/miss/verification_discarded/存货跌价"),
            ],
        )
        report = generate_proposals(store)
        assert len(report["created"]) == 2

        proposals = store.list_proposals()
        by_key = {row["proposal_key"]: row for row in proposals}
        never = by_key[
            "semantic:coverage-miss-never_hypothesized:"
            "coverage/miss/never_hypothesized/商誉减值:backtest"
        ]
        assert never["status"] == PROPOSAL_STATUS_DRAFT
        assert never["content"]["affected_stage"] == "risk_hypothesis"
        assert "人工 PR + 开发 E2E" in never["content"]["suggestion"]
        assert never["evidence"]["occurrence_count"] == 3
        assert never["evidence"]["evidence_task_ids"] == ["T1", "T2", "T3"]
        assert never["evidence"]["source_nature"].startswith("回测样本")

        verification = by_key[
            "semantic:coverage-miss-verification_discarded:"
            "coverage/miss/verification_discarded/存货跌价:backtest"
        ]
        assert verification["content"]["affected_stage"] == "risk_verification"


def test_误报与校准规则产出数据级提案及动作(tmp_path: Path) -> None:
    with EvolutionStore(tmp_path / "evolution.sqlite3") as store:
        _seed(
            store,
            [
                _pattern("coverage/false_alarm/-/存货跌价"),
                _pattern(
                    "calibration/overprediction/report_generation/quantitative_model",
                    stats={"avg_model_probability": 0.9},
                ),
            ],
        )
        report = generate_proposals(store)
        assert len(report["created"]) == 2

        by_key = {row["proposal_key"]: row for row in store.list_proposals()}
        false_alarm = by_key[
            "data:coverage-false-alarm:coverage/false_alarm/-/存货跌价:backtest"
        ]
        assert false_alarm["evidence"]["action"] == "rebuild_risk_prior"

        over = by_key[
            "data:calibration-overprediction:calibration/overprediction/"
            "report_generation/quantitative_model:backtest"
        ]
        assert over["evidence"]["action"] == "fusion_calibration"
        assert over["evidence"]["stats"]["avg_model_probability"] == 0.9


def test_质量规则与阈值不触发(tmp_path: Path) -> None:
    with EvolutionStore(tmp_path / "evolution.sqlite3") as store:
        _seed(
            store,
            [
                _pattern("quality/citation_gap/evidence_tracing/accepted_risk_claims"),
                _pattern("quality/review_gap/risk_verification/accepted_risk_claims"),
                # 计数未达阈值：不产提案
                _pattern(
                    "coverage/miss/never_hypothesized/业绩承诺",
                    occurrence_count=2,
                    evidence_task_ids=("T1", "T2"),
                ),
                # 正向模式：不产提案
                _pattern("coverage/hit/-/商誉减值", occurrence_count=10),
                _pattern(
                    "calibration/correct/report_generation/quantitative_model",
                    occurrence_count=10,
                ),
            ],
        )
        report = generate_proposals(store)
        assert len(report["created"]) == 2
        stages = {
            row["content"]["affected_stage"] for row in store.list_proposals()
        }
        assert stages == {"evidence_tracing", "risk_verification"}

        # 阈值调高后质量模式也不触发
        store2_report = generate_proposals(
            store,
            thresholds=GeneratorThresholds(quality=5),
        )
        assert store2_report["created"] == []


def test_去重幂等与驳回后计数增长翻案(tmp_path: Path) -> None:
    with EvolutionStore(tmp_path / "evolution.sqlite3") as store:
        pattern = _pattern("coverage/miss/never_hypothesized/商誉减值")
        _seed(store, [pattern])

        first = generate_proposals(store)
        assert len(first["created"]) == 1
        # 同模式重复生成：跳过
        second = generate_proposals(store)
        assert second == {"created": [], "skipped": 1}
        assert len(store.list_proposals()) == 1

        # 驳回后计数未增长：仍跳过
        proposal_id = first["created"][0]["proposal_id"]
        store.submit_proposal(proposal_id)
        store.review_proposal(
            proposal_id,
            approved=False,
            note="样本量不足",
        )
        third = generate_proposals(store)
        assert third == {"created": [], "skipped": 1}

        # 计数增长（新任务入账）：允许重新起草
        grown = _pattern(
            "coverage/miss/never_hypothesized/商誉减值",
            occurrence_count=5,
            evidence_task_ids=("T1", "T2", "T3", "T4", "T5"),
        )
        _seed(store, [grown])
        fourth = generate_proposals(store)
        assert len(fourth["created"]) == 1
        assert len(store.list_proposals()) == 2
        assert (
            store.list_proposals()[1]["evidence"]["occurrence_count"] == 5
        )


def test_run生成可直接提交审查(tmp_path: Path) -> None:
    database = tmp_path / "evolution.sqlite3"
    with EvolutionStore(database) as store:
        _seed(store, [_pattern("coverage/miss/never_hypothesized/商誉减值")])
    report = run_proposal_generation(evolution_database=database, submit=True)
    assert len(report["created"]) == 1
    with EvolutionStore(database) as store:
        assert store.list_proposals()[0]["status"] == PROPOSAL_STATUS_SUBMITTED


def test_模式键去重跨run_kind独立(tmp_path: Path) -> None:
    with EvolutionStore(tmp_path / "evolution.sqlite3") as store:
        _seed(
            store,
            [
                _pattern("coverage/false_alarm/-/存货跌价", run_kind="backtest"),
                _pattern("coverage/false_alarm/-/存货跌价", run_kind="live"),
            ],
        )
        report = generate_proposals(store)
        assert len(report["created"]) == 2
        keys = {item["proposal_key"] for item in report["created"]}
        assert len(keys) == 2
        live = [
            row
            for row in store.list_proposals()
            if row["evidence"]["run_kind"] == "live"
        ][0]
        assert live["evidence"]["source_nature"] == "真实任务"
        assert live["status"] == PROPOSAL_STATUS_DRAFT
