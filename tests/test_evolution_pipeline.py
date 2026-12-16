"""自进化总结管线与每日调度的确定性测试（不访问网络、不调真实模型）。"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from scripts.evolution.postmortem import PostmortemRow
from scripts.evolution.store import ReasonDiffRow
from xunjianagent.evolution.pipeline import (
    TRIGGERED_BY_DAILY,
    TRIGGERED_BY_MANUAL,
    run_evolution_summary,
    summarize_report,
)
from xunjianagent.evolution.scheduler import should_run_today
from xunjianagent.evolution.store import EvolutionStore


def _fixtures(tmp_path: Path) -> dict[str, Path]:
    """构造带一个已关闭窗口 live 任务的输入集。"""
    workflow_db = tmp_path / "workflow-state.sqlite3"
    connection = sqlite3.connect(workflow_db)
    connection.executescript(
        """
        CREATE TABLE assessment_tasks (
            task_id TEXT PRIMARY KEY,
            company_code TEXT NOT NULL,
            benchmark_report_type TEXT NOT NULL DEFAULT '年报',
            benchmark_year INTEGER
        );
        CREATE TABLE quantitative_assessments (
            task_id TEXT NOT NULL,
            report_type TEXT NOT NULL,
            benchmark_date TEXT,
            created_at TEXT NOT NULL,
            PRIMARY KEY (task_id, report_type)
        );
        INSERT INTO assessment_tasks VALUES
            ('LIVE-1', '000038.SZ', '年报', 2021);
        """,
    )
    connection.commit()
    connection.close()

    samples_csv = tmp_path / "samples.csv"
    samples_csv.write_text(
        "code,split,fy,report_type,t,label,industry\n"
        "38,Train,2021,年报,2022-04-30,1,制造业\n",
        encoding="utf-8-sig",
    )
    letters_csv = tmp_path / "letters.csv"
    letters_csv.write_text(
        "证券代码,公司名,交易所,年份,问询函类型,发函日期,回复日期\n"
        "000038.SZ,国农科技,SZ,2022,年报问询函,2022-05-20,\n",
        encoding="utf-8-sig",
    )
    return {
        "workflow_database": workflow_db,
        "samples_csv": samples_csv,
        "letters_csv": letters_csv,
        "evolution_database": tmp_path / "evolution.sqlite3",
    }


def test_总结管线全链路与运行记录(tmp_path: Path) -> None:
    paths = _fixtures(tmp_path)
    report = run_evolution_summary(
        evolution_database=paths["evolution_database"],
        workflow_database=paths["workflow_database"],
        samples_csv=paths["samples_csv"],
        letters_csv=paths["letters_csv"],
        triggered_by=TRIGGERED_BY_MANUAL,
    )
    assert report["status"] == "completed"
    assert report["steps"]["live_outcomes"]["recorded"], "live 结局应入账"

    summary = summarize_report(report)
    assert summary["live_recorded"] == 1
    assert summary["live_pending"] == 0
    assert summary["patterns_total"] == 0  # 无复盘记录 → 无模式
    assert summary["proposals_created"] == 0
    assert summary["status"] == "completed"

    with EvolutionStore(paths["evolution_database"]) as store:
        last = store.last_pipeline_run()
        assert last is not None
        assert last["triggered_by"] == TRIGGERED_BY_MANUAL
        assert last["status"] == "completed"
        assert store.get_outcome("LIVE-1") is not None
        assert last["started_at"][:10] == last["finished_at"][:10]

    # 重复运行：live 结局覆写不重复，新增一条运行记录
    second = run_evolution_summary(
        evolution_database=paths["evolution_database"],
        workflow_database=paths["workflow_database"],
        samples_csv=paths["samples_csv"],
        letters_csv=paths["letters_csv"],
    )
    assert second["status"] == "completed"
    with EvolutionStore(paths["evolution_database"]) as store:
        assert len(store.list_outcomes(run_kind="live")) == 1
        assert store.last_pipeline_run()["run_id"] > last["run_id"]


def test_管线失败记failed不吞运行记录(tmp_path: Path) -> None:
    paths = _fixtures(tmp_path)
    report = run_evolution_summary(
        evolution_database=paths["evolution_database"],
        workflow_database=paths["workflow_database"],
        samples_csv=tmp_path / "missing.csv",  # 触发读取失败
        letters_csv=paths["letters_csv"],
    )
    assert report["status"] == "failed"
    assert report["error"]
    with EvolutionStore(paths["evolution_database"]) as store:
        last = store.last_pipeline_run()
        assert last is not None
        assert last["status"] == "failed"
        # 失败不算成功日：每日调度仍应尝试
        assert store.last_successful_pipeline_run_date() is None


def test_每日判断谓词(tmp_path: Path) -> None:
    evolution_db = tmp_path / "evolution.sqlite3"
    # 从未运行 → 今天该跑
    assert should_run_today(evolution_db, today="2026-08-23") is True

    with EvolutionStore(evolution_db) as store:
        store.record_pipeline_run(
            triggered_by=TRIGGERED_BY_DAILY,
            status="completed",
            started_at="2026-08-23T01:00:00+00:00",
            finished_at="2026-08-23T01:00:05+00:00",
            report={},
        )
        # 今天已成功 → 不再跑；昨天成功 → 该跑
        assert should_run_today(evolution_db, today="2026-08-23") is False
        assert should_run_today(evolution_db, today="2026-08-24") is True

        # failed 记录不占用"今天已总结"
        store.record_pipeline_run(
            triggered_by=TRIGGERED_BY_DAILY,
            status="failed",
            started_at="2026-08-24T01:00:00+00:00",
            finished_at="2026-08-24T01:00:05+00:00",
            report={"error": "x"},
        )
        assert should_run_today(evolution_db, today="2026-08-24") is True


def test_管线聚合出模式与提案提交(tmp_path: Path) -> None:
    """已有结局+复盘数据时，总结管线应产出模式并把新提案提交审查。"""
    paths = _fixtures(tmp_path)
    # 先跑一次让 live 结局入账，再补一份复盘（带 miss 归因），再跑总结。
    run_evolution_summary(
        evolution_database=paths["evolution_database"],
        workflow_database=paths["workflow_database"],
        samples_csv=paths["samples_csv"],
        letters_csv=paths["letters_csv"],
    )
    with EvolutionStore(paths["evolution_database"]) as store:
        store.record_reason_diffs(
            "LIVE-1",
            [
                ReasonDiffRow(
                    task_id="LIVE-1",
                    tag_key="商誉减值",
                    predicted=False,
                    actual=True,
                    category="miss",
                ),
            ],
        )
        store.record_postmortem(
            PostmortemRow(
                task_id="LIVE-1",
                run_kind="live",
                calibration={
                    "actual_inquired": True,
                    "model_prediction": 0,
                    "model_probability": 0.3,
                },
                coverage={"hit": 0, "miss": 1, "false_alarm": 0},
                quality={
                    "claim_total": 4,
                    "citation_coverage": 1.0,
                    "review_rate": 1.0,
                },
                attribution=[
                    {
                        "tag_key": "商誉减值",
                        "exit": "never_hypothesized",
                        "evidence": [],
                    },
                ],
                summary="复盘",
            ),
        )
    report = run_evolution_summary(
        evolution_database=paths["evolution_database"],
        workflow_database=paths["workflow_database"],
        samples_csv=paths["samples_csv"],
        letters_csv=paths["letters_csv"],
    )
    summary = summarize_report(report)
    # 单任务模式计数 1 < 阈值 3：不产提案，但模式已聚合
    assert summary["patterns_total"] >= 1
    assert summary["proposals_created"] == 0
