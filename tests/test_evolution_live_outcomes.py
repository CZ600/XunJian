"""live 结局采集器的确定性测试（不访问网络、不调真实模型）。"""

from __future__ import annotations

import sqlite3
from datetime import date
from pathlib import Path

from scripts.evolution.live_outcomes import run_live_outcome_collection
from scripts.evolution.store import EvolutionStore, RUN_KIND_LIVE


def _write_workflow_db(
    path: Path,
    tasks: list[dict[str, object]],
    benchmark_dates: dict[str, str] | None = None,
) -> None:
    connection = sqlite3.connect(path)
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
        """,
    )
    for task in tasks:
        connection.execute(
            "INSERT INTO assessment_tasks VALUES (?, ?, ?, ?)",
            (
                task["task_id"],
                task["company_code"],
                task.get("benchmark_report_type", "年报"),
                task.get("benchmark_year"),
            ),
        )
    for task_id, benchmark_date in (benchmark_dates or {}).items():
        connection.execute(
            "INSERT INTO quantitative_assessments VALUES (?, '年报', ?, '2026-01-01')",
            (task_id, benchmark_date),
        )
    connection.commit()
    connection.close()


def _write_samples_csv(path: Path, rows: list[str]) -> None:
    header = "code,split,fy,report_type,t,label,industry\n"
    path.write_text(header + "\n".join(rows) + "\n", encoding="utf-8-sig")


def _write_letters_csv(path: Path, rows: list[str]) -> None:
    header = "证券代码,公司名,交易所,年份,问询函类型,发函日期,回复日期\n"
    path.write_text(header + "\n".join(rows) + "\n", encoding="utf-8-sig")


def _fixtures(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    workflow_db = tmp_path / "workflow-state.sqlite3"
    samples_csv = tmp_path / "samples.csv"
    letters_csv = tmp_path / "letters.csv"
    evolution_db = tmp_path / "evolution.sqlite3"
    _write_samples_csv(
        samples_csv,
        [
            # 000038.SZ 2021 年报：label=1，披露日 2022-04-30
            "38,Train,2021,年报,2022-04-30,1,制造业",
        ],
    )
    _write_letters_csv(
        letters_csv,
        [
            "000038.SZ,国农科技,SZ,2022,年报问询函,2022-05-20,",
        ],
    )
    return workflow_db, samples_csv, letters_csv, evolution_db


def test_样本口径_窗口关闭后按label入账(tmp_path: Path) -> None:
    workflow_db, samples_csv, letters_csv, evolution_db = _fixtures(tmp_path)
    _write_workflow_db(
        workflow_db,
        [{"task_id": "LIVE-1", "company_code": "000038.SZ", "benchmark_year": 2021}],
    )

    report = run_live_outcome_collection(
        workflow_database=workflow_db,
        evolution_database=evolution_db,
        samples_csv=samples_csv,
        letters_csv=letters_csv,
        today=date(2022, 7, 1),
    )
    assert len(report["recorded"]) == 1
    assert report["recorded"][0]["basis"] == "train_samples_label"

    with EvolutionStore(evolution_db) as store:
        outcome = store.get_outcome("LIVE-1")
        assert outcome is not None
        assert outcome["run_kind"] == RUN_KIND_LIVE
        assert outcome["actual_inquired"] is True
        assert outcome["window_check"] == "consistent"
        assert outcome["outcome_evidence"]["label"] == 1


def test_窗口未关闭跳过并计pending(tmp_path: Path) -> None:
    workflow_db, samples_csv, letters_csv, evolution_db = _fixtures(tmp_path)
    _write_workflow_db(
        workflow_db,
        [{"task_id": "LIVE-1", "company_code": "000038.SZ", "benchmark_year": 2021}],
    )

    report = run_live_outcome_collection(
        workflow_database=workflow_db,
        evolution_database=evolution_db,
        samples_csv=samples_csv,
        letters_csv=letters_csv,
        today=date(2022, 6, 1),  # 窗口止于 2022-06-29，仍未关闭
    )
    assert report["recorded"] == []
    assert len(report["pending"]) == 1
    assert report["pending"][0]["basis"] == "sample_disclosure_date"
    with EvolutionStore(evolution_db) as store:
        assert store.get_outcome("LIVE-1") is None


def test_无样本走静态快照与benchmark_date回退(tmp_path: Path) -> None:
    workflow_db, samples_csv, letters_csv, evolution_db = _fixtures(tmp_path)
    _write_workflow_db(
        workflow_db,
        [
            # 样本表只有 000038.SZ；600900.SH 无样本行
            {
                "task_id": "LIVE-2",
                "company_code": "600900.SH",
                "benchmark_year": 2021,
            },
        ],
        benchmark_dates={"LIVE-2": "2022-04-29"},
    )

    # 年份窗口 2021-2022 内无 600900.SH 函 → 结局未被问询
    report = run_live_outcome_collection(
        workflow_database=workflow_db,
        evolution_database=evolution_db,
        samples_csv=samples_csv,
        letters_csv=letters_csv,
        today=date(2022, 7, 1),
    )
    recorded = report["recorded"]
    assert len(recorded) == 1
    assert recorded[0]["basis"] == "letters_static_snapshot"

    with EvolutionStore(evolution_db) as store:
        outcome = store.get_outcome("LIVE-2")
        assert outcome is not None
        assert outcome["actual_inquired"] is False
        assert outcome["window_check"] == "unchecked"
        assert outcome["outcome_evidence"]["source"] == "letters_static_snapshot"
        assert "静态快照" in outcome["outcome_evidence"]["note"]

    # 快照内有年份窗口函 → 结局被问询（追加一封 2022 年函再采一次）
    _write_letters_csv(
        letters_csv,
        [
            "000038.SZ,国农科技,SZ,2022,年报问询函,2022-05-20,",
            "600900.SH,长江电力,SH,2022,年报问询函,2022-06-10,",
        ],
    )
    run_live_outcome_collection(
        workflow_database=workflow_db,
        evolution_database=evolution_db,
        samples_csv=samples_csv,
        letters_csv=letters_csv,
        today=date(2022, 7, 1),
    )
    with EvolutionStore(evolution_db) as store:
        outcome = store.get_outcome("LIVE-2")
        assert outcome is not None
        assert outcome["actual_inquired"] is True
        assert outcome["window_letters"][0]["发函日期"] == "2022-06-10"


def test_无披露日与无基准年跳过(tmp_path: Path) -> None:
    workflow_db, samples_csv, letters_csv, evolution_db = _fixtures(tmp_path)
    _write_workflow_db(
        workflow_db,
        [
            {
                "task_id": "LIVE-3",
                "company_code": "600900.SH",
                "benchmark_year": None,
            },
            {
                "task_id": "LIVE-4",
                "company_code": "600900.SH",
                "benchmark_year": 2021,
            },
            # 无量化记录也无样本：缺披露日
        ],
    )

    report = run_live_outcome_collection(
        workflow_database=workflow_db,
        evolution_database=evolution_db,
        samples_csv=samples_csv,
        letters_csv=letters_csv,
        today=date(2026, 1, 1),
    )
    assert report["recorded"] == []
    reasons = {item["task_id"]: item["reason"] for item in report["skipped"]}
    assert reasons["LIVE-3"] == "missing_benchmark_year"
    assert reasons["LIVE-4"] == "missing_disclosure_date"


def test_重复采集覆写幂等(tmp_path: Path) -> None:
    workflow_db, samples_csv, letters_csv, evolution_db = _fixtures(tmp_path)
    _write_workflow_db(
        workflow_db,
        [{"task_id": "LIVE-1", "company_code": "000038.SZ", "benchmark_year": 2021}],
    )
    for _ in range(2):
        run_live_outcome_collection(
            workflow_database=workflow_db,
            evolution_database=evolution_db,
            samples_csv=samples_csv,
            letters_csv=letters_csv,
            today=date(2022, 7, 1),
        )
    with EvolutionStore(evolution_db) as store:
        live_rows = store.list_outcomes(run_kind=RUN_KIND_LIVE)
        assert len(live_rows) == 1


def test_基准年缺失时按量化评估披露日推导(tmp_path: Path) -> None:
    """GUI 建任务未填基准年：年报 4 月披露 → fy=披露年-1，推导入账并标注。"""
    workflow_db, samples_csv, letters_csv, evolution_db = _fixtures(tmp_path)
    # 000036.SZ 不在样本表 → 走静态快照；2022-05-20 的函落在窗口 [2023,2024] 外
    _write_workflow_db(
        workflow_db,
        [
            {
                "task_id": "LIVE-9",
                "company_code": "000036.SZ",
                "benchmark_year": None,
            },
        ],
        benchmark_dates={"LIVE-9": "2024-04-29"},
    )

    report = run_live_outcome_collection(
        workflow_database=workflow_db,
        evolution_database=evolution_db,
        samples_csv=samples_csv,
        letters_csv=letters_csv,
        today=date(2026, 1, 1),
    )
    assert [item["reason"] for item in report["skipped"]] == []
    assert len(report["recorded"]) == 1
    entry = report["recorded"][0]
    assert entry["benchmark_year_inferred"] is True
    assert entry["actual_inquired"] is False
    with EvolutionStore(evolution_db) as store:
        row = store.get_outcome("LIVE-9")
        assert row is not None
        assert row["benchmark_year"] == 2023
        assert row["outcome_evidence"]["benchmark_year_inferred"] is True


def test_基准年缺失且年报下半年披露不推导(tmp_path: Path) -> None:
    """延期披露的年报口径有歧义（fy 同年或次年），保守跳过。"""
    workflow_db, samples_csv, letters_csv, evolution_db = _fixtures(tmp_path)
    _write_workflow_db(
        workflow_db,
        [
            {
                "task_id": "LIVE-10",
                "company_code": "000036.SZ",
                "benchmark_year": None,
            },
        ],
        benchmark_dates={"LIVE-10": "2023-11-30"},
    )

    report = run_live_outcome_collection(
        workflow_database=workflow_db,
        evolution_database=evolution_db,
        samples_csv=samples_csv,
        letters_csv=letters_csv,
        today=date(2026, 1, 1),
    )
    assert report["recorded"] == []
    assert (
        report["skipped"][0]["reason"] == "missing_benchmark_year"
    )
