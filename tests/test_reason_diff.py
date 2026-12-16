"""原因比对器的确定性测试（不访问网络、不调真实模型）。"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from scripts.evolution.reason_diff import (
    LetterEntry,
    PredictedRisk,
    diff_reasons,
    load_actual_letters,
)
from scripts.evolution.store import EvolutionStore


def _build_case_database(path: Path) -> None:
    """构造含 documents/results 两表的最小案例库（口径同 results.sqlite3）。"""
    with sqlite3.connect(path) as connection:
        connection.executescript(
            """
            CREATE TABLE documents (
                document_id INTEGER PRIMARY KEY,
                company_code TEXT,
                letter_year INTEGER,
                letter_type TEXT
            );
            CREATE TABLE results (
                document_id INTEGER,
                row_index INTEGER,
                company_code TEXT,
                letter_year INTEGER,
                letter_type TEXT,
                primary_type TEXT,
                secondary_type TEXT,
                performance TEXT,
                original_text TEXT
            );
            """,
        )
        connection.executemany(
            "INSERT INTO documents VALUES (?, ?, ?, ?)",
            [
                (101, "000038.SZ", 2022, "年报问询函"),
                (102, "000038.SZ", 2019, "年报问询函"),
                (103, "600001.SH", 2022, "年报问询函"),
            ],
        )
        connection.executemany(
            "INSERT INTO results (document_id, row_index, company_code, "
            "letter_year, secondary_type) VALUES (?, ?, ?, ?, ?)",
            [
                (101, 1, "000038.SZ", 2022, "存货异常"),
                (101, 2, "000038.SZ", 2022, "资金体外循环 / 占用嫌疑"),
                (101, 3, "000038.SZ", 2022, "其他某某事项"),
                (102, 1, "000038.SZ", 2019, "毛利率异动"),
                (103, 1, "600001.SH", 2022, "存货异常"),
            ],
        )


def test_真实侧只取该公司基准窗口函并归一标签(tmp_path: Path) -> None:
    database = tmp_path / "cases.sqlite3"
    _build_case_database(database)
    entries = load_actual_letters(database, secucode="000038.SZ", benchmark_year=2021)
    # 2019 年的函与 600001 的函都不应出现；未归一前含空格斜杠
    assert [entry.tag_key for entry in entries] == [
        "存货异常",
        "资金体外循环/占用嫌疑",
        "其他某某事项",
    ]
    assert entries[0].classified is True
    # "其他某某事项"不在 54 条目录内 → 未归类
    assert entries[2].classified is False


def _predicted(*risk_types: str) -> list[PredictedRisk]:
    return [
        PredictedRisk(
            risk_point_id=f"RISK-{index:03d}",
            risk_type=risk_type,
            tag_key=risk_type,
            classified=True,
        )
        for index, risk_type in enumerate(risk_types, start=1)
    ]


def test_命中漏报误报三类比对() -> None:
    predicted = _predicted("存货异常", "毛利率异动")
    actual = [
        LetterEntry(
            document_id=101,
            row_index=1,
            secondary_type="存货异常",
            tag_key="存货异常",
            classified=True,
        ),
        LetterEntry(
            document_id=101,
            row_index=4,
            secondary_type="资金体外循环/占用嫌疑",
            tag_key="资金体外循环/占用嫌疑",
            classified=True,
        ),
    ]
    diffs, stats = diff_reasons("TASK-DIFF", predicted, actual)
    by_key = {row.tag_key: row for row in diffs}
    assert by_key["存货异常"].category == "hit"
    assert by_key["存货异常"].risk_point_ids == ("RISK-001",)
    assert by_key["存货异常"].letter_refs[0]["row_index"] == 1
    assert by_key["资金体外循环/占用嫌疑"].category == "miss"
    assert by_key["毛利率异动"].category == "false_alarm"
    assert stats["hit"] == 1 and stats["miss"] == 1 and stats["false_alarm"] == 1


def test_未归类预测单独计数不进三类() -> None:
    predicted = [
        PredictedRisk(
            risk_point_id="RISK-001",
            risk_type="某个目录外类型",
            tag_key="某个目录外类型",
            classified=False,
        ),
    ]
    diffs, stats = diff_reasons("TASK-DIFF", predicted, [])
    assert diffs == []
    assert stats["unclassified_predicted"] == ["某个目录外类型"]


def test_空预测与空真实() -> None:
    diffs, stats = diff_reasons("TASK-DIFF", [], [])
    assert diffs == []
    assert stats == {
        "hit": 0,
        "miss": 0,
        "false_alarm": 0,
        "actual_tag_count": 0,
        "predicted_tag_count": 0,
        "unclassified_predicted": [],
    }


def test_比对结果写入独立库(tmp_path: Path) -> None:
    database = tmp_path / "cases.sqlite3"
    _build_case_database(database)
    actual = load_actual_letters(database, secucode="000038.SZ", benchmark_year=2021)
    classified_actual = [entry for entry in actual if entry.classified]
    diffs, _ = diff_reasons(
        "TASK-DIFF",
        _predicted("存货异常"),
        classified_actual,
    )
    with EvolutionStore(tmp_path / "evolution.sqlite3") as store:
        store.record_reason_diffs("TASK-DIFF", diffs)
        stored = store.list_reason_diffs("TASK-DIFF")
    assert {row["category"] for row in stored} == {"hit", "miss"}
