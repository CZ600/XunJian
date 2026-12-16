"""结局核验（回测侧）：样本表 label 对接 + 发函日期窗口核对。

对应 ``.scratch/self-evolution/issues/04``。结局口径（spec"已定决策"）：
样本级 60 天窗口，按 公司×报告期 join ``train_samples_v6_clean.csv``
直接读 ``label``，不自行用发函日期重算；``问询函列表.csv`` 的发函日期
只做窗口核对，核对不一致记告警（``mismatch``），不改写结局。
"""

from __future__ import annotations

import argparse
import csv
import sqlite3
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from scripts.evolution.samples import (
    DEFAULT_SAMPLES_CSV,
    TrainSampleRow,
    load_train_samples,
)
from scripts.evolution.store import (
    DEFAULT_EVOLUTION_DATABASE,
    REPO_ROOT,
    TaskOutcomeRow,
    EvolutionStore,
    WINDOW_CONSISTENT,
    WINDOW_MISMATCH,
)

DEFAULT_LETTERS_CSV = (
    REPO_ROOT / "xunjianagent" / "LightGBM" / "data" / "问询函列表.csv"
)
WINDOW_DAYS = 60
"""与样本表 label 同源的观察窗口长度（披露日起算）。"""


@dataclass(frozen=True, slots=True)
class InquiryLetterRecord:
    """问询函列表.csv 的一行（仅结局核验需要的列）。"""

    secucode: str
    letter_type: str
    sent_date: date
    reply_date: date | None
    year: str


@dataclass(frozen=True, slots=True)
class OutcomeVerification:
    """单次核验结果：样本行、窗口内函与核对结论。"""

    sample: TrainSampleRow
    letters_in_window: tuple[InquiryLetterRecord, ...]
    window_check: str
    window_end: date


def load_inquiry_letters(csv_path: Path) -> list[InquiryLetterRecord]:
    records: list[InquiryLetterRecord] = []
    with open(csv_path, encoding="utf-8-sig", newline="") as handle:
        for raw in csv.DictReader(handle):
            try:
                records.append(
                    InquiryLetterRecord(
                        secucode=str(raw["证券代码"]).strip(),
                        letter_type=str(raw["问询函类型"]).strip(),
                        sent_date=date.fromisoformat(str(raw["发函日期"]).strip()),
                        reply_date=_optional_date(raw.get("回复日期")),
                        year=str(raw.get("年份") or "").strip(),
                    ),
                )
            except (KeyError, TypeError, ValueError):
                continue
    return records


def _optional_date(value: object) -> date | None:
    text = str(value or "").strip()
    return date.fromisoformat(text) if text else None


def find_sample(
    samples: list[TrainSampleRow],
    *,
    secucode: str,
    fy: int,
    report_type: str = "年报",
) -> TrainSampleRow | None:
    """按 公司×报告期 定位样本行；同一键多行时取首行（口径为每键一行）。"""
    for row in samples:
        if (
            row.secucode == secucode
            and row.fy == fy
            and row.report_type == report_type
        ):
            return row
    return None


def verify_outcome(
    *,
    secucode: str,
    fy: int,
    samples: list[TrainSampleRow],
    letters: list[InquiryLetterRecord],
    report_type: str = "年报",
    window_days: int = WINDOW_DAYS,
) -> OutcomeVerification | None:
    """核验结局并做窗口一致性检查；样本缺失返回 None（调用方决定处置）。"""
    sample = find_sample(
        samples,
        secucode=secucode,
        fy=fy,
        report_type=report_type,
    )
    if sample is None:
        return None
    window_end = sample.disclosure_date + timedelta(days=window_days)
    letters_in_window = tuple(
        record
        for record in letters
        if record.secucode == secucode
        and sample.disclosure_date <= record.sent_date <= window_end
    )
    actual_inquired = bool(sample.label)
    consistent = actual_inquired == bool(letters_in_window)
    return OutcomeVerification(
        sample=sample,
        letters_in_window=letters_in_window,
        window_check=WINDOW_CONSISTENT if consistent else WINDOW_MISMATCH,
        window_end=window_end,
    )


def build_outcome_row(
    task_id: str,
    run_kind: str,
    verification: OutcomeVerification,
) -> TaskOutcomeRow:
    """把核验结果转成独立库行；结局证据定位保留样本表原始键。"""
    return TaskOutcomeRow(
        task_id=task_id,
        run_kind=run_kind,
        company_code=verification.sample.secucode,
        benchmark_report_type=verification.sample.report_type,
        benchmark_year=verification.sample.fy,
        actual_inquired=verification.sample.label == 1,
        window_check=verification.window_check,
        outcome_evidence={
            "source": "train_samples_v6_clean",
            "code": verification.sample.code,
            "fy": verification.sample.fy,
            "report_type": verification.sample.report_type,
            "disclosure_date": verification.sample.disclosure_date.isoformat(),
            "label": verification.sample.label,
            "window_end": verification.window_end.isoformat(),
        },
        window_letters=[
            {
                "年份": record.year,
                "问询函类型": record.letter_type,
                "发函日期": record.sent_date.isoformat(),
                "回复日期": (
                    record.reply_date.isoformat() if record.reply_date else None
                ),
            }
            for record in verification.letters_in_window
        ],
    )


def _load_task_basics(workflow_database: Path) -> list[dict[str, Any]]:
    """只读扫描工作流库的任务基准信息（不依赖运行时包的连接管理）。"""
    query = (
        "SELECT task_id, company_code, benchmark_report_type, benchmark_year "
        "FROM assessment_tasks"
    )
    with sqlite3.connect(f"file:{workflow_database}?mode=ro", uri=True) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(query).fetchall()
    return [dict(row) for row in rows]


def run_outcome_collection(
    *,
    workflow_database: Path,
    evolution_database: Path,
    samples_csv: Path,
    letters_csv: Path,
    run_kind: str = "backtest",
) -> list[dict[str, object]]:
    """批量核验一个工作流库中的全部任务并写入独立库，返回核验摘要。"""
    samples = load_train_samples(samples_csv)
    letters = load_inquiry_letters(letters_csv)
    report: list[dict[str, object]] = []
    with EvolutionStore(evolution_database) as store:
        for task in _load_task_basics(workflow_database):
            benchmark_year = task["benchmark_year"]
            verification = verify_outcome(
                secucode=str(task["company_code"]),
                fy=int(benchmark_year) if benchmark_year is not None else 0,
                samples=samples,
                letters=letters,
                report_type=str(task["benchmark_report_type"] or "年报"),
            )
            if verification is None:
                report.append(
                    {
                        "task_id": task["task_id"],
                        "company_code": task["company_code"],
                        "status": "sample_not_found",
                    },
                )
                continue
            store.record_outcome(
                build_outcome_row(str(task["task_id"]), run_kind, verification),
            )
            report.append(
                {
                    "task_id": task["task_id"],
                    "company_code": task["company_code"],
                    "actual_inquired": verification.sample.label == 1,
                    "window_check": verification.window_check,
                    "letters_in_window": len(verification.letters_in_window),
                },
            )
    return report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="结局核验（回测侧）：join 样本表 label 并核对发函日期窗口",
    )
    parser.add_argument(
        "--workflow-db",
        type=Path,
        required=True,
        help="回测运行产生的工作流状态库（只读）",
    )
    parser.add_argument("--evolution-db", type=Path, default=DEFAULT_EVOLUTION_DATABASE)
    parser.add_argument("--samples-csv", type=Path, default=DEFAULT_SAMPLES_CSV)
    parser.add_argument("--letters-csv", type=Path, default=DEFAULT_LETTERS_CSV)
    parser.add_argument("--run-kind", default="backtest")
    return parser


def main() -> None:
    arguments = _parser().parse_args()
    report = run_outcome_collection(
        workflow_database=arguments.workflow_db,
        evolution_database=arguments.evolution_db,
        samples_csv=arguments.samples_csv,
        letters_csv=arguments.letters_csv,
        run_kind=arguments.run_kind,
    )
    for item in report:
        print(f"[结局] {item}")
    mismatches = [
        item for item in report if item.get("window_check") == WINDOW_MISMATCH
    ]
    if mismatches:
        print(
            f"[结局] 告警：{len(mismatches)} 个任务样本标签与发函窗口不一致，"
            "已按样本 label 记录结局，请人工复核。",
        )


if __name__ == "__main__":
    main()
