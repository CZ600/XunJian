"""live 结局采集器：对研判主线任务库采集真实结局（run_kind=live）。

对应 ``.scratch/self-evolution/issues/11``（spec 第二期开放问题：live 新函
信源待定，``问询函列表.csv`` 为静态快照）。口径：

- 披露日 ``t`` 优先取样本表该行的 ``t``（权威，同时得到 label）；
  样本表无该公司×报告期时回退任务最新量化评估的 ``benchmark_date``。
- 观察窗口未关闭（今天 < t+60）的任务跳过并计 pending，不入库。
- 样本口径：结局=label，发函窗口只做一致性核对（与回测侧同源逻辑）。
- 静态快照口径：结局=年份窗口 ``[benchmark_year, benchmark_year+1]`` 内
  是否有函，``window_check=unchecked``，证据标注信源局限。
"""

from __future__ import annotations

import argparse
import sqlite3
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from scripts.evolution.outcome import (
    DEFAULT_LETTERS_CSV,
    InquiryLetterRecord,
    build_outcome_row,
    find_sample,
    load_inquiry_letters,
    verify_outcome,
)
from scripts.evolution.samples import (
    DEFAULT_SAMPLES_CSV,
    load_train_samples,
)
from scripts.evolution.store import (
    DEFAULT_EVOLUTION_DATABASE,
    REPO_ROOT,
    RUN_KIND_LIVE,
    TaskOutcomeRow,
    EvolutionStore,
    WINDOW_UNCHECKED,
)

WINDOW_DAYS = 60
_STATIC_SNAPSHOT_NOTE = (
    "信源为静态快照（问询函列表.csv），无法覆盖快照之后的新发函；"
    "live 新函信源待定（spec 第二期开放问题），此结局仅供过渡参考。"
)


def _load_live_tasks(workflow_database: Path) -> list[dict[str, Any]]:
    """只读扫描主线任务库的任务基准信息。"""
    query = (
        "SELECT task_id, company_code, benchmark_report_type, benchmark_year "
        "FROM assessment_tasks"
    )
    with sqlite3.connect(f"file:{workflow_database}?mode=ro", uri=True) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(query).fetchall()
    return [dict(row) for row in rows]


def _latest_benchmark_date(
    workflow_database: Path,
    task_id: str,
) -> date | None:
    """取任务最新量化评估的基准披露日（LightGBM 的时点锚，文本 ISO）。"""
    query = (
        "SELECT benchmark_date FROM quantitative_assessments "
        "WHERE task_id = ? AND benchmark_date IS NOT NULL "
        "ORDER BY created_at DESC LIMIT 1"
    )
    with sqlite3.connect(f"file:{workflow_database}?mode=ro", uri=True) as connection:
        row = connection.execute(query, (task_id,)).fetchone()
    if row is None or not row[0]:
        return None
    try:
        return date.fromisoformat(str(row[0])[:10])
    except ValueError:
        return None


def _infer_benchmark_year(
    benchmark_date: date,
    report_type: str,
) -> int | None:
    """从披露日与报告类型推导会计年度 fy（GUI 建任务未填基准年的回退锚）。

    口径按样本表全量 1.8 万行校准：年报披露在 fy 次年（法定截止 4 月 30，
    1-6 月披露占比 99.96%），半年报/一季报/三季报披露与 fy 同年；年报在
    7-12 月披露属延期特例，口径有歧义，保守不推导。
    """
    if report_type == "年报":
        if benchmark_date.month <= 6:
            return benchmark_date.year - 1
        return None
    if report_type in ("半年报", "一季报", "三季报"):
        return benchmark_date.year
    return None


def _letters_in_year_window(
    letters: list[InquiryLetterRecord],
    *,
    secucode: str,
    benchmark_year: int,
) -> list[InquiryLetterRecord]:
    """按年份窗口匹配函（与原因比对 join 案例库的年份口径一致）。"""
    matched: list[InquiryLetterRecord] = []
    for record in letters:
        if record.secucode != secucode:
            continue
        try:
            letter_year = int(record.year)
        except ValueError:
            continue
        if benchmark_year <= letter_year <= benchmark_year + 1:
            matched.append(record)
    return matched


def _static_snapshot_row(
    *,
    task_id: str,
    company_code: str,
    benchmark_report_type: str,
    benchmark_year: int,
    letters: list[InquiryLetterRecord],
    disclosure_date: date,
    benchmark_year_inferred: bool = False,
) -> TaskOutcomeRow:
    window_end = disclosure_date + timedelta(days=WINDOW_DAYS)
    return TaskOutcomeRow(
        task_id=task_id,
        run_kind=RUN_KIND_LIVE,
        company_code=company_code,
        benchmark_report_type=benchmark_report_type,
        benchmark_year=benchmark_year,
        actual_inquired=bool(letters),
        window_check=WINDOW_UNCHECKED,
        outcome_evidence={
            "source": "letters_static_snapshot",
            "company_code": company_code,
            "fy": benchmark_year,
            "benchmark_year_inferred": benchmark_year_inferred,
            "report_type": benchmark_report_type,
            "disclosure_date": disclosure_date.isoformat(),
            "year_window": [benchmark_year, benchmark_year + 1],
            "window_end": window_end.isoformat(),
            "note": _STATIC_SNAPSHOT_NOTE,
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
            for record in letters
        ],
    )


def run_live_outcome_collection(
    *,
    workflow_database: Path,
    evolution_database: Path = DEFAULT_EVOLUTION_DATABASE,
    samples_csv: Path = DEFAULT_SAMPLES_CSV,
    letters_csv: Path = DEFAULT_LETTERS_CSV,
    today: date | None = None,
) -> dict[str, Any]:
    """采集 live 任务结局写独立库，返回 {recorded, pending, skipped} 报告。"""
    resolved_today = today or date.today()
    samples = load_train_samples(samples_csv)
    letters = load_inquiry_letters(letters_csv)
    recorded: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    with EvolutionStore(evolution_database) as store:
        for task in _load_live_tasks(workflow_database):
            task_id = str(task["task_id"])
            company_code = str(task["company_code"])
            report_type = str(task["benchmark_report_type"] or "年报")
            benchmark_year = (
                int(task["benchmark_year"])
                if task["benchmark_year"] is not None
                else None
            )
            benchmark_year_inferred = False
            if benchmark_year is None:
                # GUI 建任务基准年为空时，用最新量化评估的披露日+报告类型
                # 推导会计年度；无锚可推导才跳过。
                anchor = _latest_benchmark_date(workflow_database, task_id)
                if anchor is not None:
                    benchmark_year = _infer_benchmark_year(anchor, report_type)
                    benchmark_year_inferred = benchmark_year is not None
            if benchmark_year is None:
                skipped.append(
                    {"task_id": task_id, "reason": "missing_benchmark_year"},
                )
                continue

            sample = find_sample(
                samples,
                secucode=company_code,
                fy=benchmark_year,
                report_type=report_type,
            )
            if sample is not None:
                window_end = sample.disclosure_date + timedelta(days=WINDOW_DAYS)
                if resolved_today < window_end:
                    pending.append(
                        {
                            "task_id": task_id,
                            "window_end": window_end.isoformat(),
                            "basis": "sample_disclosure_date",
                        },
                    )
                    continue
                verification = verify_outcome(
                    secucode=company_code,
                    fy=benchmark_year,
                    samples=samples,
                    letters=letters,
                    report_type=report_type,
                )
                if verification is None:  # pragma: no cover - find_sample 已确认存在
                    skipped.append(
                        {"task_id": task_id, "reason": "sample_not_found"},
                    )
                    continue
                store.record_outcome(
                    build_outcome_row(task_id, RUN_KIND_LIVE, verification),
                )
                recorded.append(
                    {
                        "task_id": task_id,
                        "basis": "train_samples_label",
                        "actual_inquired": verification.sample.label == 1,
                        "window_check": verification.window_check,
                        "benchmark_year_inferred": benchmark_year_inferred,
                    },
                )
                continue

            benchmark_date = _latest_benchmark_date(workflow_database, task_id)
            if benchmark_date is None:
                skipped.append(
                    {"task_id": task_id, "reason": "missing_disclosure_date"},
                )
                continue
            window_end = benchmark_date + timedelta(days=WINDOW_DAYS)
            if resolved_today < window_end:
                pending.append(
                    {
                        "task_id": task_id,
                        "window_end": window_end.isoformat(),
                        "basis": "quantitative_benchmark_date",
                    },
                )
                continue
            matched = _letters_in_year_window(
                letters,
                secucode=company_code,
                benchmark_year=benchmark_year,
            )
            store.record_outcome(
                _static_snapshot_row(
                    task_id=task_id,
                    company_code=company_code,
                    benchmark_report_type=report_type,
                    benchmark_year=benchmark_year,
                    letters=matched,
                    disclosure_date=benchmark_date,
                    benchmark_year_inferred=benchmark_year_inferred,
                ),
            )
            recorded.append(
                {
                    "task_id": task_id,
                    "basis": "letters_static_snapshot",
                    "actual_inquired": bool(matched),
                    "window_check": WINDOW_UNCHECKED,
                    "benchmark_year_inferred": benchmark_year_inferred,
                },
            )

    return {
        "workflow_database": str(workflow_database),
        "today": resolved_today.isoformat(),
        "recorded": recorded,
        "pending": pending,
        "skipped": skipped,
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="live 结局采集器：主线任务库 → task_outcomes（run_kind=live）",
    )
    parser.add_argument(
        "--workflow-db",
        type=Path,
        default=REPO_ROOT / "var" / "workflow-state.sqlite3",
        help="研判主线任务状态库（只读）",
    )
    parser.add_argument("--evolution-db", type=Path, default=DEFAULT_EVOLUTION_DATABASE)
    parser.add_argument("--samples-csv", type=Path, default=DEFAULT_SAMPLES_CSV)
    parser.add_argument("--letters-csv", type=Path, default=DEFAULT_LETTERS_CSV)
    parser.add_argument(
        "--today",
        type=date.fromisoformat,
        default=None,
        help="以该日期判断窗口是否关闭（默认今天；测试/回放用）",
    )
    return parser


def main() -> None:
    arguments = _parser().parse_args()
    report = run_live_outcome_collection(
        workflow_database=arguments.workflow_db,
        evolution_database=arguments.evolution_db,
        samples_csv=arguments.samples_csv,
        letters_csv=arguments.letters_csv,
        today=arguments.today,
    )
    print(
        f"[live] 采集 {len(report['recorded'])}，窗口未关闭 {len(report['pending'])}，"
        f"跳过 {len(report['skipped'])}",
    )
    for item in report["recorded"]:
        print(f"[live] 入账 {item}")
    for item in report["pending"]:
        print(f"[live] 待窗口关闭 {item}")
    for item in report["skipped"]:
        print(f"[live] 跳过 {item}")


if __name__ == "__main__":
    main()
