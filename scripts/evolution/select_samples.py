"""回测选样器：从样本表筛 Train×年报样本，与年报索引覆盖取交集。

对应 ``.scratch/self-evolution/issues/02``：正式回测池 = Train 切分 × 年报 ×
有当年索引；池为空时显式报告并输出索引缺口清单（正例全列、负例截断），
直接驱动索引补建（issues/07）。所有口径见 spec"已定决策"。
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from typing import Any
from datetime import datetime, timezone
from pathlib import Path

from scripts.evolution.samples import (
    DEFAULT_SAMPLES_CSV,
    DEFAULT_TOC_DIRECTORY,
    TrainSampleRow,
    load_train_samples,
    scan_annual_index_coverage,
)

CALIBER = {
    "outcome": "train_samples_v6_clean.label（样本级 60 天窗口）",
    "split": "Train",
    "time_mode": "宽松回测（当前案例库与先验）",
    "report_type": "年报",
}


@dataclass(frozen=True, slots=True)
class SelectionReport:
    """选样结果：正式池、入选样本与索引缺口清单。"""

    pool: tuple[TrainSampleRow, ...]
    selected: tuple[TrainSampleRow, ...]
    gaps: tuple[dict[str, object], ...]

    @property
    def pool_is_empty(self) -> bool:
        return not self.pool


def build_backtest_pool(
    samples: list[TrainSampleRow],
    coverage: dict[str, set[int]],
) -> tuple[list[TrainSampleRow], list[dict[str, object]]]:
    """正式池 = Train×年报×有当年年报索引；缺口 = Train×年报×无索引。"""
    annual_train = [
        row
        for row in samples
        if row.split == "Train" and row.report_type == "年报"
    ]
    pool = [
        row
        for row in annual_train
        if row.fy in coverage.get(row.secucode, set())
    ]
    gaps = [
        _gap_entry(row)
        for row in annual_train
        if row.fy not in coverage.get(row.secucode, set())
    ]
    return pool, gaps


def select_stratified(
    pool: list[TrainSampleRow],
    *,
    positives: int,
    negatives: int,
) -> list[TrainSampleRow]:
    """按 label 分层：先正例后负例；层内按披露年轮转、行业分散贪心。"""
    selected: list[TrainSampleRow] = []
    for label_value, quota in ((1, positives), (0, negatives)):
        rows = [row for row in pool if row.label == label_value]
        selected.extend(_round_robin_by_year(rows, quota))
    return selected


def _round_robin_by_year(
    rows: list[TrainSampleRow],
    quota: int,
) -> list[TrainSampleRow]:
    by_year: dict[int, list[TrainSampleRow]] = {}
    for row in rows:
        by_year.setdefault(row.fy, []).append(row)
    years = sorted(by_year)
    picked: list[TrainSampleRow] = []
    seen_industries: set[str] = set()
    while len(picked) < quota and any(by_year.values()):
        progressed = False
        for year in years:
            candidates = by_year.get(year) or []
            if not candidates:
                continue
            # 行业分散：优先取尚未覆盖的行业，避免同年样本挤在同一行业
            chosen = next(
                (row for row in candidates if row.industry not in seen_industries),
                candidates[0],
            )
            picked.append(chosen)
            seen_industries.add(chosen.industry)
            candidates.remove(chosen)
            progressed = True
            if len(picked) >= quota:
                break
        if not progressed:
            break
    return picked


def _gap_entry(row: TrainSampleRow) -> dict[str, object]:
    return {
        "secucode": row.secucode,
        "code": row.code,
        "fy": row.fy,
        "label": row.label,
        "industry": row.industry,
        "disclosure_date": row.disclosure_date.isoformat(),
    }


def build_selection_report(
    pool: list[TrainSampleRow],
    selected: list[TrainSampleRow],
    gaps: list[dict[str, object]],
    *,
    gap_limit: int = 0,
) -> dict[str, Any]:
    """输出落盘结构：口径声明 + 池规模 + 入选清单 + 缺口清单。

    ``gap_limit`` 只作用于负例缺口（正例缺口全列，直接驱动补建优先级）；
    0 表示负例缺口不输出。
    """
    positive_gaps = [gap for gap in gaps if gap["label"] == 1]
    negative_gaps = [gap for gap in gaps if gap["label"] == 0][:gap_limit]
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "caliber": CALIBER,
        "pool_size": len(pool),
        "pool_is_empty": not pool,
        "selected": [_selected_entry(row) for row in selected],
        "index_gaps": {
            "positives": positive_gaps,
            "negatives_truncated": negative_gaps,
            "negative_gap_total": sum(1 for gap in gaps if gap["label"] == 0),
        },
    }


def _selected_entry(row: TrainSampleRow) -> dict[str, object]:
    return {
        "secucode": row.secucode,
        "code": row.code,
        "fy": row.fy,
        "label": row.label,
        "industry": row.industry,
        "disclosure_date": row.disclosure_date.isoformat(),
    }


def run_selection(
    *,
    samples_csv: Path,
    toc_directory: Path,
    positives: int,
    negatives: int,
    gap_limit: int,
    output: Path | None,
) -> dict[str, Any]:
    samples = load_train_samples(samples_csv)
    coverage = scan_annual_index_coverage(toc_directory)
    pool, gaps = build_backtest_pool(samples, coverage)
    selected = select_stratified(pool, positives=positives, negatives=negatives)
    report = build_selection_report(pool, selected, gaps, gap_limit=gap_limit)

    if report["pool_is_empty"]:
        positive_gaps = report["index_gaps"]["positives"]
        print(
            "[选样] 正式回测池为空（Train×年报×索引交集为 0）；"
            f"正例缺口 {len(positive_gaps)} 项，"
            "请先用缺口清单补建 TOC 索引（issues/07）。",
        )
    else:
        print(
            f"[选样] 正式回测池 {report['pool_size']} 项，"
            f"入选正例 {sum(1 for r in selected if r.label == 1)}、"
            f"负例 {sum(1 for r in selected if r.label == 0)}。",
        )
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"[选样] 清单已写入 {output}")
    return report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="回测选样：Train×年报×索引覆盖交集，输出选样与索引缺口清单",
    )
    parser.add_argument("--samples-csv", type=Path, default=DEFAULT_SAMPLES_CSV)
    parser.add_argument("--toc-dir", type=Path, default=DEFAULT_TOC_DIRECTORY)
    parser.add_argument("--positives", type=int, default=20, help="入选正例配额")
    parser.add_argument("--negatives", type=int, default=10, help="入选负例配额")
    parser.add_argument(
        "--gap-limit",
        type=int,
        default=0,
        help="负例缺口截断数量（正例缺口全列）；0 表示不输出负例缺口",
    )
    parser.add_argument("--output", type=Path, default=None, help="选样清单输出路径")
    return parser


def main() -> None:
    arguments = _parser().parse_args()
    run_selection(
        samples_csv=arguments.samples_csv,
        toc_directory=arguments.toc_dir,
        positives=arguments.positives,
        negatives=arguments.negatives,
        gap_limit=arguments.gap_limit,
        output=arguments.output,
    )


if __name__ == "__main__":
    main()
