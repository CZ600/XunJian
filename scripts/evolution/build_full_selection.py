"""全量回测清单生成：信息库每公司最新年报年 → selection JSON。

对应 ``.scratch/full-backtest-parallel/spec.md``。与 ``select_samples`` 的
分层抽样不同，本脚本服务"把信息库所有公司各跑一遍"的全量口径：扫描 TOC
索引目录（``scan_annual_index_coverage``），每家公司取其有年报索引的最新
财年作为基准披露年；label/行业/披露日能从样本表 join 到就带上（供
``--ingest`` 入账与后续分析），join 不到置 null——运行本身不依赖这些字段。

输出 schema 与 ``select_samples`` 一致（``run_backtest --selection`` 直接
消费）。公司名沿用问询函列表的官方全称口径（``load_company_names``）。

用法：
  uv run python -m scripts.evolution.build_full_selection
  uv run python -m scripts.evolution.build_full_selection --output var/full-selection.json
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scripts.evolution.run_backtest import load_company_names, DEFAULT_LETTERS_CSV
from scripts.evolution.samples import (
    DEFAULT_SAMPLES_CSV,
    DEFAULT_TOC_DIRECTORY,
    REPO_ROOT,
    load_train_samples,
    scan_annual_index_coverage,
)

DEFAULT_OUTPUT = REPO_ROOT / "var" / "full-selection.json"

CALIBER = {
    "outcome": "有样本表行时用 train_samples_v6_clean.label，否则 null",
    "split": "全量（不区分 Train/Test，仅标注来源 split）",
    "time_mode": "宽松回测（当前案例库与先验）",
    "report_type": "年报（每公司取有索引的最新财年）",
    "source": "信息库 TOC 索引目录全量公司",
}


def build_full_selection(
    *,
    toc_directory: Path,
    samples_csv: Path,
    letters_csv: Path,
) -> dict[str, Any]:
    """扫描索引覆盖 → 每公司最新年报年 → 与样本表/函列表 join 输出清单。"""
    coverage = scan_annual_index_coverage(toc_directory)
    if not coverage:
        raise SystemExit(
            f"索引目录为空或不存在：{toc_directory}。先构建索引再生成全量清单。",
        )

    # (secucode, fy) → 样本行（同年多行保留首行；label 同公司同年一致）
    sample_rows: dict[tuple[str, int], Any] = {}
    for row in load_train_samples(samples_csv):
        sample_rows.setdefault((row.secucode, row.fy), row)

    names = load_company_names(letters_csv)
    selected: list[dict[str, Any]] = []
    for secucode in sorted(coverage):
        fy = max(coverage[secucode])
        row = sample_rows.get((secucode, fy))
        selected.append(
            {
                "secucode": secucode,
                "code": row.code if row else str(int(secucode[:6])),
                "company_name": names.get(secucode, secucode),
                "fy": fy,
                "label": row.label if row else None,
                "split": row.split if row else None,
                "industry": row.industry if row else "",
                "disclosure_date": (
                    row.disclosure_date.isoformat() if row else None
                ),
            },
        )

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "caliber": CALIBER,
        "pool_size": len(selected),
        "selected": selected,
        "source": {
            "toc_directory": str(toc_directory),
            "samples_csv": str(samples_csv),
            "letters_csv": str(letters_csv),
        },
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="全量回测清单：信息库每公司最新年报年（run_backtest --selection 直接消费）",
    )
    parser.add_argument("--toc-dir", type=Path, default=DEFAULT_TOC_DIRECTORY)
    parser.add_argument("--samples-csv", type=Path, default=DEFAULT_SAMPLES_CSV)
    parser.add_argument("--letters-csv", type=Path, default=DEFAULT_LETTERS_CSV)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser


def main() -> None:
    arguments = _parser().parse_args()
    report = build_full_selection(
        toc_directory=arguments.toc_dir,
        samples_csv=arguments.samples_csv,
        letters_csv=arguments.letters_csv,
    )
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    with_label = sum(1 for e in report["selected"] if e["label"] is not None)
    by_year: dict[int, int] = {}
    for entry in report["selected"]:
        by_year[entry["fy"]] = by_year.get(entry["fy"], 0) + 1
    print(
        f"[全量清单] 公司 {report['pool_size']} 家，"
        f"有样本表 label 的 {with_label} 家；"
        f"基准年分布 {dict(sorted(by_year.items()))}",
    )
    print(f"[全量清单] 已写入 {arguments.output}")


if __name__ == "__main__":
    main()
