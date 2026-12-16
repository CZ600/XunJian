"""离线聚合行业统计基准表（供 xunjianagent 两阶段行业基准查询共用）。

从 LightGBM 训练样本集 ``data/train_samples_v5.csv`` 按 行业 × 报告类型
分组，对 ``xunjianagent.risk_hypothesis.industry_stats.BENCHMARK_METRICS``
白名单指标聚合 样本数 / 公司数 / 均值 / 中位数 / P25 / P75 / 标准差，
产出长表 ``xunjianagent/risk_hypothesis/data/industry_benchmark.csv`` 与
口径元数据 ``industry_benchmark.meta.json``。

用法（仓库根目录）::

    uv run python xunjianagent/LightGBM/code/build_industry_benchmark.py

行业口径与 ``risk_hypothesis/data/sw_l1_full_mapping.csv`` 完全一致
（126 个行业名零差异，2026-08-15 实测），聚合键即行业归属查表返回值。
样本为训练样本集（含问询历史样本、非全市场），统计口径声明写入 meta
并在查询层随读数附带，不在此处隐瞒。
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

# 仓库内运行：白名单的权威定义在查询模块，保证聚合与查询永不漂移。
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from xunjianagent.risk_hypothesis.industry_stats import (  # noqa: E402
    BENCHMARK_CALIBER,
    BENCHMARK_METRICS,
)

_DEFAULT_INPUT = (
    Path(__file__).resolve().parents[1] / "data" / "train_samples_v5.csv"
)
_DEFAULT_OUTPUT = (
    _REPO_ROOT
    / "xunjianagent"
    / "risk_hypothesis"
    / "data"
    / "industry_benchmark.csv"
)

_QUANTILES = (0.25, 0.75)


def aggregate_benchmark(
    df: Any,
    metrics: dict[str, Any] | None = None,
) -> Any:
    """按 (industry, report_type) 分组聚合白名单指标统计量。

    ``metrics`` 缺省取权威白名单；每指标先剔除 NaN 再统计，样本数 n
    随指标分别记录。返回长表 DataFrame（列：industry / report_type /
    metric / n / company_n / mean / median / p25 / p75 / std），
    company_n 为组内公司数（组级值，按组内行重复）。
    """
    import pandas as pd

    specs = metrics or BENCHMARK_METRICS
    parts: list[Any] = []
    grouped = df.groupby(
        ["industry", "report_type"],
        dropna=False,
        observed=True,
    )
    for (industry, report_type), group in grouped:
        if not isinstance(industry, str) or not industry.strip():
            continue
        company_n = int(group["code"].nunique())
        for metric, spec in specs.items():
            if metric not in group.columns:
                continue
            series = pd.to_numeric(group[metric], errors="coerce").dropna()
            if series.empty:
                continue
            quantiles = series.quantile(list(_QUANTILES))
            parts.append(
                {
                    "industry": industry.strip(),
                    "report_type": report_type,
                    "metric": metric,
                    "n": int(series.size),
                    "company_n": company_n,
                    "mean": float(series.mean()),
                    "median": float(series.median()),
                    "p25": float(quantiles.loc[0.25]),
                    "p75": float(quantiles.loc[0.75]),
                    "std": float(series.std(ddof=1)) if series.size > 1 else 0.0,
                },
            )
    columns = [
        "industry", "report_type", "metric",
        "n", "company_n", "mean", "median", "p25", "p75", "std",
    ]
    if not parts:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(parts, columns=columns)


def write_meta(
    meta_path: Path,
    *,
    source_file: Path,
    source_rows: int,
    output_rows: int,
    industries: int,
) -> None:
    """写口径元数据（数据版本记录，供人工核对；查询层不依赖）。"""
    meta: dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source_file": source_file.name,
        "source_rows": source_rows,
        "output_rows": output_rows,
        "industries": industries,
        "metrics": sorted(BENCHMARK_METRICS),
        "caliber": BENCHMARK_CALIBER,
    }
    meta_path.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="从 train_samples_v5.csv 聚合行业统计基准表",
    )
    parser.add_argument("--input", type=Path, default=_DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=_DEFAULT_OUTPUT)
    args = parser.parse_args()

    import pandas as pd

    if not args.input.is_file():
        raise SystemExit(f"输入样本表不存在：{args.input}")
    df = pd.read_csv(args.input, encoding="utf-8-sig")
    bench = aggregate_benchmark(df)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    bench.to_csv(
        args.output,
        index=False,
        encoding="utf-8-sig",
        float_format="%.6g",
    )
    write_meta(
        args.output.with_suffix(".meta.json"),
        source_file=args.input,
        source_rows=len(df),
        output_rows=len(bench),
        industries=int(bench["industry"].nunique()) if len(bench) else 0,
    )
    print(
        f"行业统计基准表已生成：{args.output}\n"
        f"  源样本 {len(df)} 行（{df['code'].nunique()} 家公司）"
        f" → {len(bench)} 行统计"
        f"（{bench['industry'].nunique() if len(bench) else 0} 个行业 × "
        f"{len(BENCHMARK_METRICS)} 项指标）",
    )


if __name__ == "__main__":
    main()
