"""行业统计基准离线聚合的验收测试。

对应 .scratch/industry-benchmark/issues/01-build-benchmark-script.md。
用小 fixture 验证聚合函数的统计量、样本数、公司数与 NaN 剔除，
不依赖真实 train_samples_v5.csv 的精确值。
"""

from __future__ import annotations

import pytest

pytest.importorskip("pandas")

import pandas as pd  # noqa: E402

from xunjianagent.LightGBM.code.build_industry_benchmark import (  # noqa: E402
    aggregate_benchmark,
)
from xunjianagent.risk_hypothesis.industry_stats import BENCHMARK_METRICS  # noqa: E402


def _fixture_df() -> pd.DataFrame:
    """两行业 × 两报告类型；应用软件-年报组毛利率含一条 NaN。"""
    rows = []
    # 应用软件 年报：4 家公司 5 行，毛利率 [0.4, 0.5, None, 0.7, 0.9]
    for code, gm in [
        ("000001", 0.4),
        ("000002", 0.5),
        ("000003", None),
        ("000002", 0.7),
        ("000004", 0.9),
    ]:
        rows.append({
            "code": code,
            "industry": "应用软件",
            "report_type": "年报",
            "d_gross_margin": gm,
            "roe": 10.0,
        })
    # 应用软件 一季报：1 行
    rows.append({
        "code": "000001",
        "industry": "应用软件",
        "report_type": "一季报",
        "d_gross_margin": 0.45,
        "roe": 2.0,
    })
    # 房地产开发 年报：1 行
    rows.append({
        "code": "600001",
        "industry": "房地产开发",
        "report_type": "年报",
        "d_gross_margin": 0.3,
        "roe": 5.0,
    })
    return pd.DataFrame(rows)


def test_aggregate_statistics_and_company_count() -> None:
    bench = aggregate_benchmark(_fixture_df())
    row = bench[
        (bench["industry"] == "应用软件")
        & (bench["report_type"] == "年报")
        & (bench["metric"] == "d_gross_margin")
    ].iloc[0]
    # NaN 剔除后有效样本 4 个
    assert row["n"] == 4
    # 公司数按 code 去重（000002 两期只计一次）
    assert row["company_n"] == 4
    # 有效样本排序 [0.4, 0.5, 0.7, 0.9]；pandas 分位数线性插值
    assert row["median"] == pytest.approx(0.6)
    assert row["mean"] == pytest.approx(0.625)
    assert row["p25"] == pytest.approx(0.475)
    assert row["p75"] == pytest.approx(0.75)
    assert row["std"] == pytest.approx(0.221736, rel=1e-4)


def test_aggregate_covers_all_groups_and_whitelist_only() -> None:
    bench = aggregate_benchmark(_fixture_df())
    groups = set(zip(bench["industry"], bench["report_type"], strict=True))
    assert groups == {
        ("应用软件", "年报"),
        ("应用软件", "一季报"),
        ("房地产开发", "年报"),
    }
    assert set(bench["metric"]).issubset(BENCHMARK_METRICS)
    # 白名单外列（code 等）不进产出
    assert "code" not in bench["metric"].values


def test_aggregate_skips_blank_industry_rows() -> None:
    df = _fixture_df()
    df.loc[len(df)] = {
        "code": "999999",
        "industry": "  ",
        "report_type": "年报",
        "d_gross_margin": 0.5,
        "roe": 1.0,
    }
    bench = aggregate_benchmark(df)
    assert "  " not in set(bench["industry"])
