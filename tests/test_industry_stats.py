"""行业统计基准查表模块的验收测试。

对应 .scratch/industry-benchmark/issues/02-industry-stats-module.md。
显式传 csv_path 的用例走 tmp fixture（不污染全局缓存）；
末尾对包内真实基准表做一次冒烟。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from xunjianagent.risk_hypothesis.industry_stats import (
    IndustryBenchmarkError,
    get_company_industry_benchmark,
    get_industry_benchmark_by_name,
    list_industry_report_types,
    query_industry_statistic,
    resolve_metric,
)


def _write_fixture(path: Path) -> None:
    """单行业（应用软件）× 年报，两项指标。"""
    lines = [
        "industry,report_type,metric,n,company_n,mean,median,p25,p75,std",
        "应用软件,年报,d_gross_margin,112,25,0.5,0.4151,0.2809,0.7303,0.2649",
        "应用软件,年报,roe,110,25,6.2,5.1,2.0,8.9,4.4",
    ]
    path.write_text("\n".join(lines), encoding="utf-8-sig")


def test_get_company_benchmark_hits(tmp_path: Path) -> None:
    csv_path = tmp_path / "bench.csv"
    _write_fixture(csv_path)
    benchmark = get_company_industry_benchmark(
        "000004.SZ",  # 000004 → 应用软件
        "年报",
        csv_path=csv_path,
    )
    assert benchmark is not None
    assert benchmark.industry_name == "应用软件"
    assert benchmark.report_type == "年报"
    assert benchmark.company_n == 25
    assert {stat.metric for stat in benchmark.metrics} == {
        "d_gross_margin", "roe",
    }
    gross = benchmark.find("d_gross_margin")
    assert gross is not None
    assert gross.cn_name == "毛利率"
    assert gross.n == 112
    assert gross.median == pytest.approx(0.4151)


def test_get_company_benchmark_misses_without_industry(
    tmp_path: Path,
) -> None:
    csv_path = tmp_path / "bench.csv"
    _write_fixture(csv_path)
    assert get_company_industry_benchmark(
        "999999.SZ", "年报", csv_path=csv_path,
    ) is None


def test_get_benchmark_misses_on_uncovered_report_type(
    tmp_path: Path,
) -> None:
    csv_path = tmp_path / "bench.csv"
    _write_fixture(csv_path)
    assert get_industry_benchmark_by_name(
        "应用软件", "一季报", csv_path=csv_path,
    ) is None
    assert list_industry_report_types(
        "应用软件", csv_path=csv_path,
    ) == ("年报",)


def test_query_statistic_by_cn_and_en_name(tmp_path: Path) -> None:
    csv_path = tmp_path / "bench.csv"
    _write_fixture(csv_path)
    by_cn = query_industry_statistic(
        "应用软件", "毛利率", "年报", csv_path=csv_path,
    )
    by_en = query_industry_statistic(
        "应用软件", "d_gross_margin", "年报", csv_path=csv_path,
    )
    assert by_cn is not None and by_en is not None
    assert by_cn.median == by_en.median
    assert by_cn.cn_name == "毛利率"


def test_query_statistic_unknown_metric(tmp_path: Path) -> None:
    csv_path = tmp_path / "bench.csv"
    _write_fixture(csv_path)
    assert query_industry_statistic(
        "应用软件", "不存在的指标", "年报", csv_path=csv_path,
    ) is None
    assert resolve_metric("毛利率") == "d_gross_margin"
    assert resolve_metric("roe") == "roe"
    assert resolve_metric("xxx") is None


def test_missing_table_raises(tmp_path: Path) -> None:
    with pytest.raises(IndustryBenchmarkError):
        get_industry_benchmark_by_name(
            "应用软件", "年报", csv_path=tmp_path / "absent.csv",
        )


def test_real_benchmark_table_smoke() -> None:
    """包内真实基准表冒烟：000004（应用软件）年报有核心指标读数。"""
    benchmark = get_company_industry_benchmark("000004.SZ", "年报")
    assert benchmark is not None
    assert benchmark.industry_name == "应用软件"
    core = benchmark.core_metrics()
    assert core, "核心指标精选不应为空"
    gross = benchmark.find("d_gross_margin")
    assert gross is not None
    assert gross.n > 0
    assert 0.0 < gross.median < 1.0
