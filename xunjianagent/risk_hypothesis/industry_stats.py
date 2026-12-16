"""同行业统计基准查表（规划者前置信号与验证阶段工具共用的单一事实源）。

读取 ``data/industry_benchmark.csv``（由
``xunjianagent/LightGBM/code/build_industry_benchmark.py`` 离线聚合生成，
长表列：industry / report_type / metric / n / company_n / mean / median /
p25 / p75 / std；UTF-8 BOM），配合 ``industry.find_industry`` 的行业归属
按 (行业, 报告类型) 取统计摘要。模式对齐 ``industry.py``：惰性加载 +
模块级缓存，显式传入路径（测试用）不污染全局缓存；查不到返回 None，
表缺失/读表异常抛 ``IndustryBenchmarkError``，由调用方观测降级。

指标白名单的中文名与 ``tools/inquiry_prediction.py`` 术语表措辞一致，
保证行业基准读数、LightGBM 贡献度、提示词三处术语统一。
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from xunjianagent.risk_hypothesis.industry import find_industry

_BENCHMARK_PATH = (
    Path(__file__).parent / "data" / "industry_benchmark.csv"
)

_BENCHMARK_CACHE: dict[tuple[str, str], dict[str, "MetricStat"]] | None = None


class IndustryBenchmarkError(RuntimeError):
    """行业统计基准表缺失或不可读。"""


@dataclass(frozen=True, slots=True)
class MetricSpec:
    """行业基准指标白名单条目（聚合与查询共用的权威定义）。"""

    metric: str
    """train_samples_v5.csv 中的特征列名。"""

    cn_name: str
    """中文指标名（与 LightGBM 术语表措辞一致）。"""

    meaning: str
    """指标含义。"""


BENCHMARK_METRICS: dict[str, MetricSpec] = {
    spec.metric: spec
    for spec in (
        # —— 盈利与回报 ——
        MetricSpec("roa", "总资产收益率(ROA)", "净利润 / 总资产。"),
        MetricSpec("roe", "净资产收益率(ROE)", "净利润 / 净资产。"),
        MetricSpec("d_gross_margin", "毛利率", "反映主业盈利能力。"),
        MetricSpec("net_profit_yoy", "净利润同比", "净利润同比变化率。"),
        MetricSpec("net_profit_qoq", "净利润环比", "净利润环比变化率。"),
        MetricSpec("net_profit_yoy_growth", "净利润同比加速度", "净利润同比增速的变化，反映盈利动量。"),
        MetricSpec("revenue_yoy_growth", "营收同比增速", "营业收入同比增速。"),
        MetricSpec("total_revenue_yoy", "营收同比", "营业总收入同比变化率。"),
        MetricSpec("total_revenue_qoq", "营收环比", "营业总收入环比变化率。"),
        MetricSpec("operating_cash_flow_yoy", "经营现金流同比", "经营活动现金流量净额的同比变化率。"),
        MetricSpec("profit_cf_gap", "利润与现金流缺口", "净利润与经营现金流的差，缺口大说明利润含金量低。"),
        # —— 杠杆与偿债 ——
        MetricSpec("debt_to_assets_ratio", "资产负债率", "总负债 / 总资产，衡量财务杠杆与偿债压力。"),
        MetricSpec("d_debt_ratio_precise", "精确资产负债率", "总负债 / 总资产的附注口径精确重算值。"),
        MetricSpec("d_int_debt_ratio", "有息负债率", "有息负债占比。"),
        MetricSpec("d_cash_to_stl", "货币资金/短期借款", "短期偿债能力的现金覆盖度。"),
        # —— 费用与研发 ——
        MetricSpec("d_3fees_ratio", "三费占比率", "销售、管理、财务三项费用占营收比。"),
        MetricSpec("d_rd_intensity", "研发强度", "研发费用 / 营收。"),
        # —— 资产质量与减值 ——
        MetricSpec("d_goodwill_to_equity", "商誉占净资产比", "商誉 / 净资产，比值高则商誉减值风险大。"),
        MetricSpec("d_goodwill_to_assets", "商誉占总资产比", "商誉 / 总资产。"),
        MetricSpec("d_ar_to_revenue", "应收账款占营收比", "应收账款 / 营业收入，比值高说明收入依赖赊销。"),
        MetricSpec("d_ar_turnover", "应收账款周转率", "反映应收账款周转效率。"),
        MetricSpec("d_inv_turnover", "存货周转率", "反映存货周转效率。"),
        MetricSpec("d_total_impairment", "减值损失合计", "各类减值损失总和。"),
        MetricSpec("ak_accounts_receivable_yoy", "应收账款同比", "应收账款同比变化率。"),
        MetricSpec("ak_inventory_yoy", "存货同比", "存货同比变化率。"),
        MetricSpec("ak_goodwill_yoy", "商誉同比", "商誉同比变化率。"),
        MetricSpec("ak_monetary_cap_yoy", "货币资金同比", "货币资金同比变化率。"),
        MetricSpec("ak_short_term_loan_yoy", "短期借款同比", "短期借款同比变化率。"),
        MetricSpec("ak_total_assets_yoy", "总资产同比", "总资产同比变化率。"),
        # —— 估值 ——
        MetricSpec("pe_ratio", "市盈率", "股价 / 每股收益。"),
        MetricSpec("pb_ratio", "市净率", "股价 / 每股净资产。"),
    )
}

# 前置注入规划者的核心指标精选：覆盖盈利、成长、杠杆、资产质量四类
# 高风险相关读数，控制在 10 项以内避免 context 膨胀。
CORE_METRICS: tuple[str, ...] = (
    "d_gross_margin",
    "net_profit_yoy",
    "revenue_yoy_growth",
    "roe",
    "debt_to_assets_ratio",
    "d_goodwill_to_assets",
    "d_ar_to_revenue",
    "operating_cash_flow_yoy",
    "d_3fees_ratio",
    "ak_inventory_yoy",
)

BENCHMARK_CALIBER = (
    "由 LightGBM 训练样本集（train_samples_v5，含问询历史样本，非全市场）"
    "按行业×报告类型聚合；样本数与公司数随统计附带，样本过少时仅供参考"
)


@dataclass(frozen=True, slots=True)
class MetricStat:
    """单指标的同行业统计读数。"""

    metric: str
    cn_name: str
    meaning: str
    n: int
    """参与该指标统计的样本数（NaN 已剔除）。"""

    company_n: int
    """该行业分组的公司数。"""

    mean: float
    median: float
    p25: float
    p75: float
    std: float


@dataclass(frozen=True, slots=True)
class IndustryBenchmark:
    """一个 (行业, 报告类型) 分组的统计基准。"""

    industry_name: str
    report_type: str
    company_n: int
    metrics: tuple[MetricStat, ...]

    def core_metrics(self) -> tuple[MetricStat, ...]:
        """按 CORE_METRICS 顺序取核心指标（缺失项跳过）。"""
        by_metric = {stat.metric: stat for stat in self.metrics}
        return tuple(
            by_metric[name]
            for name in CORE_METRICS
            if name in by_metric
        )

    def find(self, metric: str) -> MetricStat | None:
        """按英文列名取单指标统计。"""
        return next(
            (stat for stat in self.metrics if stat.metric == metric),
            None,
        )


def resolve_metric(name: str) -> str | None:
    """把英文列名或中文名解析为白名单英文列名；未知返回 None。"""
    text = name.strip()
    if text in BENCHMARK_METRICS:
        return text
    for spec in BENCHMARK_METRICS.values():
        if spec.cn_name == text:
            return spec.metric
    return None


def _load_benchmark(
    csv_path: Path,
) -> dict[tuple[str, str], dict[str, MetricStat]]:
    """惰性加载基准长表并按 (行业, 报告类型) 建索引。"""
    if not csv_path.is_file():
        raise IndustryBenchmarkError(f"行业统计基准表不存在：{csv_path}")
    groups: dict[tuple[str, str], dict[str, MetricStat]] = {}
    try:
        with open(csv_path, encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                industry = (row.get("industry") or "").strip()
                report_type = (row.get("report_type") or "").strip()
                metric = (row.get("metric") or "").strip()
                if not industry or not report_type or not metric:
                    continue
                spec = BENCHMARK_METRICS.get(metric)
                if spec is None:
                    continue
                try:
                    company_n = int(row.get("company_n") or 0)
                    stat = MetricStat(
                        metric=metric,
                        cn_name=spec.cn_name,
                        meaning=spec.meaning,
                        n=int(row.get("n") or 0),
                        company_n=company_n,
                        mean=float(row.get("mean") or 0.0),
                        median=float(row.get("median") or 0.0),
                        p25=float(row.get("p25") or 0.0),
                        p75=float(row.get("p75") or 0.0),
                        std=float(row.get("std") or 0.0),
                    )
                except (TypeError, ValueError):
                    continue
                groups.setdefault(
                    (industry, report_type), {},
                )[metric] = stat
    except (OSError, csv.Error) as error:
        raise IndustryBenchmarkError(
            f"行业统计基准表读取失败：{type(error).__name__}: {error}",
        ) from error
    return groups


def _cached_groups(
    csv_path: Path | None,
) -> dict[tuple[str, str], dict[str, MetricStat]]:
    global _BENCHMARK_CACHE
    path = csv_path or _BENCHMARK_PATH
    if _BENCHMARK_CACHE is None or csv_path is not None:
        # 显式传入路径（测试用）时不污染全局缓存
        groups = _load_benchmark(path)
        if csv_path is None:
            _BENCHMARK_CACHE = groups
        return groups
    return _BENCHMARK_CACHE


def get_company_industry_benchmark(
    company_code: str,
    report_type: str = "年报",
    csv_path: Path | None = None,
) -> IndustryBenchmark | None:
    """按公司代码取所属行业的统计基准；无归属或无该组统计返回 None。"""
    signal = find_industry(company_code)
    if signal is None:
        return None
    return get_industry_benchmark_by_name(
        signal.industry_name,
        report_type=report_type,
        csv_path=csv_path,
    )


def get_industry_benchmark_by_name(
    industry_name: str,
    report_type: str = "年报",
    csv_path: Path | None = None,
) -> IndustryBenchmark | None:
    """按行业名取统计基准；基准表未覆盖该 (行业, 报告类型) 返回 None。"""
    groups = _cached_groups(csv_path)
    stats = groups.get((industry_name.strip(), report_type))
    if not stats:
        return None
    return IndustryBenchmark(
        industry_name=industry_name,
        report_type=report_type,
        company_n=next(iter(stats.values())).company_n,
        metrics=tuple(stats.values()),
    )


def query_industry_statistic(
    industry_name: str,
    metric: str,
    report_type: str = "年报",
    csv_path: Path | None = None,
) -> MetricStat | None:
    """按行业名 + 指标（中/英文）查单指标统计；未命中返回 None。"""
    canonical = resolve_metric(metric)
    if canonical is None:
        return None
    benchmark = get_industry_benchmark_by_name(
        industry_name,
        report_type=report_type,
        csv_path=csv_path,
    )
    if benchmark is None:
        return None
    return benchmark.find(canonical)


def list_industry_report_types(
    industry_name: str,
    csv_path: Path | None = None,
) -> tuple[str, ...]:
    """列出基准表已覆盖该行业的报告类型（供缺组时的降级提示）。"""
    groups = _cached_groups(csv_path)
    return tuple(
        report_type
        for industry, report_type in groups
        if industry == industry_name.strip()
    )
