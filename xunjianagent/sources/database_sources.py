"""数据库类数据来源（行业统计基准、量化预测）的快照渲染与回源。

这类数据不在公司公告原文中，无法用 toc 来源标注；本模块把查表结果
渲染为确定性文本快照并包装成 ``SourceExcerpt(kind=DATABASE)``，使
Agent 可以像引用公告原文一样"读取—引用—复核"。渲染必须确定性：
同一数据生成同一文本与指纹，回源重建才与首次读取一致。
"""

from __future__ import annotations

from typing import Any

from xunjianagent.sources.types import (
    SourceExcerpt,
    SourceIdentity,
    SourceKind,
    SourceLocator,
    fingerprint_text,
)

INDUSTRY_BENCHMARK_PREFIX = "db:industry-benchmark:"
QUANTITATIVE_PREFIX = "db:quantitative:"
DATABASE_SOURCE_PREFIX = "db:"


def industry_benchmark_source_id(industry_name: str, report_type: str) -> str:
    return f"{INDUSTRY_BENCHMARK_PREFIX}{industry_name}:{report_type}"


def quantitative_source_id(
    company_code: str,
    report_type: str,
    benchmark_date: str,
) -> str:
    return f"{QUANTITATIVE_PREFIX}{company_code}:{report_type}:{benchmark_date}"


def is_database_source_id(source_id: str) -> bool:
    return source_id.startswith(DATABASE_SOURCE_PREFIX)


def build_industry_benchmark_source(
    company_code: str,
    report_type: str = "年报",
) -> SourceExcerpt | None:
    """按公司代码查行业基准并渲染为可引用快照；无归属返回 None。"""

    from xunjianagent.risk_hypothesis.industry_stats import (
        BENCHMARK_CALIBER,
        get_company_industry_benchmark,
    )

    benchmark = get_company_industry_benchmark(company_code, report_type)
    if benchmark is None:
        return None
    lines = [
        f"行业统计基准：{benchmark.industry_name}（{benchmark.report_type}口径）",
        f"口径：{BENCHMARK_CALIBER}",
        f"公司数：{benchmark.company_n}",
    ]
    for stat in benchmark.metrics:
        lines.append(
            f"- {stat.cn_name}（{stat.metric}）："
            f"均值 {_fmt(stat.mean)}；中位数 {_fmt(stat.median)}；"
            f"下四分位 {_fmt(stat.p25)}；上四分位 {_fmt(stat.p75)}；"
            f"标准差 {_fmt(stat.std)}；样本数 n={stat.n}",
        )
    text = "\n".join(lines)
    source_id = industry_benchmark_source_id(
        benchmark.industry_name,
        benchmark.report_type,
    )
    return SourceExcerpt(
        identity=SourceIdentity(SourceKind.DATABASE, source_id),
        title=f"行业统计基准（{benchmark.industry_name}·{benchmark.report_type}）",
        quoted_text=text,
        locator=SourceLocator(
            document_reference="industry_benchmark.csv",
            page_numbers=(),
            passage_reference=(
                f"{benchmark.industry_name}|{benchmark.report_type}"
            ),
            section=benchmark.industry_name,
        ),
        content_fingerprint=fingerprint_text(text),
    )


def build_quantitative_source(view: Any) -> SourceExcerpt:
    """把量化评估视图渲染为可引用快照。"""

    top_features = view.top_features or ()
    lines = [
        f"量化问询概率预测：{view.report_type}口径（基准日 {view.benchmark_date}）",
        f"问询概率：{_fmt(view.probability)}",
        f"阈值：{_fmt(view.threshold)}",
        f"预测方向：{'问询' if view.prediction else '不问询'}",
    ]
    for index, feature in enumerate(top_features, start=1):
        lines.append(
            f"- Top{index} {feature.cn_name}（{feature.feature}）："
            f"增益贡献 {feature.gain}",
        )
    text = "\n".join(lines)
    source_id = quantitative_source_id(
        _company_code_from_context(),
        view.report_type,
        view.benchmark_date,
    )
    return SourceExcerpt(
        identity=SourceIdentity(SourceKind.DATABASE, source_id),
        title=f"量化问询概率预测（{view.report_type}·{view.benchmark_date}）",
        quoted_text=text,
        locator=SourceLocator(
            document_reference="LightGBM 模型推理输出",
            page_numbers=(),
            passage_reference=f"{view.report_type}|{view.benchmark_date}",
            section="量化问询概率预测",
        ),
        content_fingerprint=fingerprint_text(text),
    )


def read_database_source(source_id: str) -> SourceExcerpt:
    """按 source_id 回源重建数据库来源快照。

    行业基准走确定性 CSV 查表；量化预测从任务已落库的量化评估视图
    重建。数据不变时重建文本与指纹与首次读取一致。
    """

    context = _current_context()
    company_code = getattr(getattr(context, "task", None), "company_code", None)
    if source_id.startswith(INDUSTRY_BENCHMARK_PREFIX):
        remainder = source_id[len(INDUSTRY_BENCHMARK_PREFIX) :]
        parts = remainder.rsplit(":", 1)
        if len(parts) != 2 or not company_code:
            raise ValueError(f"无法回源行业统计来源：{source_id}")
        excerpt = build_industry_benchmark_source(
            company_code,
            parts[1],
        )
        if excerpt is None or excerpt.identity.source_id != source_id:
            raise ValueError(f"行业统计来源已失效：{source_id}")
        return excerpt
    if source_id.startswith(QUANTITATIVE_PREFIX):
        parts = source_id[len(QUANTITATIVE_PREFIX) :].split(":")
        if len(parts) != 3:
            raise ValueError(f"无法回源量化预测来源：{source_id}")
        _company, report_type, benchmark_date = parts
        for view in getattr(
            getattr(context, "task", None),
            "quantitative_assessments",
            (),
        ):
            if view.report_type == report_type and str(
                view.benchmark_date,
            ) == benchmark_date:
                return build_quantitative_source(view)
        raise ValueError(f"任务无此量化评估快照：{source_id}")
    raise ValueError(f"未知数据库来源：{source_id}")


def _company_code_from_context() -> str:
    company_code = getattr(
        getattr(_current_context(), "task", None),
        "company_code",
        None,
    )
    if not company_code:
        raise ValueError("当前上下文无公司代码，无法生成量化预测来源。")
    return company_code


def _current_context() -> Any:
    from xunjianagent.tools.context import current_context

    return current_context()


def _fmt(value: Any) -> str:
    return str(value)
