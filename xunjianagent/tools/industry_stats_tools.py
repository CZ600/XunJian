"""同行业统计基准工具 —— 将行业基准查表封装为 Agent 可调用的只读工具。

设计要点（对齐 ``inquiry_prediction.py``）：

- **结构化返回**：所有结果包成 ToolChunk JSON 文本；失败结果同时使用正式
  ``ERROR`` 状态，正文中的 ``ok`` 仅供调用方阅读。
- **只读工具**：静态查表，不触碰工作流业务状态。
- **任务对齐**：公司代码与基准报告期取自 ``current_context().task``，
  Agent 无参调用即得当前任务口径；上下文外调用返回结构化错误。
- **可回源**：每个读数附带样本数、公司数与口径声明，供验证结论引用。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agentscope.message import TextBlock, ToolResultState
from agentscope.tool import FunctionTool, ToolChunk

from xunjianagent.tools.context import current_context

# 注意：industry / industry_stats 的导入必须延迟到函数内——
# risk_hypothesis 包的 __init__ 会导出 agent，进而引用本包（tools），
# 模块级导入会形成 tools → risk_hypothesis → tools 循环。


def _to_json_chunk(
    payload: dict[str, Any],
    *,
    state: ToolResultState = ToolResultState.SUCCESS,
) -> ToolChunk:
    """把结构化 dict 包成 ToolChunk，并由调用方明确给出正式状态。"""
    return ToolChunk(
        content=[TextBlock(text=json.dumps(payload, ensure_ascii=False))],
        state=state,
    )


def _error(error_type: str, msg: str, **extra: Any) -> ToolChunk:
    return _to_json_chunk(
        {"ok": False, "errors": [{"type": error_type, "msg": msg, **extra}]},
        state=ToolResultState.ERROR,
    )


def _task_defaults() -> tuple[str, str] | None:
    """取当前任务的公司代码与基准报告期；上下文外返回 None。"""
    try:
        context = current_context()
    except RuntimeError:
        return None
    task = getattr(context, "task", None)
    company_code = getattr(task, "company_code", None)
    if not company_code:
        return None
    report_type = getattr(task, "benchmark_report_type", None) or "年报"
    return company_code, report_type


def _stat_payload(stat: Any) -> dict[str, Any]:
    return {
        "metric": stat.metric,
        "cn_name": stat.cn_name,
        "meaning": stat.meaning,
        "n": stat.n,
        "company_n": stat.company_n,
        "mean": stat.mean,
        "median": stat.median,
        "p25": stat.p25,
        "p75": stat.p75,
        "std": stat.std,
    }


def _source_payload(excerpt: Any) -> dict[str, Any]:
    """数据库来源三件套：身份、可复制引用的快照文本、指纹。"""

    return {
        "source_id": excerpt.identity.source_id,
        "snapshot_text": excerpt.quoted_text,
        "content_fingerprint": excerpt.content_fingerprint,
    }


def _record_read(source_id: str) -> None:
    try:
        context = current_context()
    except RuntimeError:
        return
    access = getattr(context, "risk_source_access", None)
    if access is not None:
        access.record_read(source_id, risk_point_id=None)


def get_industry_benchmark(report_type: str = "") -> ToolChunk:
    """获取当前任务目标公司所属行业的统计基准概览。

    Args:
        report_type: 报告类型（年报/一季报/半年报/三季报）；留空取任务基准报告期。
    """
    from xunjianagent.risk_hypothesis.industry import find_industry
    from xunjianagent.risk_hypothesis.industry_stats import (
        BENCHMARK_CALIBER,
        IndustryBenchmarkError,
        get_company_industry_benchmark,
    )

    defaults = _task_defaults()
    if defaults is None:
        return _error(
            "no_context",
            "无法确定目标公司：行业基准工具只能在任务上下文中调用。",
        )
    company_code, default_report_type = defaults
    effective = report_type.strip() or default_report_type
    from xunjianagent.sources.database_sources import (
        build_industry_benchmark_source,
    )

    excerpt = build_industry_benchmark_source(company_code, effective)
    try:
        benchmark = get_company_industry_benchmark(
            company_code,
            effective,
        )
    except IndustryBenchmarkError as error:
        return _error("benchmark_error", f"行业统计基准查表异常：{error}")
    if benchmark is None:
        signal = find_industry(company_code)
        if signal is None:
            return _error(
                "industry_not_found",
                f"公司 {company_code} 不在申万行业映射表中，无行业统计基准。",
            )
        return _error(
            "benchmark_not_found",
            (
                f"行业「{signal.industry_name}」无 {effective} 口径的统计基准；"
                "可改用 get_industry_benchmark(report_type='年报') 等已有口径。"
            ),
        )
    if excerpt is not None:
        _record_read(excerpt.identity.source_id)
    return _to_json_chunk({
        "ok": True,
        "company_code": company_code,
        "industry_name": benchmark.industry_name,
        "report_type": benchmark.report_type,
        "company_n": benchmark.company_n,
        "caliber": BENCHMARK_CALIBER,
        "metrics": [_stat_payload(stat) for stat in benchmark.metrics],
        **(_source_payload(excerpt) if excerpt is not None else {}),
    })


def query_industry_metric(metric: str, report_type: str = "") -> ToolChunk:
    """按指标查询当前任务目标公司所属行业的统计基准。

    Args:
        metric: 指标名，支持中文（如"毛利率"）或英文列名（如 d_gross_margin）。
        report_type: 报告类型（年报/一季报/半年报/三季报）；留空取任务基准报告期。
    """
    from xunjianagent.risk_hypothesis.industry import find_industry
    from xunjianagent.risk_hypothesis.industry_stats import (
        BENCHMARK_CALIBER,
        BENCHMARK_METRICS,
        IndustryBenchmarkError,
        query_industry_statistic,
        resolve_metric,
    )

    canonical = resolve_metric(metric)
    if canonical is None:
        return _error(
            "metric_unknown",
            f"未知指标「{metric}」；仅支持行业基准白名单内的指标。",
            available=[
                {"metric": spec.metric, "cn_name": spec.cn_name}
                for spec in BENCHMARK_METRICS.values()
            ],
        )
    defaults = _task_defaults()
    if defaults is None:
        return _error(
            "no_context",
            "无法确定目标公司：行业基准工具只能在任务上下文中调用。",
        )
    company_code, default_report_type = defaults
    effective = report_type.strip() or default_report_type
    signal = find_industry(company_code)
    if signal is None:
        return _error(
            "industry_not_found",
            f"公司 {company_code} 不在申万行业映射表中，无行业统计基准。",
        )
    try:
        stat = query_industry_statistic(
            signal.industry_name,
            canonical,
            effective,
        )
    except IndustryBenchmarkError as error:
        return _error("benchmark_error", f"行业统计基准查表异常：{error}")
    if stat is None:
        return _error(
            "benchmark_not_found",
            (
                f"行业「{signal.industry_name}」无 {effective} 口径的"
                f"「{BENCHMARK_METRICS[canonical].cn_name}」统计；"
                "可改用其他报告类型口径。"
            ),
        )
    from xunjianagent.sources.database_sources import (
        build_industry_benchmark_source,
    )

    excerpt = build_industry_benchmark_source(company_code, effective)
    if excerpt is not None:
        _record_read(excerpt.identity.source_id)
    return _to_json_chunk({
        "ok": True,
        "company_code": company_code,
        "industry_name": signal.industry_name,
        "report_type": effective,
        "caliber": BENCHMARK_CALIBER,
        "stat": _stat_payload(stat),
        **(_source_payload(excerpt) if excerpt is not None else {}),
    })


get_industry_benchmark_tool = FunctionTool(
    get_industry_benchmark,
    is_read_only=True,
)
query_industry_metric_tool = FunctionTool(
    query_industry_metric,
    is_read_only=True,
)
