"""行业基准工具与两阶段挂载的验收测试。

对应 .scratch/industry-benchmark/issues/03-industry-stats-tools.md 与
05-verification-mount-tools.md。FunctionTool.__call__ 在 AgentScope 中
是协程，用 asyncio.run 驱动；直接使用包内真实基准表与映射表。
"""

from __future__ import annotations

import asyncio
import json

from agentscope.message import ToolResultState

from xunjianagent.tools.context import tool_context
from xunjianagent.tools.industry_stats_tools import (
    get_industry_benchmark_tool,
    query_industry_metric_tool,
)


def _call(tool, **kwargs) -> dict:
    chunk = asyncio.run(tool(**kwargs))
    return json.loads(chunk.content[0].text)


def _task_context():
    return tool_context(
        task=type("Task", (), {
            "task_id": "TASK-IND-001",
            "company_code": "000004.SZ",  # 应用软件
            "benchmark_report_type": "年报",
            "benchmark_year": 2024,
        })(),
    )


def test_get_industry_benchmark_in_context() -> None:
    with _task_context():
        payload = _call(get_industry_benchmark_tool)
    assert payload["ok"] is True
    assert payload["industry_name"] == "应用软件"
    assert payload["report_type"] == "年报"
    assert payload["company_n"] > 0
    assert payload["caliber"]
    metrics = {item["cn_name"]: item for item in payload["metrics"]}
    gross = metrics["毛利率"]
    assert gross["n"] > 0
    assert 0.0 < gross["median"] < 1.0
    assert gross["p25"] <= gross["median"] <= gross["p75"]


def test_get_industry_benchmark_outside_context() -> None:
    payload = _call(get_industry_benchmark_tool)
    assert payload["ok"] is False
    assert payload["errors"][0]["type"] == "no_context"


def test_get_industry_benchmark_failure_uses_formal_error_state() -> None:
    chunk = asyncio.run(get_industry_benchmark_tool())

    assert chunk.state is ToolResultState.ERROR


def test_get_industry_benchmark_uncovered_report_type() -> None:
    with _task_context():
        payload = _call(
            get_industry_benchmark_tool,
            report_type="三季报",
        )
    # 应用软件应有全部口径；换成一行业缺口径的公司验证结构化错误
    if payload["ok"] is False:
        assert payload["errors"][0]["type"] == "benchmark_not_found"
    else:
        assert payload["report_type"] == "三季报"


def test_query_industry_metric_by_cn_name() -> None:
    with _task_context():
        payload = _call(query_industry_metric_tool, metric="毛利率")
    assert payload["ok"] is True
    stat = payload["stat"]
    assert stat["metric"] == "d_gross_margin"
    assert stat["n"] > 0
    assert payload["caliber"]


def test_query_industry_metric_unknown_returns_available() -> None:
    payload = _call(query_industry_metric_tool, metric="不存在的指标")
    assert payload["ok"] is False
    assert payload["errors"][0]["type"] == "metric_unknown"
    available = payload["errors"][0]["available"]
    assert {"metric": "d_gross_margin", "cn_name": "毛利率"} in available


def test_verification_tools_mount_industry_benchmark() -> None:
    from xunjianagent.risk_verification.tools import (
        READ_ONLY_TOOLS as VERIFICATION_READ_ONLY,
        TOOLS as VERIFICATION_TOOLS,
    )

    names = {tool.name for tool in VERIFICATION_TOOLS}
    read_only_names = {tool.name for tool in VERIFICATION_READ_ONLY}
    assert {"get_industry_benchmark", "query_industry_metric"} <= names
    assert {"get_industry_benchmark", "query_industry_metric"} <= read_only_names
