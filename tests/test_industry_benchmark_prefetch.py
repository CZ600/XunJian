"""假设阶段行业统计基准前置注入的验收测试。

对应 .scratch/industry-benchmark/issues/04-hypothesis-prefetch.md。
"""

from __future__ import annotations

import json
from types import SimpleNamespace

from xunjianagent.risk_hypothesis.industry_stats import (
    get_company_industry_benchmark,
)
from xunjianagent.risk_hypothesis.prompts import workflow_message
from xunjianagent.risk_hypothesis.types import IndustrySignal
from xunjianagent.workflow import WorkflowPhase


def _task() -> SimpleNamespace:
    return SimpleNamespace(
        task_id="TASK-T",
        company_code="000004.SZ",
        company_name="测试公司",
        workflow_phase=WorkflowPhase.RISK_HYPOTHESIS,
    )


def _payload(msg) -> dict:
    content = msg.content
    if isinstance(content, list):
        content = "".join(getattr(block, "text", "") for block in content)
    return json.loads(content)


def test_prefetch_benchmark_hits_real_table() -> None:
    from xunjianagent.risk_hypothesis.agent import LiveRiskHypothesisAgent

    agent = LiveRiskHypothesisAgent(config=None, toc_index_tool=None)
    benchmark = agent._prefetch_industry_benchmark("000004.SZ", "年报")
    assert benchmark is not None
    assert benchmark.industry_name == "应用软件"
    assert benchmark.core_metrics()
    # 无行业归属的公司降级为 None
    assert agent._prefetch_industry_benchmark("999999.SZ", "年报") is None


def test_workflow_message_injects_benchmark_summary() -> None:
    benchmark = get_company_industry_benchmark("000004.SZ", "年报")
    assert benchmark is not None
    msg = workflow_message(
        _task(),
        industry_signal=IndustrySignal(
            industry_name="应用软件",
            sw_l1_code="71",
            source="申万",
            quality="申万原始",
        ),
        industry_benchmark=benchmark,
    )
    payload = _payload(msg)
    signal = payload["industry_signal"]
    assert signal["benchmark"]["company_n"] == benchmark.company_n
    assert signal["benchmark"]["caliber"]
    # 行业基准只作为规划阶段的背景信号，不携带下游回源说明。
    assert "source_id" not in signal["benchmark"]
    assert "回源" not in signal["guidance"]
    metrics = signal["benchmark"]["metrics"]
    assert metrics, "核心指标摘要不应为空"
    gross = next(m for m in metrics if m["cn_name"] == "毛利率")
    assert gross["n"] > 0
    assert gross["p25"] <= gross["median"] <= gross["p75"]
    assert "统计基准" in signal["guidance"]


def test_workflow_message_without_benchmark_keeps_signal() -> None:
    payload = _payload(
        workflow_message(
            _task(),
            industry_signal=IndustrySignal(
                industry_name="应用软件",
                sw_l1_code="71",
                source="申万",
                quality="申万原始",
            ),
        ),
    )
    signal = payload["industry_signal"]
    assert signal["industry_name"] == "应用软件"
    assert "benchmark" not in signal
