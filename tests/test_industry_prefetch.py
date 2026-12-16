"""行业背景前置查表的验收测试。

对应 .scratch/planner-executor-split/issues/04-industry-prefetch.md。
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from xunjianagent.risk_hypothesis.industry import (
    IndustryMappingError,
    find_industry,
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


def test_find_industry_hits_by_prefix() -> None:
    signal = find_industry("000004.SZ")
    assert signal is not None
    assert signal.industry_name == "应用软件"
    assert signal.sw_l1_code == "71"
    assert signal.source == "申万"


def test_find_industry_accepts_bare_code() -> None:
    assert find_industry("000004") is not None


def test_find_industry_miss_returns_none() -> None:
    assert find_industry("999999.SZ") is None
    assert find_industry("not-a-code") is None


def test_find_industry_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(IndustryMappingError):
        find_industry("000004.SZ", csv_path=tmp_path / "absent.csv")


def test_find_industry_invalid_utf8_raises_mapping_error(tmp_path: Path) -> None:
    broken = tmp_path / "broken.csv"
    broken.write_bytes(b"secCode,industry,sw_l1_full\n\xff")

    with pytest.raises(IndustryMappingError):
        find_industry("000004.SZ", csv_path=broken)


def _payload(msg) -> dict:
    """Msg.content 可能是 str 或 TextBlock 列表，统一取出 JSON 文本。"""
    content = msg.content
    if isinstance(content, list):
        content = "".join(getattr(block, "text", "") for block in content)
    return json.loads(content)


def test_workflow_message_injects_industry_signal() -> None:
    msg = workflow_message(
        _task(),
        industry_signal=IndustrySignal(
            industry_name="应用软件",
            sw_l1_code="71",
            source="申万",
            quality="申万原始",
        ),
    )
    payload = _payload(msg)
    assert payload["industry_signal"]["industry_name"] == "应用软件"
    assert payload["industry_signal"]["sw_l1_code"] == "71"
    assert "相关行业信号或读数存在且与方向相关时" in payload["industry_signal"]["guidance"]


def test_workflow_message_without_industry_signal() -> None:
    payload = _payload(workflow_message(_task()))
    assert payload["industry_signal"] is None


def test_agent_prefetch_observations() -> None:
    """prefetch 的命中/未命中路径均返回正确值（观测经 emit_observation 吞掉）。"""
    from xunjianagent.risk_hypothesis.agent import LiveRiskHypothesisAgent

    agent = LiveRiskHypothesisAgent(config=None, toc_index_tool=None)
    assert agent._prefetch_industry_signal("000004.SZ") is not None
    assert agent._prefetch_industry_signal("999999.SZ") is None
