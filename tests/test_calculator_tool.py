"""最小确定性计算器的验收测试。

对应 .scratch/planner-executor-split/issues/07-calculator-tool.md。
"""

from __future__ import annotations

import json

import pytest
from agentscope.message import ToolResultState

from xunjianagent.tools.calc import (
    CalculationError,
    calculate_expression,
    evaluate_expression,
)


def _result(expression: str) -> dict:
    chunk = calculate_expression([expression])
    return json.loads(chunk.content[0].text)["results"][0]


def test_arithmetic_basics() -> None:
    assert _result("1+2*3")["result"] == 7


def test_invalid_expression_uses_formal_error_state() -> None:
    chunk = calculate_expression(["1/0"])

    assert chunk.state is ToolResultState.ERROR
    assert json.loads(chunk.content[0].text)["ok"] is False
    assert _result("(5961.48-6938.34)/6938.34")["result"] == pytest.approx(
        -0.1407916, abs=1e-6,
    )
    assert _result("-(120-100)/100")["result"] == pytest.approx(-0.2)
    assert _result("abs(100-350)")["result"] == 250
    assert _result("round(3.14159, 2)")["result"] == 3.14
    assert _result("round(2.5)")["result"] == 2.0


def test_batch_expression_preserves_order_duplicates_and_partial_success() -> None:
    chunk = calculate_expression(["1+1", "1/0", "1+1"])

    payload = json.loads(chunk.content[0].text)
    assert chunk.state is ToolResultState.ERROR
    assert payload["ok"] is False
    assert [item["ok"] for item in payload["results"]] == [True, False, True]
    assert payload["results"][0]["result"] == 2
    assert payload["results"][2]["result"] == 2


@pytest.mark.parametrize("value", [[], "1+1", None])
def test_batch_expression_rejects_empty_or_non_list(value) -> None:
    chunk = calculate_expression(value)

    assert chunk.state is ToolResultState.ERROR
    assert json.loads(chunk.content[0].text)["ok"] is False


def test_percent_literal() -> None:
    assert _result("50%")["result"] == 0.5
    assert _result("30%*1200")["result"] == pytest.approx(360.0)
    assert _result("(120-100)/100%") is not None  # 组合亦不报错


def test_float_noise_cleaned() -> None:
    assert _result("0.1+0.2")["result"] == 0.3


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').system('dir')",  # 任意调用
        "a+b",  # 自由名称
        "[1,2][0]",  # 下标
        "2**1000",  # 幂（拒绝大数攻击面）
        "1//0",  # 白名单外运算
        "1/0",  # 除零
        "",  # 空
        "'a'+'b'",  # 字符串常量
        "len([1,2])",  # 非白名单函数
        "x" * 300,  # 超长
    ],
)
def test_rejected_expressions(expression: str) -> None:
    payload = _result(expression)
    assert payload["ok"] is False
    assert payload["error"]

    with pytest.raises(CalculationError):
        evaluate_expression(expression)


def test_mounted_on_verification_agent() -> None:
    from xunjianagent.risk_verification.prompts import SYSTEM_PROMPT
    from xunjianagent.risk_verification.tools import READ_ONLY_TOOLS

    names = {getattr(tool, "name", "") for tool in READ_ONLY_TOOLS}
    assert "calculate_expression" in names
    assert "必须走 calculate_expression" in SYSTEM_PROMPT
