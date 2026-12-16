"""确定性算术求值工具 —— 勾稽计算的防幻觉闸门。

风险验证阶段的数值型核查（增减幅、占比、勾稽差额）不依赖模型心算，
一律经本工具求值：AST 白名单递归求值，只允许四则、一元正负、括号、
数值常量与 ``abs`` / ``round``；属性访问、名称调用、下标、幂等一切
其他节点一律拒绝。输入支持 ``数字%`` 百分号字面量（预处理为 ``(n/100)``）。

本工具只做算术，不读取公司材料、不改变业务状态（is_read_only）。
求值使用 float；返回结果经 round(…, 10) 清理二进制浮点噪声，
对风险核查级别的勾稽精度足够。
"""

from __future__ import annotations

import ast
import json
import re
from typing import Any

from agentscope.message import TextBlock, ToolResultState
from agentscope.tool import FunctionTool, ToolChunk

_MAX_EXPRESSION_LENGTH = 200
_PERCENT_PATTERN = re.compile(r"(\d+(?:\.\d+)?)\s*%")
_ALLOWED_FUNC_NAMES = frozenset({"abs", "round"})


class CalculationError(ValueError):
    """表达式超出白名单或求值失败。"""


def _preprocess_percent(expression: str) -> str:
    """``30%`` → ``(30/100)``；其余字符不动。"""
    return _PERCENT_PATTERN.sub(r"(\1/100)", expression)


def _evaluate(node: ast.AST) -> float:
    """按白名单递归求值；不允许的节点抛 CalculationError。"""
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(
            node.value, (int, float),
        ):
            raise CalculationError(
                f"只允许数值常量，不接受 {type(node.value).__name__}",
            )
        return float(node.value)
    if isinstance(node, ast.BinOp):
        left = _evaluate(node.left)
        right = _evaluate(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            if right == 0:
                raise CalculationError("除数为零")
            return left / right
        raise CalculationError(
            f"不允许的二元运算：{type(node.op).__name__}",
        )
    if isinstance(node, ast.UnaryOp):
        operand = _evaluate(node.operand)
        if isinstance(node.op, ast.USub):
            return -operand
        if isinstance(node.op, ast.UAdd):
            return operand
        raise CalculationError(
            f"不允许的一元运算：{type(node.op).__name__}",
        )
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or (
            node.func.id not in _ALLOWED_FUNC_NAMES
        ):
            raise CalculationError("只允许调用 abs / round")
        if node.keywords:
            raise CalculationError("不允许使用关键字参数")
        args = [_evaluate(arg) for arg in node.args]
        if node.func.id == "abs":
            if len(args) != 1:
                raise CalculationError("abs 恰好接受 1 个参数")
            return abs(args[0])
        if len(args) not in (1, 2):
            raise CalculationError("round 接受 1 或 2 个参数")
        ndigits = int(args[1]) if len(args) == 2 else None
        return float(round(args[0], ndigits))
    raise CalculationError(
        f"不允许的语法元素：{type(node).__name__}",
    )


def evaluate_expression(expression: str) -> dict[str, Any]:
    """求值入口：成功返回结果字典，失败抛 CalculationError。"""
    text = expression.strip()
    if not text:
        raise CalculationError("表达式为空")
    if len(text) > _MAX_EXPRESSION_LENGTH:
        raise CalculationError(
            f"表达式过长（>{_MAX_EXPRESSION_LENGTH} 字符）",
        )
    normalized = _preprocess_percent(text)
    try:
        tree = ast.parse(normalized, mode="eval")
    except SyntaxError as error:
        raise CalculationError(f"表达式语法错误：{error.msg}") from error
    result = round(_evaluate(tree), 10)
    return {"ok": True, "expression": normalized, "result": result}


def calculate_expression(expressions: list[str]) -> ToolChunk:
    """批量对纯算式做确定性求值（四则/括号/百分比/abs/round）。

    勾稽验证中的增减幅、占比、勾稽差额等计算必须走本工具，不得心算；
    表达式中的每个输入数字应来自已读取的公司材料。

    批次中的每个算式独立求值并按输入顺序返回；只要有一项失败，工具正式
    状态就是 ERROR，但仍返回其他成功项。输入必须是列表，即使只有一个
    算式也必须传单元素列表。

    Args:
        expressions: 算式列表，如 ["(5961.48-6938.34)/6938.34",
            "30%*1200"]。支持 ``数字%`` 百分号字面量。
    """
    if not isinstance(expressions, list):
        payload = {
            "ok": False,
            "count": 0,
            "results": [],
            "errors": [{
                "type": "expressions_invalid",
                "msg": "expressions 必须是列表；单条计算也必须传单元素列表",
            }],
        }
        return ToolChunk(
            content=[TextBlock(text=json.dumps(payload, ensure_ascii=False))],
            state=ToolResultState.ERROR,
        )
    if not expressions:
        payload = {
            "ok": False,
            "count": 0,
            "results": [],
            "errors": [{
                "type": "expressions_empty",
                "msg": "expressions 不能为空",
            }],
        }
        return ToolChunk(
            content=[TextBlock(text=json.dumps(payload, ensure_ascii=False))],
            state=ToolResultState.ERROR,
        )

    results: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for index, expression in enumerate(expressions):
        if not isinstance(expression, str):
            item_error = {
                "type": "expression_invalid",
                "msg": "expression 必须是文本",
            }
            results.append({
                "ok": False,
                "expression": expression,
                "error": item_error["msg"],
            })
            errors.append({"index": index, **item_error})
            continue
        try:
            result = evaluate_expression(expression)
        except CalculationError as error:
            item_error = {
                "type": "calculation_error",
                "msg": str(error),
            }
            results.append({
                "ok": False,
                "expression": expression,
                "error": str(error),
            })
            errors.append({"index": index, **item_error})
            continue
        results.append(result)

    payload = {
        "ok": not errors,
        "count": len(results),
        "results": results,
    }
    if errors:
        payload["errors"] = errors
    return ToolChunk(
        content=[TextBlock(text=json.dumps(payload, ensure_ascii=False))],
        state=(ToolResultState.ERROR if errors else ToolResultState.SUCCESS),
    )


calculate_expression_tool = FunctionTool(
    calculate_expression,
    is_read_only=True,
)
