"""提交任务级综合研判结论的受控工具。"""

from typing import Any

from agentscope.message import TextBlock, ToolResultState
from agentscope.permission import (
    PermissionBehavior,
    PermissionContext,
    PermissionDecision,
)
from agentscope.tool import FunctionTool, ToolChunk

from xunjianagent.tools.context import current_context
from xunjianagent.workflow import ComprehensiveJudgmentSubmission


class _AuthorizedReportSubmissionTool(FunctionTool):
    """只授予报告生成 Agent 的任务级研判提交工具。"""

    async def check_permissions(
        self,
        tool_input: dict[str, Any],
        context: PermissionContext,
    ) -> PermissionDecision:
        del tool_input, context
        return PermissionDecision(
            behavior=PermissionBehavior.ALLOW,
            message="报告生成 Agent 具有一次性综合研判提交权。",
        )


def submit_comprehensive_judgment(
    reasoning: str,
    core_risk_point_ids: list[str],
    quantitative_consistency: str,
) -> ToolChunk:
    """一次性提交完整的综合研判结论。

    Args:
        reasoning: 为什么得出整体判断，须为非空中文说明。
        core_risk_point_ids: 核心风险点编号集合；只能引用已采信风险点，可为空。
        quantitative_consistency: 量化评估与定性研判是否一致。
    """

    context = current_context()
    context.submit(
        ComprehensiveJudgmentSubmission(
            reasoning=reasoning,
            core_risk_point_ids=tuple(core_risk_point_ids),
            quantitative_consistency=quantitative_consistency,
            actor=context.actor,
        ),
    )
    context.submitted = True
    context.observe(
        "submission",
        "comprehensive_judgment",
        "综合研判结论已成功提交。",
    )
    return ToolChunk(
        content=[TextBlock(text="综合研判结论已提交，报告生成 Agent 阶段完成。")],
        state=ToolResultState.SUCCESS,
    )


submit_comprehensive_judgment_tool = _AuthorizedReportSubmissionTool(
    submit_comprehensive_judgment,
    is_concurrency_safe=False,
)
