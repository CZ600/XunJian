"""由主 Agent 按需创建受限 Subagent 的工具。"""

from agentscope.agent import ReActConfig
from agentscope.message import (
    Msg,
    TextBlock,
    ToolResultState,
    UserMsg,
)
from agentscope.tool import FunctionTool, ToolChunk, Toolkit

from xunjianagent.tools.context import current_context
from xunjianagent.tools.skill_loading import ReferenceIncludingSkillLoader


async def create_subagent(
    name: str,
    role: str,
    instruction: str,
    model_name: str,
) -> ToolChunk:
    """按主 Agent 的决定创建无业务提交权的 Subagent。

    Args:
        name: 本次 Subagent 的显示名称。
        role: 本次委派所需的角色说明，不得授予业务提交权。
        instruction: 交给 Subagent 的具体分析任务。
        model_name: 本次 Subagent 使用的模型；空字符串表示沿用主模型。
    """

    chosen_name = name.strip()
    chosen_role = role.strip()
    if not chosen_name or not chosen_role or not instruction.strip():
        raise ValueError("Subagent 名称、角色和任务均不能为空")

    context = current_context()
    context.observe("subagent", chosen_name, "开始受托分析。")
    configured_skill_paths = tuple(
        getattr(context, "subagent_skill_paths", ()) or ()
    )
    subagent = context.agent_factory(
        name=chosen_name,
        system_prompt=context.subagent_system_prompt(chosen_role),
        model=context.model_factory(model_name.strip() or None),
        toolkit=Toolkit(
            tools=context.subagent_tools,
            skills_or_loaders=[
                ReferenceIncludingSkillLoader(path)
                for path in configured_skill_paths
            ],
        ),
        middlewares=context.middlewares_factory(),
        react_config=ReActConfig(max_iters=8),
    )
    reply = await subagent.reply(
        UserMsg(name=context.main_agent_name, content=instruction),
    )
    context.observe("subagent", chosen_name, "已返回分析结果。")
    return ToolChunk(
        content=[TextBlock(text=_message_text(reply))],
        state=ToolResultState.SUCCESS,
    )


def _message_text(message: Msg) -> str:
    return "\n".join(
        block.text
        for block in message.content
        if isinstance(block, TextBlock)
    )


create_subagent_tool = FunctionTool(
    create_subagent,
    is_read_only=True,
)
