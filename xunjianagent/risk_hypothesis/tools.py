"""风险假设主 Agent 可使用的工具。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from agentscope.tool import ToolBase

from xunjianagent.tools import create_subagent_tool
from xunjianagent.tools.toc_sources import (
    browse_toc_tool,
    list_doc_types_tool,
    read_section_text_tool,
    search_toc_tool,
    get_risk_type_details_tool,
)
from xunjianagent.tools.hypothesis_submission import (
    complete_risk_hypothesis_phase_tool,
    submit_risk_hypothesis_tool,
)

# 受控提交工具名,供会话终止诊断识别提交尝试与打回。
SUBMISSION_TOOL_NAMES = {
    "submit_risk_hypothesis",
    "complete_risk_hypothesis_phase",
}

# 只读工具：公司信息库（TOC）导航 + 回源。
# 规划者只做宏观阅读，不挂载 C 区附注科目工具（list_accounts/search_accounts），
# 也不做附注级确认性核验——那是风险验证阶段的职责。
READ_ONLY_TOOLS: list[ToolBase] = [
    list_doc_types_tool,
    browse_toc_tool,
    search_toc_tool,
    read_section_text_tool,
    get_risk_type_details_tool,
]

# 完整工具列表：只读 + Subagent + 受控提交 + 阶段收口
TOOLS: list[ToolBase] = [
    *READ_ONLY_TOOLS,
    create_subagent_tool,
    submit_risk_hypothesis_tool,
    complete_risk_hypothesis_phase_tool,
]


def build_tools(
    toc_index_tool: Any = None,
    lgbm_model_dir: str | Path | None = None,
    lgbm_feature_csv_path: str | Path | None = None,
) -> list[ToolBase]:
    """构造风险假设主 Agent 的工具列表。

    基础工具始终挂载（公司信息库 TOC 导航 + 回源 + 受控提交）；
    LightGBM 工具在此阶段不挂载（前置确定性调用，不走 Agent 工具）。
    """
    return list(TOOLS)
