"""风险验证主 Agent 可使用的工具。"""

from pathlib import Path

from agentscope.tool import ToolBase

from xunjianagent.tools import (
    build_inquiry_prediction_tools,
    calculate_expression_tool,
    complete_risk_hypothesis_tool,
    complete_risk_verification_tool,
    create_subagent_tool,
    discard_risk_hypothesis_tool,
    get_industry_benchmark_tool,
    query_industry_metric_tool,
    skip_risk_hypothesis_tool,
    submit_risk_point_tool,
)
from xunjianagent.tools.toc_sources import (
    browse_toc_tool,
    get_risk_type_details_tool,
    list_accounts_tool,
    list_doc_types_tool,
    read_section_text_tool,
    search_accounts_tool,
    search_toc_tool,
)


# 受控提交工具名,供会话终止诊断识别提交尝试与打回。
SUBMISSION_TOOL_NAMES = {
    "submit_risk_point",
    "complete_risk_hypothesis",
    "discard_risk_hypothesis",
    "skip_risk_hypothesis",
    "complete_risk_verification",
}

READ_ONLY_TOOLS: list[ToolBase] = [
    list_doc_types_tool,
    browse_toc_tool,
    search_toc_tool,
    list_accounts_tool,
    search_accounts_tool,
    read_section_text_tool,
    get_risk_type_details_tool,
    calculate_expression_tool,
    # 同行业统计基准查表（包内静态数据，零成本挂载，subagent 亦可查）
    get_industry_benchmark_tool,
    query_industry_metric_tool,
]

TOOLS: list[ToolBase] = [
    *READ_ONLY_TOOLS,
    create_subagent_tool,
    submit_risk_point_tool,
    complete_risk_hypothesis_tool,
    discard_risk_hypothesis_tool,
    skip_risk_hypothesis_tool,
    complete_risk_verification_tool,
]


def build_tools(
    lgbm_model_dir: str | Path | None = None,
    lgbm_feature_csv_path: str | Path | None = None,
) -> list[ToolBase]:
    """构造风险验证主 Agent 的工具列表。

    基础工具（公司信息库 TOC 导航 + 回源）始终挂载；当配置了 LightGBM
    模型目录与特征 CSV 路径时，追加问询概率预测工具（渐进式增强）。
    两路径均未配置时返回基础工具，Agent 行为与现状完全一致。
    """
    tools = list(TOOLS)
    tools.extend(
        build_inquiry_prediction_tools(
            model_dir=lgbm_model_dir,
            feature_csv_path=lgbm_feature_csv_path,
        ),
    )
    return tools
