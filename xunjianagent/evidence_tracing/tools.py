"""证据溯源主 Agent 可使用的工具。"""

from agentscope.tool import ToolBase

from xunjianagent.tools import (
    find_case_candidates_tool,
    list_case_primary_categories_tool,
    list_case_secondary_categories_tool,
    read_database_source_tool,
    read_historical_case_tool,
    search_similar_cases_tool,
    submit_evidence_tracing_tool,
)


TOOLS: list[ToolBase] = [
    search_similar_cases_tool,
    list_case_primary_categories_tool,
    list_case_secondary_categories_tool,
    find_case_candidates_tool,
    read_historical_case_tool,
    read_database_source_tool,
    submit_evidence_tracing_tool,
]
