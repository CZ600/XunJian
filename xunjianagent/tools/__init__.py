"""提供给 AgentScope Agent 的工具能力。"""

from xunjianagent.tools.calc import calculate_expression_tool
from xunjianagent.tools.company_sources import (
    browse_company_sources_tool,
    read_company_source_tool,
    search_company_sources_tool,
)
from xunjianagent.tools.case_sources import (
    find_case_candidates_tool,
    search_similar_cases_tool,
    list_case_primary_categories_tool,
    list_case_secondary_categories_tool,
    read_historical_case_tool,
)
from xunjianagent.tools.database_source_tools import (
    read_database_source_tool,
)
from xunjianagent.tools.evidence_submission import (
    submit_evidence_tracing_tool,
)
from xunjianagent.tools.hypothesis_submission import (
    submit_risk_hypothesis_tool,
)
from xunjianagent.tools.risk_submission import (
    complete_risk_hypothesis_tool,
    complete_risk_verification_tool,
    discard_risk_hypothesis_tool,
    skip_risk_hypothesis_tool,
    submit_risk_point_tool,
)
from xunjianagent.tools.report_submission import (
    submit_comprehensive_judgment_tool,
)
from xunjianagent.tools.inquiry_prediction import build_inquiry_prediction_tools
from xunjianagent.tools.industry_stats_tools import (
    get_industry_benchmark_tool,
    query_industry_metric_tool,
)
from xunjianagent.tools.subagent import create_subagent_tool
from xunjianagent.tools.toc_sources import (
    browse_toc_tool,
    get_risk_type_details_tool,
    list_accounts_tool,
    list_doc_types_tool,
    read_section_text_tool,
    search_accounts_tool,
    search_toc_tool,
)

__all__ = [
    "browse_company_sources_tool",
    "browse_toc_tool",
    "build_inquiry_prediction_tools",
    "create_subagent_tool",
    "find_case_candidates_tool",
    "search_similar_cases_tool",
    "get_risk_type_details_tool",
    "list_accounts_tool",
    "list_doc_types_tool",
    "list_case_primary_categories_tool",
    "list_case_secondary_categories_tool",
    "read_company_source_tool",
    "read_database_source_tool",
    "read_historical_case_tool",
    "read_section_text_tool",
    "search_accounts_tool",
    "search_company_sources_tool",
    "search_toc_tool",
    "submit_evidence_tracing_tool",
    "submit_risk_hypothesis_tool",
    "complete_risk_hypothesis_tool",
    "complete_risk_verification_tool",
    "discard_risk_hypothesis_tool",
    "skip_risk_hypothesis_tool",
    "calculate_expression_tool",
    "submit_risk_point_tool",
    "submit_comprehensive_judgment_tool",
    "get_industry_benchmark_tool",
    "query_industry_metric_tool",
]
