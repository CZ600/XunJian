"""公司信息与历史案例两套独立来源工具。"""

from xunjianagent.sources.cases import CaseCandidate, CaseLibraryTool
from xunjianagent.sources.database_sources import (
    build_industry_benchmark_source,
    build_quantitative_source,
    is_database_source_id,
    read_database_source,
)
from xunjianagent.sources.company import (
    CompanyInformationTool,
    CompanySourceCandidate,
)
from xunjianagent.sources.rag_cases import (
    CaseIndexRow,
    CaseSearchHit,
    QueryEncoder,
    RagCaseLibraryTool,
    build_case_search_index,
    load_case_index_rows,
)
from xunjianagent.sources.toc_index import (
    AccountItem,
    SectionContentItem,
    SectionText,
    TocEntry,
    TocIndexTool,
)
from xunjianagent.sources.types import (
    EvidenceSelection,
    SourceExcerpt,
    SourceIdentity,
    SourceKind,
    SourceLocator,
)

__all__ = [
    "AccountItem",
    "build_industry_benchmark_source",
    "build_quantitative_source",
    "CaseCandidate",
    "CaseIndexRow",
    "CaseLibraryTool",
    "CaseSearchHit",
    "CompanyInformationTool",
    "CompanySourceCandidate",
    "EvidenceSelection",
    "is_database_source_id",
    "QueryEncoder",
    "RagCaseLibraryTool",
    "read_database_source",
    "build_case_search_index",
    "load_case_index_rows",
    "SourceExcerpt",
    "SourceIdentity",
    "SourceKind",
    "SourceLocator",
    "SectionContentItem",
    "SectionText",
    "TocEntry",
    "TocIndexTool",
]
