"""供证据溯源 Agent 逐级浏览、筛选和读取历史案例。"""

import json
from typing import Annotated

from agentscope.message import TextBlock, ToolResultState
from agentscope.tool import FunctionTool, ToolChunk
from pydantic import Field

from xunjianagent.sources import EvidenceSelection
from xunjianagent.tools.context import current_context
from xunjianagent.workflow import WorkflowStateError


CaseRef = Annotated[int, Field(gt=0)]


def search_similar_cases(
    query: str,
    primary_category: str | None = None,
    limit: int = 10,
) -> ToolChunk:
    """按语义相似度检索历史问询案例候选（RAG 混合检索，推荐优先使用）。

    系统会自动限定同公司早于基准披露年的问询并置顶、按目标公司行业
    加权；未提供一级分类时不做分类过滤。

    Args:
        query: 检索意图文本：风险概述与结论要点的浓缩表述，
            不写公司名与具体数字。
        primary_category: 可选，风险所属的案例一级分类，用于硬过滤；
            传索引中不存在的一级分类时会自动放弃过滤。
        limit: 返回候选数量，范围 1 到 100，默认 10。
    """

    context = current_context()
    rag = getattr(context, "rag_case_library", None)
    if rag is None:
        context.observe(
            "tool",
            "search_similar_cases",
            "语义检索不可用，请改用分类浏览三件套。",
            {"fallback": "browse"},
        )
        return _json_chunk(
            {
                "notice": (
                    "语义检索当前不可用；请改用 list_case_primary_categories"
                    " → list_case_secondary_categories → find_case_candidates"
                    " 分类浏览。"
                ),
            },
        )

    task = getattr(context, "task", None)
    target_company_code = getattr(task, "company_code", None)
    benchmark_year = getattr(task, "benchmark_year", None)
    # 年份窗：只允许引用早于基准披露年发出的问询（回测泄漏治理）。
    letter_year_max = (
        benchmark_year - 1 if isinstance(benchmark_year, int) else None
    )

    category = primary_category.strip() if primary_category else None
    if category and category not in rag.primary_categories:
        context.observe(
            "tool",
            "search_similar_cases",
            f"一级分类“{category}”不在索引中，本次不做分类过滤。",
            {"category_fallback": category},
        )
        category = None

    hits = rag.search_similar_cases(
        query,
        primary_category=category,
        letter_year_max=letter_year_max,
        target_company_code=target_company_code,
        top_k=limit,
    )
    candidates_with_refs = tuple(
        (context.case_source_access.register(hit.candidate.source_id), hit)
        for hit in hits
    )
    candidate_labels = "、".join(
        f"{case_ref}《{hit.candidate.title}》"
        for case_ref, hit in candidates_with_refs
    )
    summary = (
        f"语义检索命中 {len(hits)} 项历史案例候选：{candidate_labels}。"
        if candidate_labels
        else "语义检索命中 0 项历史案例候选，请改用分类浏览。"
    )
    context.observe(
        "tool",
        "search_similar_cases",
        summary,
        {
            "query": query,
            "primary_category": category,
            "letter_year_max": letter_year_max,
            "hits": [
                {
                    "case_ref": case_ref,
                    "source_id": hit.candidate.source_id,
                    "title": hit.candidate.title,
                    "score": None if hit.pinned else round(hit.score, 4),
                    "pinned": hit.pinned,
                    "lane_ranks": dict(hit.lane_ranks),
                }
                for case_ref, hit in candidates_with_refs
            ],
        },
    )
    return _json_chunk(
        tuple(
            {
                "case_ref": case_ref,
                "title": hit.candidate.title,
                "performance": hit.candidate.performance,
                "primary_category": hit.candidate.primary_category,
                "secondary_category": hit.candidate.secondary_category,
                "year": hit.candidate.year,
                "industry": hit.candidate.industry,
                "same_company": hit.pinned,
            }
            for case_ref, hit in candidates_with_refs
        ),
    )


def list_case_primary_categories() -> ToolChunk:
    """列出案例库的一级分类。"""

    context = current_context()
    categories = context.case_library.list_primary_categories()
    context.browsed_case_primary_categories.update(categories)
    context.observe(
        "tool",
        "list_case_primary_categories",
        f"返回 {len(categories)} 个案例一级分类。",
    )
    return _json_chunk(categories)


def list_case_secondary_categories(primary_category: str) -> ToolChunk:
    """列出指定一级分类下的二级分类。

    Args:
        primary_category: 已浏览到的案例一级分类。
    """

    context = current_context()
    if primary_category not in context.browsed_case_primary_categories:
        raise WorkflowStateError("必须先浏览案例一级分类")
    categories = context.case_library.list_secondary_categories(
        primary_category,
    )
    context.browsed_case_secondary_categories.update(
        (primary_category, category) for category in categories
    )
    context.observe(
        "tool",
        "list_case_secondary_categories",
        f"一级分类“{primary_category}”下返回 {len(categories)} 个二级分类。",
    )
    return _json_chunk(categories)


def find_case_candidates(
    primary_category: str,
    secondary_category: str,
    company_code: str | None = None,
    limit: int = 15,
) -> ToolChunk:
    """按已浏览分类筛选历史案例候选。

    Args:
        primary_category: 案例一级分类。
        secondary_category: 已浏览的案例二级分类。
        company_code: 可选的上市公司证券代码。
        limit: 返回候选数量，范围 1 到 100。
    """

    context = current_context()
    if primary_category not in context.browsed_case_primary_categories:
        raise WorkflowStateError("必须先浏览案例一级分类")
    if (
        primary_category,
        secondary_category,
    ) not in context.browsed_case_secondary_categories:
        raise WorkflowStateError("必须先浏览对应的案例二级分类")
    from xunjianagent.risk_hypothesis.industry import (
        IndustryMappingError,
        find_industry,
    )

    target_company_code = getattr(
        getattr(context, "task", None),
        "company_code",
        None,
    )
    industry_signal = None
    if target_company_code is not None:
        try:
            industry_signal = find_industry(target_company_code)
        except IndustryMappingError as error:
            context.observe(
                "tool",
                "find_case_candidates",
                "行业映射不可用，已降级为原有候选排序。",
                {
                    "fallback": "legacy_order",
                    "reason": str(error),
                },
            )
        else:
            if industry_signal is None:
                context.observe(
                    "tool",
                    "find_case_candidates",
                    "目标公司行业未命中，已降级为原有候选排序。",
                    {
                        "fallback": "legacy_order",
                        "reason": "target_industry_not_found",
                    },
                )
    candidates = context.case_library.find_cases(
        primary_category=primary_category,
        secondary_category=secondary_category,
        company_code=company_code,
        limit=limit,
        industry_signal=industry_signal,
    )
    candidates_with_refs = tuple(
        (context.case_source_access.register(candidate.source_id), candidate)
        for candidate in candidates
    )
    candidate_labels = "、".join(
        f"{case_ref}《{candidate.title}》"
        for case_ref, candidate in candidates_with_refs
    )
    summary = (
        f"筛选得到 {len(candidates)} 项历史案例候选：{candidate_labels}。"
        if candidate_labels
        else "筛选得到 0 项历史案例候选。"
    )
    context.observe(
        "tool",
        "find_case_candidates",
        summary,
        {
            "candidates": [
                {
                    "case_ref": case_ref,
                    "source_id": candidate.source_id,
                    "title": candidate.title,
                    "industry": candidate.industry,
                }
                for case_ref, candidate in candidates_with_refs
            ],
        },
    )
    return _json_chunk(
        tuple(
            {
                "case_ref": case_ref,
                "title": candidate.title,
                "performance": candidate.performance,
                "industry": candidate.industry,
            }
            for case_ref, candidate in candidates_with_refs
        ),
    )


def read_historical_case(case_ref: CaseRef) -> ToolChunk:
    """读取一项历史案例的原文及页码定位。

    Args:
        case_ref: 候选筛选返回的正整数案例句柄。
    """

    context = current_context()
    try:
        source_id = context.case_source_access.resolve(case_ref)
    except ValueError as error:
        raise WorkflowStateError(str(error)) from error
    source = context.case_library.read_case(source_id)
    context.case_source_access.record_read(case_ref)
    context.observe(
        "tool",
        "read_historical_case",
        f"已读取候选案例 {case_ref}《{source.title}》，"
        f"页码 {source.locator.page_numbers}。",
        {
            "case_ref": case_ref,
            "source_id": source_id,
            "title": source.title,
        },
    )
    return _json_chunk(
        {
            "case_ref": case_ref,
            "quoted_text": source.quoted_text,
        },
    )


def select_case_quote(case_ref: CaseRef) -> EvidenceSelection:
    """选择本次已读取历史案例的完整可引用原文。"""

    context = current_context()
    try:
        source_id = context.case_source_access.resolve_read(case_ref)
    except ValueError as error:
        raise WorkflowStateError(str(error)) from error
    return context.case_library.read_case(source_id).select_quote()


def _json_chunk(value: object) -> ToolChunk:
    return ToolChunk(
        content=[
            TextBlock(
                text=json.dumps(value, ensure_ascii=False),
            ),
        ],
        state=ToolResultState.SUCCESS,
    )


search_similar_cases_tool = FunctionTool(
    search_similar_cases,
    is_read_only=True,
    is_concurrency_safe=False,
)
list_case_primary_categories_tool = FunctionTool(
    list_case_primary_categories,
    is_read_only=True,
    is_concurrency_safe=False,
)
list_case_secondary_categories_tool = FunctionTool(
    list_case_secondary_categories,
    is_read_only=True,
    is_concurrency_safe=False,
)
find_case_candidates_tool = FunctionTool(
    find_case_candidates,
    is_read_only=True,
    is_concurrency_safe=False,
)
read_historical_case_tool = FunctionTool(
    read_historical_case,
    is_read_only=True,
    is_concurrency_safe=False,
)
