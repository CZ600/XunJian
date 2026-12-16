"""供 Agent 浏览、搜索和读取公司来源的工具。"""

import json
from dataclasses import asdict

from agentscope.message import TextBlock, ToolResultState
from agentscope.tool import FunctionTool, ToolChunk

from xunjianagent.sources import EvidenceSelection
from xunjianagent.tools.context import current_context
from xunjianagent.workflow import WorkflowStateError


class CompanySectionNotFoundError(ValueError):
    """提交选择器引用了不存在的公司公告章节。"""


class CompanyItemNotFoundError(ValueError):
    """提交选择器引用了章节中不存在的内容项。"""


def browse_company_sources(
    company_code: str,
    risk_point_id: str | None = None,
) -> ToolChunk:
    """浏览目标公司的候选材料摘要。

    Args:
        company_code: 上市公司证券代码。
        risk_point_id: 证据溯源阶段正在复核的风险点编号；其他阶段可省略。
    """

    context = current_context()
    _require_company(company_code)
    _require_risk_scope(risk_point_id)
    candidates = context.company_information.browse_sources(company_code)
    context.observe(
        "tool",
        "browse_company_sources",
        f"返回 {len(candidates)} 项公司候选来源。",
    )
    return ToolChunk(
        content=[
            TextBlock(
                text=json.dumps(
                    [asdict(candidate) for candidate in candidates],
                    ensure_ascii=False,
                ),
            ),
        ],
        state=ToolResultState.SUCCESS,
    )


def search_company_sources(
    company_code: str,
    query: str,
    risk_point_id: str | None = None,
) -> ToolChunk:
    """按查询词筛选目标公司的候选材料摘要。

    Args:
        company_code: 上市公司证券代码。
        query: 用于筛选标题、材料类型和摘要的查询词。
        risk_point_id: 证据溯源阶段正在复核的风险点编号；其他阶段可省略。
    """

    context = current_context()
    _require_company(company_code)
    _require_risk_scope(risk_point_id)
    candidates = context.company_information.search_sources(
        company_code,
        query=query,
    )
    context.observe(
        "tool",
        "search_company_sources",
        f"查询“{query}”返回 {len(candidates)} 项候选来源。",
    )
    return ToolChunk(
        content=[
            TextBlock(
                text=json.dumps(
                    [asdict(candidate) for candidate in candidates],
                    ensure_ascii=False,
                ),
            ),
        ],
        state=ToolResultState.SUCCESS,
    )


def read_company_source(
    company_code: str,
    source_id: str,
    risk_point_id: str | None = None,
) -> ToolChunk:
    """读取一项公司来源的可引用原文和定位。

    Args:
        company_code: 上市公司证券代码。
        source_id: 候选来源的不透明身份。
        risk_point_id: 证据溯源阶段正在复核的风险点编号；其他阶段可省略。
    """

    context = current_context()
    _require_company(company_code)
    scoped_risk_point_id = _require_risk_scope(risk_point_id)
    source = context.company_information.read_source(
        source_id,
        company_code=company_code,
    )
    context.risk_source_access.record_read(
        source_id,
        risk_point_id=scoped_risk_point_id,
    )
    context.observe(
        "tool",
        "read_company_source",
        f"已读取公司来源 {source_id}。",
    )
    return ToolChunk(
        content=[
            TextBlock(
                text=json.dumps(
                    {
                        "source_id": source.identity.source_id,
                        "title": source.title,
                        "locator": asdict(source.locator),
                        "quoted_text": source.quoted_text,
                        "content_fingerprint": source.content_fingerprint,
                    },
                    ensure_ascii=False,
                ),
            ),
        ],
        state=ToolResultState.SUCCESS,
    )


def select_company_quote(
    source_id: str,
    quote: str,
) -> EvidenceSelection:
    """从本次已读取的来源中选择可引用原文。

    数据库快照仍通过该函数按稳定 source_id 和连续原文校验。公司公告的
    新提交协议使用 ``select_company_item``；此函数保留给数据库及旧的
    内部调用，不接受新的内容项选择器以外的模型输入。
    """

    context = current_context()

    from xunjianagent.sources.database_sources import (
        is_database_source_id,
        read_database_source,
    )

    if is_database_source_id(source_id):
        # 数据库来源不查内存读取账本：回源是确定性查表，快照可完全
        # 重建，quote 连续匹配已保证引用真实；且跨轮恢复对话现场后
        # 账本清空，而模型不会重调统计工具，强制先读会结构性打回。
        try:
            excerpt = read_database_source(source_id)
        except ValueError as error:
            raise WorkflowStateError(str(error)) from error
        return excerpt.select_quote(quote)

    if not context.risk_source_access.was_read(source_id):
        raise WorkflowStateError(
            f"公司来源必须先由主 Agent 读取再引用：{source_id}",
        )
    toc_index = getattr(context, "toc_index", None)
    if toc_index is None:
        raise WorkflowStateError(
            f"未注入公司信息库（toc_index），无法回源来源 {source_id}。",
        )
    section = toc_index.read_section_text(source_id)
    if section is None:
        raise WorkflowStateError(
            f"未在公司信息库中找到来源 {source_id}。",
        )
    for item in section.items:
        if context.risk_source_access.was_read(item.source_id) and quote in item.content:
            return item.as_excerpt().select_quote(quote)
    raise ValueError("实际引用必须是已读取来源中的非空连续原文")


def select_company_item(
    entry_ref: str = "",
    item_no: int = 0,
    **legacy: object,
) -> EvidenceSelection:
    """按 ``entry_ref + item_no`` 选择已读取的完整公司内容项。"""

    context = current_context()
    if not entry_ref and "entry_id" in legacy:
        entry_ref = str(legacy["entry_id"])
    toc_index = getattr(context, "toc_index", None)
    if toc_index is None:
        raise WorkflowStateError(
            "未注入公司信息库（toc_index），无法解析公司内容项。",
        )
    entry_access = getattr(context, "company_entry_access", None)
    try:
        entry_id = (
            entry_access.resolve(entry_ref)
            if entry_access is not None
            else entry_ref
        )
    except ValueError as error:
        raise CompanySectionNotFoundError(
            "无效的公告条目句柄，请使用当前执行范围内工具返回的 entry_ref。",
        ) from error
    if toc_index.get_entry(entry_id) is None:
        raise CompanySectionNotFoundError(
            "未找到当前公告条目。"
            if entry_access is not None
            else f"未找到章节 {entry_id}。",
        )
    item = toc_index.resolve_section_item(entry_id, item_no)
    if item is None:
        raise CompanyItemNotFoundError(
            (
                f"未找到公告条目 {entry_ref} 的内容项 item_no={item_no}。"
                if entry_access is not None
                else f"未找到章节 {entry_id} 的内容项 item_no={item_no}。"
            ),
        )
    access = getattr(context, "risk_source_access", None)
    if access is None or not access.was_read(item.source_id):
        raise WorkflowStateError(
            "公司内容项必须先由当前风险验证执行范围的 read_section_text 返回后再引用："
            f"{entry_ref} item_no={item_no}",
        )
    return item.as_excerpt().select_quote()


def _require_company(company_code: str) -> None:
    if company_code != current_context().task.company_code:
        raise WorkflowStateError(
            "公司信息工具只能查询当前研判任务的目标公司",
        )


def _require_risk_scope(risk_point_id: str | None) -> str | None:
    context = current_context()
    try:
        return context.risk_source_access.resolve_risk_point_id(
            risk_point_id,
            allowed_risk_point_ids={
                risk.risk_point_id for risk in context.risk_points
            },
        )
    except ValueError as error:
        raise WorkflowStateError(str(error)) from error


browse_company_sources_tool = FunctionTool(
    browse_company_sources,
    is_read_only=True,
)
search_company_sources_tool = FunctionTool(
    search_company_sources,
    is_read_only=True,
)
read_company_source_tool = FunctionTool(
    read_company_source,
    is_read_only=True,
)
