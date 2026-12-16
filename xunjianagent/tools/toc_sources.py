"""公司信息库工具 —— 将 TocIndexTool 封装为 Agent 可调用的只读工具。

仿 ``company_sources.py`` 的层级浏览 + 门禁模式：
- list_doc_types：先查公司有哪些公告类型可读
- browse_toc / search_toc：浏览 A 区 TOC 树（可按 doc_type 过滤）
- list_accounts / search_accounts：浏览 C 区附注科目（可按 doc_type 过滤）
- read_section_text：按公告条目句柄批量读取原文
- get_risk_type_details：按需拉取风险清单成员明细

全部为只读工具，不触碰工作流业务状态。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agentscope.message import TextBlock, ToolResultState
from agentscope.tool import FunctionTool, ToolChunk

from xunjianagent.risk_catalog import (
    entries_for_primary,
    navigation_for,
    primary_categories,
)
from xunjianagent.tools.context import current_context

# ---- 风险清单加载 ----

_CATALOG_PATH = (
    Path(__file__).parents[1] / "risk_hypothesis" / "data" / "risk_catalog.json"
)

_catalog_cache: dict[str, Any] | None = None


def _load_catalog() -> dict[str, Any]:
    """惰性加载风险清单 JSON。"""
    global _catalog_cache
    if _catalog_cache is not None:
        return _catalog_cache
    if _CATALOG_PATH.is_file():
        with open(_CATALOG_PATH, 'r', encoding='utf-8') as fh:
            _catalog_cache = json.load(fh)
    else:
        _catalog_cache = {'entries': []}
    return _catalog_cache


# ---- 辅助函数 ----

def _to_json_chunk(
    payload: dict[str, Any],
    *,
    state: ToolResultState = ToolResultState.SUCCESS,
) -> ToolChunk:
    """把结构化 dict 包成 ToolChunk，并由调用方明确给出正式状态。"""
    return ToolChunk(
        content=[TextBlock(text=json.dumps(payload, ensure_ascii=False))],
        state=state,
    )


def _get_toc_index() -> Any:
    """从当前工具上下文获取 TocIndexTool 实例。"""
    context = current_context()
    toc_index = getattr(context, 'toc_index', None)
    if toc_index is None:
        raise RuntimeError(
            "TocIndexTool 未注入工具上下文（需在 tool_context 中设置 toc_index=...）"
        )
    return toc_index


def _entry_access() -> Any | None:
    """返回当前执行范围的公告条目句柄访问器。"""

    return getattr(current_context(), "company_entry_access", None)


def _canonical_entry_id(toc_index: Any, entry_id: str) -> str | None:
    resolver = getattr(toc_index, "canonical_entry_id", None)
    if callable(resolver):
        return resolver(entry_id)
    return entry_id


def _entry_ref(toc_index: Any, entry_id: str) -> str:
    canonical_id = _canonical_entry_id(toc_index, entry_id)
    if canonical_id is None:
        raise ValueError("公告条目无法建立稳定身份")
    access = _entry_access()
    if access is None:
        # 旧的内部调用没有 Agent 句柄上下文；仅用于兼容已有纯索引单测。
        return entry_id
    return access.register(canonical_id)


def _resolve_entry_ref(toc_index: Any, entry_ref: object) -> str:
    access = _entry_access()
    if access is None:
        if isinstance(entry_ref, str) and entry_ref.strip():
            return entry_ref
        raise ValueError("公告条目句柄必须是非空文本")
    canonical_id = access.resolve(entry_ref)
    if _canonical_entry_id(toc_index, canonical_id) is None:
        raise ValueError("公告条目句柄不再对应当前信息库")
    return canonical_id


def _safe_entry_ref(entry_ref: object) -> object:
    """错误结果只回显合法的 E 句柄，避免把内部定位串重新暴露给 Agent。"""

    access = _entry_access()
    if access is None:
        return entry_ref
    if not access.is_valid_handle(entry_ref):
        return None
    return entry_ref


def _public_entry_key() -> str:
    return 'entry_ref' if _entry_access() is not None else 'entry_id'


def _observe_index_results(
    tool_name: str,
    refs_and_ids: list[tuple[str, str]],
) -> None:
    """记录句柄与稳定身份映射供内部诊断，不把详情放入工具返回。"""

    observe = getattr(current_context(), "observe", None)
    if not callable(observe):
        return
    observe(
        "tool",
        tool_name,
        f"返回 {len(refs_and_ids)} 项公告条目。",
        {
            "entries": [
                {
                    "entry_ref": entry_ref,
                    "canonical_entry_id": canonical_id,
                }
                for entry_ref, canonical_id in refs_and_ids
            ],
        },
    )


def _entry_to_skeleton(e: Any, entry_ref: str) -> dict[str, Any]:
    """TocEntry → 纯导航骨架 dict（browse_toc 平铺模式用，无详情字段）。

    平铺全树时条目数多（单份年报数百条），preview/number_hits 会让返回体
    膨胀到数万字符；骨架只保留定位与下钻所需的最小字段。
    """
    payload: dict[str, Any] = {
        'level': e.level,
        'title': e.title,
        'page_actual': e.page_actual,
    }
    payload[
        'entry_ref' if _entry_access() is not None else 'entry_id'
    ] = entry_ref
    return payload


def _entry_to_dict(e: Any, entry_ref: str) -> dict[str, Any]:
    """TocEntry → 完整详情 dict（search_toc 直达 / 下钻叶子级用，含 preview）。"""
    payload: dict[str, Any] = {
        'level': e.level,
        'title': e.title,
        'page_actual': e.page_actual,
        'page_nominal': e.page_nominal,
        'preview': e.preview,
        'number_hits': list(e.number_hits),
    }
    payload[
        'entry_ref' if _entry_access() is not None else 'entry_id'
    ] = entry_ref
    return payload


def _account_to_dict(a: Any, entry_ref: str) -> dict[str, Any]:
    """AccountItem → dict（list_accounts / search_accounts 共用）。"""
    payload: dict[str, Any] = {
        'account_name': a.account_name,
        'section_path': a.section_path,
        'page_actual': a.page_actual,
        'page_nominal': a.page_nominal,
    }
    payload[
        'entry_ref' if _entry_access() is not None else 'item_id'
    ] = entry_ref
    return payload


# ---- 文档类型清单工具 ----

def list_doc_types(
    company_code: str,
) -> ToolChunk:
    """列出某公司在信息库中可用的文档（公告）类型。

    建议在查询具体章节前先调用此工具，了解该公司有哪些公告类型可读，
    再用 browse_toc / search_toc 按需指定 doc_type 过滤。常见类型包括：
    annual_report（年报）、semi_report（半年报）、q1_report（一季报）、
    q3_report（三季报）等。

    Args:
        company_code: 公司证券代码。
    """
    toc_index = _get_toc_index()
    doc_types = toc_index.list_doc_types(company_code)
    return _to_json_chunk({
        'ok': True,
        'count': len(doc_types),
        'doc_types': list(doc_types),
    })


# ---- TOC 浏览工具 ----

def browse_toc(
    company_code: str,
    section: str | None = None,
    doc_type: str | None = None,
    parent_entry_ref: str | None = None,
    **legacy: Any,
) -> ToolChunk:
    """浏览 A 区 TOC 树（披露文件目录结构），双模式：平铺全景 / 逐级下钻。

    不传 parent_entry_ref 时平铺返回全树纯骨架（entry_ref/level/title/page_actual，
    不含 preview 概览），一次调用即可建立全景导航；传 parent_entry_ref 时只返回
    该条目的直属子级——叶子条目带约 200 字 preview 概览与 number_hits，非叶子
    条目带 children_count 提示可继续下钻。

    推荐工作法：先平铺拿全景骨架 → 对可疑章节传其 entry_ref 下钻看子级概览 →
    用 read_section_text 回源读取原文。

    Args:
        company_code: 公司证券代码。
        section: 可选，按章节标题模糊过滤（如"管理层讨论"）。
        doc_type: 可选，限定文档类型（如 annual_report / semi_report）。
            不传则跨所有类型返回。
        parent_entry_ref: 可选，指定公告条目句柄则进入逐级下钻模式，返回其直属子级。
    """
    if parent_entry_ref is None:
        # 旧的 Python 内部调用兼容；FunctionTool schema 不暴露该参数。
        parent_entry_ref = legacy.pop("parent_entry_id", None)
    toc_index = _get_toc_index()
    if parent_entry_ref is None:
        entries = toc_index.browse_toc(
            company_code, section=section, doc_type=doc_type
        )
        mapped_entries: list[tuple[str, str]] = []
        flat_result: list[dict[str, Any]] = []
        for entry in entries:
            canonical_id = _canonical_entry_id(toc_index, entry.entry_id)
            if canonical_id is None:
                continue
            entry_ref = _entry_ref(toc_index, entry.entry_id)
            mapped_entries.append((entry_ref, canonical_id))
            flat_result.append(_entry_to_skeleton(entry, entry_ref))
        _observe_index_results("browse_toc", mapped_entries)
        return _to_json_chunk({
            'ok': True,
            'count': len(flat_result),
            'mode': 'flat',
            'entries': flat_result,
        })

    try:
        resolved_parent = _resolve_entry_ref(toc_index, parent_entry_ref)
        children = toc_index.browse_toc_children(
            company_code, parent_entry_id=resolved_parent, doc_type=doc_type
        )
    except ValueError:
        return _to_json_chunk({
            'ok': False,
            'error': (
                'parent_entry_ref 无效或不属于当前执行范围。'
                if _entry_access() is not None
                else f'parent_entry_id 不存在：{parent_entry_ref}'
            ),
            'hint': (
                '请先用平铺模式或 search_toc 获取当前执行范围内的 entry_ref。'
                if _entry_access() is not None
                else '请先用平铺模式（不传 parent_entry_id）或 search_toc 确认 entry_id。'
            ),
        }, state=ToolResultState.ERROR)
    if not children:
        payload: dict[str, Any] = {
            'ok': True,
            'count': 0,
            'mode': 'drill',
            'entries': [],
            'hint': '该条目无直属子级（已到叶子层级）。',
            'next': '叶子概览可经其父级下钻结果或 search_toc 查看；'
                    '原文用 read_section_text 读取。',
        }
        payload[
            'parent_entry_ref'
            if _entry_access() is not None
            else 'parent_entry_id'
        ] = parent_entry_ref
        return _to_json_chunk(payload)
    result: list[dict[str, Any]] = []
    drill_mappings: list[tuple[str, str]] = []
    for entry, is_leaf, children_count in children:
        canonical_id = _canonical_entry_id(toc_index, entry.entry_id)
        if canonical_id is None:
            continue
        entry_ref = _entry_ref(toc_index, entry.entry_id)
        drill_mappings.append((entry_ref, canonical_id))
        if is_leaf:
            item = _entry_to_dict(entry, entry_ref)
        else:
            item = _entry_to_skeleton(entry, entry_ref)
            item['children_count'] = children_count
        result.append(item)
    _observe_index_results("browse_toc", drill_mappings)
    payload = {
        'ok': True,
        'count': len(result),
        'mode': 'drill',
        'entries': result,
    }
    payload[
        'parent_entry_ref'
        if _entry_access() is not None
        else 'parent_entry_id'
    ] = parent_entry_ref
    return _to_json_chunk(payload)


def search_toc(
    company_code: str,
    query: str,
    doc_type: str | None = None,
) -> ToolChunk:
    """按关键词搜索 TOC 标题、preview 和 number_hits。

    Args:
        company_code: 公司证券代码。
        query: 搜索关键词（如"商誉""应收"）。
        doc_type: 可选，限定文档类型；不传则跨所有类型。
    """
    toc_index = _get_toc_index()
    entries = toc_index.search_toc(
        company_code, query=query, doc_type=doc_type
    )
    mapped_entries: list[tuple[str, str]] = []
    result: list[dict[str, Any]] = []
    for entry in entries:
        canonical_id = _canonical_entry_id(toc_index, entry.entry_id)
        if canonical_id is None:
            continue
        entry_ref = _entry_ref(toc_index, entry.entry_id)
        mapped_entries.append((entry_ref, canonical_id))
        result.append(_entry_to_dict(entry, entry_ref))
    _observe_index_results("search_toc", mapped_entries)
    return _to_json_chunk({
        'ok': True,
        'count': len(result),
        'query': query,
        'entries': result,
    })


# ---- C 区科目工具 ----

def list_accounts(
    company_code: str,
    doc_type: str | None = None,
) -> ToolChunk:
    """列出 C 区附注科目索引表。

    返回公告条目列表，每条含 entry_ref / account_name / section_path /
    page_actual / page_nominal。注意附注科目通常只存在于年报/半年报中。

    Args:
        company_code: 公司证券代码。
        doc_type: 可选，限定文档类型；不传则跨所有类型。
    """
    toc_index = _get_toc_index()
    items = toc_index.list_accounts(company_code, doc_type=doc_type)
    mapped_entries: list[tuple[str, str]] = []
    result: list[dict[str, Any]] = []
    for item in items:
        canonical_id = _canonical_entry_id(toc_index, item.item_id)
        if canonical_id is None:
            continue
        entry_ref = _entry_ref(toc_index, item.item_id)
        mapped_entries.append((entry_ref, canonical_id))
        result.append(_account_to_dict(item, entry_ref))
    _observe_index_results("list_accounts", mapped_entries)
    return _to_json_chunk({
        'ok': True,
        'count': len(result),
        'accounts': result,
    })


def search_accounts(
    company_code: str,
    account_keyword: str,
    doc_type: str | None = None,
) -> ToolChunk:
    """按科目名关键词搜索 C 区科目索引。

    Args:
        company_code: 公司证券代码。
        account_keyword: 科目名关键词（如"商誉""应收账款""存货"）。
        doc_type: 可选，限定文档类型；不传则跨所有类型。
    """
    toc_index = _get_toc_index()
    items = toc_index.search_accounts(
        company_code, account_keyword=account_keyword, doc_type=doc_type
    )
    mapped_entries = []
    result = []
    for item in items:
        canonical_id = _canonical_entry_id(toc_index, item.item_id)
        if canonical_id is None:
            continue
        entry_ref = _entry_ref(toc_index, item.item_id)
        mapped_entries.append((entry_ref, canonical_id))
        result.append(_account_to_dict(item, entry_ref))
    _observe_index_results("search_accounts", mapped_entries)
    return _to_json_chunk({
        'ok': True,
        'count': len(result),
        'keyword': account_keyword,
        'accounts': result,
    })


# ---- 原文读取工具（回源核心） ----

def read_section_text(
    entry_refs: list[str] | None = None,
    **legacy: Any,
) -> ToolChunk:
    """按公告条目句柄批量读取原文，返回按输入顺序排列的内容项数组。

    这是回源的核心：Agent 判断某条可疑后，用这个工具读取真实原文。
    每个章节结果包含标题、有序的段落/表格内容项和截断标记；来源定位、
    内容指纹和 canonical 来源身份不会暴露给 Agent。
    entry_ref 必须原样使用 browse/search/下钻返回的公告条目句柄，不能自行
    改写或推断。句柄只在当前执行范围内有效。

    批次中的每一项独立处理；成功读取的条目立即登记为已读取，即使同一批次
    还有其他条目失败。只要有一项失败，工具正式状态就是 ERROR，但不会丢弃
    其他成功结果。输入必须是列表，即使只有一个条目也必须传单元素列表。

    Args:
        entry_refs: 公告条目句柄列表（如 ["E1", "E2"]）。
    """
    legacy_entry_ids = entry_refs is None and "entry_ids" in legacy
    if entry_refs is None:
        # 旧的 Python/测试调用兼容；AgentScope schema 只暴露 entry_refs。
        entry_refs = legacy.pop("entry_ids", None)
    if not isinstance(entry_refs, list):
        return _to_json_chunk({
            'ok': False,
            'count': 0,
            'results': [],
            'errors': [{
                'type': (
                    'entry_refs_invalid'
                    if _entry_access() is not None
                    else 'entry_ids_invalid'
                ),
                'msg': (
                    'entry_refs 必须是列表；单条读取也必须传单元素列表'
                    if _entry_access() is not None
                    else 'entry_ids 必须是列表；单条读取也必须传单元素列表'
                ),
            }],
        }, state=ToolResultState.ERROR)
    if not entry_refs:
        return _to_json_chunk({
            'ok': False,
            'count': 0,
            'results': [],
            'errors': [{
                'type': (
                    'entry_refs_empty'
                    if _entry_access() is not None
                    else 'entry_ids_empty'
                ),
                'msg': 'entry_refs 不能为空' if _entry_access() is not None else 'entry_ids 不能为空',
            }],
        }, state=ToolResultState.ERROR)

    toc_index = _get_toc_index()
    context = current_context()
    results: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for index, entry_ref in enumerate(entry_refs):
        safe_ref = _safe_entry_ref(entry_ref)
        if not isinstance(entry_ref, str) or not entry_ref.strip():
            error = {
                'type': (
                    'entry_ref_invalid'
                    if _entry_access() is not None
                    else 'entry_id_invalid'
                ),
                'msg': (
                    'entry_ref 必须是非空文本'
                    if _entry_access() is not None
                    else 'entry_id 必须是非空文本'
                ),
            }
            results.append({
                'ok': False,
                _public_entry_key(): safe_ref,
                'errors': [error],
            })
            errors.append({'index': index, _public_entry_key(): safe_ref, **error})
            continue
        try:
            if legacy_entry_ids and _entry_access() is not None:
                # 仅兼容旧的内部 FunctionTool 调用；模型 schema 不暴露
                # entry_ids，新的 Agent 输入仍必须经过 E 句柄解析。
                canonical_entry_id = _canonical_entry_id(toc_index, entry_ref)
                if canonical_entry_id is None:
                    raise ValueError("旧来源定位不存在")
            else:
                canonical_entry_id = _resolve_entry_ref(toc_index, entry_ref)
            excerpt = toc_index.read_section_text(canonical_entry_id)
        except ValueError:
            item_error = {
                'type': (
                    'entry_ref_invalid'
                    if _entry_access() is not None
                    else 'read_failed'
                ),
                'msg': (
                    '公告条目句柄无效或不属于当前执行范围，请重新浏览或搜索。'
                    if _entry_access() is not None
                    else f'未找到条目：{entry_ref}'
                ),
            }
            results.append({
                'ok': False,
                _public_entry_key(): safe_ref,
                'errors': [item_error],
            })
            errors.append({'index': index, _public_entry_key(): safe_ref, **item_error})
            continue
        except Exception as error:
            item_error = {
                'type': 'read_failed',
                'msg': f'公告条目读取失败（{type(error).__name__}）。',
            }
            results.append({
                'ok': False,
                _public_entry_key(): safe_ref,
                'errors': [item_error],
            })
            errors.append({'index': index, _public_entry_key(): safe_ref, **item_error})
            continue
        if excerpt is None:
            item_error = {
                'type': 'entry_not_found',
                'msg': (
                    '当前公告条目无法读取，请重新浏览或搜索。'
                    if _entry_access() is not None
                    else f'未找到条目：{entry_ref}'
                ),
            }
            results.append({
                'ok': False,
                _public_entry_key(): safe_ref,
                'errors': [item_error],
            })
            errors.append({'index': index, _public_entry_key(): safe_ref, **item_error})
            continue

        # 记录实际返回的内容项（用于引用闭环校验）。章节选择器只在
        # submit_risk_point 中解析，账本始终保存 canonical 内容项身份。
        source_access = getattr(context, 'risk_source_access', None)
        if source_access is not None:
            for item in excerpt.items:
                source_access.record_read(
                    item.source_id,
                    risk_point_id=None,
                )
        # 回源工具的可观测事件（与旧 read_company_source 行为对齐）。
        observe = getattr(context, 'observe', None)
        if observe is not None:
            observe(
                'tool',
                'read_section_text',
                f'已读取公告原文 {entry_ref}。',
                {
                    'entry_ref': entry_ref,
                    'canonical_entry_id': canonical_entry_id,
                },
            )
        results.append({
            'ok': True,
            'title': excerpt.title,
            'items': [
                {
                    'item_no': item.item_no,
                    'type': item.type,
                    'content': item.content,
                }
                for item in excerpt.items
            ],
            'truncated': excerpt.truncated,
        })
        results[-1][_public_entry_key()] = entry_ref

    payload: dict[str, Any] = {
        'ok': not errors,
        'count': len(results),
        'results': results,
    }
    if errors:
        payload['errors'] = errors
    return _to_json_chunk(
        payload,
        state=(ToolResultState.ERROR if errors else ToolResultState.SUCCESS),
    )


# ---- 风险清单详情工具 ----

def get_risk_type_details(
    standard_name: str,
) -> ToolChunk:
    """按一级或二级标签名拉取风险标签定义明细。

    传入一级标签时返回其下全部二级条目；传入二级标签时返回单项条目。
    两种返回都包含定义、核查类型和默认核查路径。

    Args:
        standard_name: 一级或二级标签名（如"财务风险"或"毛利率异动"）。
    """
    catalog = _load_catalog()
    entries = catalog.get('entries', [])
    if standard_name in primary_categories():
        children = [
            {
                'id': entry['id'],
                'standard_name': entry['standard_name'],
                'primary_category': entry['primary_category'],
                'check_mode': entry.get('check_mode', 'mixed'),
                'navigation': navigation_for(entry),
                'members': entry.get('members', []),
            }
            for entry in entries_for_primary(standard_name)
        ]
        return _to_json_chunk({
            'ok': True,
            'granularity': 'primary',
            'primary_category': standard_name,
            'children': children,
        })
    for entry in entries:
        if entry.get('standard_name') == standard_name:
            return _to_json_chunk({
                'ok': True,
                'granularity': 'secondary',
                'id': entry['id'],
                'standard_name': entry['standard_name'],
                'primary_category': entry['primary_category'],
                'check_mode': entry.get('check_mode', 'mixed'),
                'navigation': navigation_for(entry),
                'members': entry.get('members', []),
            })
    return _to_json_chunk({
        'ok': False,
        'errors': [{
            'type': 'risk_not_found',
            'msg': (
                f'未找到风险标签：{standard_name}'
                '（请使用目录中的一级或二级标签名）'
            ),
        }],
    }, state=ToolResultState.ERROR)


# ---- FunctionTool 实例 ----

list_doc_types_tool = FunctionTool(list_doc_types, is_read_only=True)
browse_toc_tool = FunctionTool(
    browse_toc,
    is_read_only=True,
    is_concurrency_safe=False,
)
search_toc_tool = FunctionTool(
    search_toc,
    is_read_only=True,
    is_concurrency_safe=False,
)
list_accounts_tool = FunctionTool(
    list_accounts,
    is_read_only=True,
    is_concurrency_safe=False,
)
search_accounts_tool = FunctionTool(
    search_accounts,
    is_read_only=True,
    is_concurrency_safe=False,
)
read_section_text_tool = FunctionTool(
    read_section_text,
    is_read_only=True,
    is_concurrency_safe=False,
)
# ``read_section_text`` 保留 entry_ids 的 Python 内部兼容别名；Agent 可见契约
# 必须是必填的数组。FunctionTool 从带默认值的兼容签名推导出的 schema 会把
# entry_refs 错误地标成可选 union，这会让部分模型把数组序列化成字符串。
read_section_text_tool.input_schema["properties"]["entry_refs"] = {
    "description": '公告条目句柄列表（如 ["E1", "E2"]）。',
    "items": {"type": "string"},
    "type": "array",
}
read_section_text_tool.input_schema["required"] = ["entry_refs"]
get_risk_type_details_tool = FunctionTool(get_risk_type_details, is_read_only=True)
