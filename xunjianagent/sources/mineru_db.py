"""MinerU 全文库的 SQLite 访问隔离层。

本模块是 ``xunjianagent`` 对 ``mineru_testset_content.sqlite3`` 的唯一接触点：
所有 SQL、schema 校验、路径解析与文档选择语义都收敛在这里，库结构后续
演进时只需修改本模块，上层（``toc_index``）只见结构化对象。

数据库契约（以 ``mineru_batch_testset.py`` 的 ``open_database`` 为准）：

- ``documents(id, relative_pdf UNIQUE, title, code, year, page_count,
  chunk_count, item_count)``——``code`` 为证券代码（如 ``000036.SZ``）、
  ``year`` 为披露年目录（与旧索引 ``fiscal_year`` 同口径）；``doc_type`` 与
  ``doc_id`` 无独立列，从 ``relative_pdf`` 第三、四段解析；
- ``text_items(document_id, item_index, page_idx, text, text_level,
  heading_level)``——``heading_level`` 为正则二次识别的五级标题层级
  （1..5），NULL 表示正文（含尚未跑二次识别脚本的新文档，由上层回退识别）；
- ``table_items(document_id, item_index, page_idx, img_path, table_caption,
  table_footnote, table_body)``——``table_body`` 为 HTML 表格，标题和脚注
  可能是 JSON 字符串数组。

文档选择语义：主年报锚定任务基准披露年（或最新年报），补充报告取锚定
年及前一年的其他类型，主年报在前。
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from xunjianagent.sources.toc_rules import _NUMBER_RE  # noqa: F401（供上层复用）

# schema 校验的最小必需列：库后续加列不影响兼容，缺列则明确报错。
_REQUIRED_COLUMNS: dict[str, frozenset[str]] = {
    "documents": frozenset(
        {"id", "relative_pdf", "title", "code", "year", "page_count"}
    ),
    "text_items": frozenset(
        {"document_id", "item_index", "page_idx", "text", "heading_level"}
    ),
    "table_items": frozenset(
        {"document_id", "item_index", "page_idx", "table_body"}
    ),
}


class MineruSchemaError(RuntimeError):
    """库结构不符合本模块的契约（缺表或缺列）。"""


# relative_pdf 形如 ``000036.SZ/2023/annual_report/cn_1216706125.pdf``：
# 第三段为 doc_type（q1_report/q3_report 含数字）、第四段去后缀为 doc_id。
_RELATIVE_PDF_RE = re.compile(
    r"^(?P<code>[^/]+)/(?P<year>\d{4})/(?P<doc_type>[a-z0-9_]+)/(?P<doc_id>[^/]+)\.pdf$"
)


def parse_relative_pdf(relative_pdf: str) -> tuple[str, str]:
    """从 relative_pdf 解析 (doc_type, doc_id)；不匹配时抛 ValueError。"""
    match = _RELATIVE_PDF_RE.match(relative_pdf.strip())
    if match is None:
        raise ValueError(f"relative_pdf 路径格式异常: {relative_pdf!r}")
    stem = PurePosixPath(match.group("doc_id")).stem
    return match.group("doc_type"), stem


@dataclass(frozen=True, slots=True)
class DocumentSelection:
    """一份可装载文档的定位信息（已解析 doc_type/doc_id）。"""

    document_id: int
    relative_pdf: str
    title: str
    company_code: str
    fiscal_year: int
    doc_type: str
    doc_id: str
    page_count: int


@dataclass(frozen=True, slots=True)
class ContentBlock:
    """文档内容流中的单个块（text 或已文本化的 table）。"""

    item_index: int
    page_idx: int | None
    kind: str  # 'text' | 'table'
    text: str
    heading_level: int | None
    table_caption: str | None = None
    table_footnote: str | None = None


@dataclass(frozen=True, slots=True)
class CompanyTableSourceRef:
    """新版公司表格来源身份中可用于回源的稳定定位信息。"""

    company_code: str
    fiscal_year: int
    doc_type: str
    doc_id: str
    item_index: int


@dataclass(frozen=True, slots=True)
class TableSource:
    """公司信息库中的一张原始表格及其读者可见标注。"""

    table_body: str
    table_caption: str | None = None
    table_footnote: str | None = None


_COMPANY_TABLE_SOURCE_ID_RE = re.compile(
    r"^company:(?P<company_code>[^:]+):(?P<fiscal_year>\d{4}):"
    r"(?P<doc_type>[^:]+):(?P<doc_id>.+):item:(?P<item_index>\d+):table$"
)


def open_info_db(path: Path) -> sqlite3.Connection:
    """以只读方式打开 MinerU 库并校验 schema，返回连接（调用方负责关闭）。

    Raises:
        FileNotFoundError: 库文件不存在。
        MineruSchemaError: 缺表或缺必需列（提示重建或升级提取脚本）。
    """
    if not path.is_file():
        raise FileNotFoundError(f"MinerU信息库不存在: {path}")
    connection = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    try:
        for table, required in _REQUIRED_COLUMNS.items():
            rows = connection.execute(f"PRAGMA table_info({table})").fetchall()
            if not rows:
                raise MineruSchemaError(
                    f"MinerU信息库缺少表 {table}（库={path}）；"
                    f"请确认这是 mineru_batch_testset.py 产出的数据库。"
                )
            columns = {row[1] for row in rows}
            missing = required - columns
            if missing:
                raise MineruSchemaError(
                    f"MinerU信息库表 {table} 缺少列 {sorted(missing)}（库={path}）；"
                    f"库结构已变更，请升级 xunjianagent/sources/mineru_db.py。"
                )
    except Exception:
        connection.close()
        raise
    return connection


def parse_company_table_source_id(
    source_id: str,
) -> CompanyTableSourceRef | None:
    """解析新版公司表格来源身份；旧式或非表格来源返回 ``None``。"""

    match = _COMPANY_TABLE_SOURCE_ID_RE.fullmatch(source_id.strip())
    if match is None:
        return None
    return CompanyTableSourceRef(
        company_code=match.group("company_code"),
        fiscal_year=int(match.group("fiscal_year")),
        doc_type=match.group("doc_type"),
        doc_id=match.group("doc_id"),
        item_index=int(match.group("item_index")),
    )


def load_table_source(
    connection: sqlite3.Connection,
    source_id: str,
) -> TableSource | None:
    """按新版来源身份读取一张完整公司表格。

    ``source_id`` 已经由公司信息库生成并持久化，故这里仅做身份解析和
    精确定位，不根据引用文本猜测表格。找不到来源或来源不是表格时返回
    ``None``；数据库/schema/SQL 错误继续向调用方抛出，由报告层按单来源
    降级为持久化纯文本。
    """

    reference = parse_company_table_source_id(source_id)
    if reference is None:
        return None

    document_row: tuple[int, str] | None = None
    rows = connection.execute(
        """
        SELECT id, relative_pdf
        FROM documents
        WHERE code = ? AND year = ?
        ORDER BY relative_pdf
        """,
        (reference.company_code, reference.fiscal_year),
    ).fetchall()
    for document_id, relative_pdf in rows:
        try:
            doc_type, doc_id = parse_relative_pdf(relative_pdf)
        except ValueError:
            continue
        if doc_type == reference.doc_type and doc_id == reference.doc_id:
            document_row = (int(document_id), relative_pdf)
            break
    if document_row is None:
        return None

    table_columns = {
        row[1] for row in connection.execute("PRAGMA table_info(table_items)")
    }
    optional_columns = [
        column
        for column in ("table_caption", "table_footnote")
        if column in table_columns
    ]
    selected_columns = ", ".join([*optional_columns, "table_body"])
    row = connection.execute(
        f"""
        SELECT {selected_columns}
        FROM table_items
        WHERE document_id = ? AND item_index = ?
        """,
        (document_row[0], reference.item_index),
    ).fetchone()
    if row is None:
        return None
    optional_values = dict(zip(optional_columns, row[:-1], strict=True))
    table_body = row[-1]
    if not isinstance(table_body, str) or not table_body.strip():
        return None
    return TableSource(
        table_body=table_body,
        table_caption=decode_table_annotation(
            optional_values.get("table_caption"),
        )
        or None,
        table_footnote=decode_table_annotation(
            optional_values.get("table_footnote"),
        )
        or None,
    )


def read_table_source(path: Path, source_id: str) -> TableSource | None:
    """以只读连接按来源身份读取完整表格。"""

    if parse_company_table_source_id(source_id) is None:
        return None
    connection = open_info_db(path)
    try:
        return load_table_source(connection, source_id)
    finally:
        connection.close()


def _row_to_selection(row: sqlite3.Row) -> DocumentSelection:
    document_id, relative_pdf, title, code, year, page_count = row
    doc_type, doc_id = parse_relative_pdf(relative_pdf)
    return DocumentSelection(
        document_id=document_id,
        relative_pdf=relative_pdf,
        title=title or "",
        company_code=code,
        fiscal_year=int(year),
        doc_type=doc_type,
        doc_id=doc_id,
        page_count=int(page_count),
    )


def select_documents(
    connection: sqlite3.Connection,
    company_code: str,
    *,
    anchor_year: int | None = None,
) -> list[DocumentSelection]:
    """按公司选择可装载文档，语义与旧 ``match_toc_indices`` 一致。

    主年报 = anchor 年（缺省为全部候选最新年）或不晚于它的最新年报；
    补充 = 锚定年及前一年的非年报文档（年降序、relative_pdf 升序）；
    无年报时返回空列表（公司缺失/数据未补充时自然降级）。
    """
    rows = connection.execute(
        """
        SELECT id, relative_pdf, title, code, year, page_count
        FROM documents
        WHERE code = ?
        ORDER BY year, relative_pdf
        """,
        (company_code.strip(),),
    ).fetchall()
    candidates = [_row_to_selection(row) for row in rows]
    annuals = [item for item in candidates if item.doc_type == "annual_report"]
    if not annuals:
        return []
    if anchor_year is not None:
        eligible = [item for item in annuals if item.fiscal_year <= anchor_year]
        if not eligible:
            return []
        main = eligible[-1]  # ORDER BY year, relative_pdf 后取末位即最新
        window_year = anchor_year
    else:
        main = annuals[-1]
        window_year = main.fiscal_year
    window = {window_year, window_year - 1}
    supplements = [
        item
        for item in candidates
        if item.fiscal_year in window
        and item is not main
        and item.doc_type != "annual_report"
    ]
    supplements.sort(key=lambda item: (-item.fiscal_year, item.relative_pdf))
    return [main, *supplements]


def load_document_content(
    connection: sqlite3.Connection,
    document_id: int,
) -> list[ContentBlock]:
    """装载一份文档的有序内容块流（text 与 table 按 item_index 合并排序）。

    表格块在装载时即完成 HTML →「纯分隔、保留原字」的文本化，使上层拼接
    与引用子串校验无需感知表格格式。
    """
    text_rows = connection.execute(
        """
        SELECT item_index, page_idx, text, heading_level
        FROM text_items
        WHERE document_id = ?
        """,
        (document_id,),
    ).fetchall()
    table_columns = {
        row[1]
        for row in connection.execute("PRAGMA table_info(table_items)")
    }
    optional_table_columns = [
        column
        for column in ("table_caption", "table_footnote")
        if column in table_columns
    ]
    selected_table_columns = ", ".join(
        ["item_index", "page_idx", *optional_table_columns, "table_body"]
    )
    table_rows = connection.execute(
        f"""
        SELECT {selected_table_columns}
        FROM table_items
        WHERE document_id = ?
        """,
        (document_id,),
    ).fetchall()

    blocks: list[ContentBlock] = []
    for item_index, page_idx, text, heading_level in text_rows:
        if not text:
            continue
        blocks.append(
            ContentBlock(
                item_index=item_index,
                page_idx=page_idx,
                kind="text",
                text=text,
                heading_level=heading_level,
            )
        )
    for row in table_rows:
        item_index = row[0]
        page_idx = row[1]
        optional_values = dict(
            zip(optional_table_columns, row[2:-1], strict=True),
        )
        table_caption = optional_values.get("table_caption")
        table_footnote = optional_values.get("table_footnote")
        table_body = row[-1]
        rendered = table_to_text(table_caption, table_body, table_footnote)
        if not rendered:
            continue
        blocks.append(
            ContentBlock(
                item_index=item_index,
                page_idx=page_idx,
                kind="table",
                text=rendered,
                heading_level=None,
                table_caption=decode_table_annotation(table_caption) or None,
                table_footnote=decode_table_annotation(table_footnote) or None,
            )
        )
    blocks.sort(key=lambda block: block.item_index)
    return blocks


def html_table_to_text(table_body: str | None) -> str:
    """把 MinerU 的 HTML ``table_body`` 文本化为多行纯文本。

    与旧 docx 表格文本化策略一致：单元格保留原字、以空格连接，行间换行，
    不做全角/半角或空白规范化——Agent 从返回文本复制的子串可直接通过
    ``select_quote`` 的精确子串校验。
    """
    if not table_body:
        return ""
    row_text = re.sub(r"</tr>", "\n", table_body, flags=re.IGNORECASE)
    cell_text = re.sub(r"</t[dh]>", " ", row_text, flags=re.IGNORECASE)
    plain = re.sub(r"<[^>]+>", "", cell_text)
    lines = []
    for line in plain.splitlines():
        compact = line.strip()
        if compact:
            lines.append(compact)
    return "\n".join(lines)


def table_to_text(
    table_caption: str | None,
    table_body: str | None,
    table_footnote: str | None,
) -> str:
    """按标题、表体、脚注顺序组合一个完整表格内容项。"""

    parts: list[str] = []
    caption = decode_table_annotation(table_caption)
    if caption:
        parts.append(caption)
    body = html_table_to_text(table_body)
    if body:
        parts.append(body)
    footnote = decode_table_annotation(table_footnote)
    if footnote:
        parts.append(footnote)
    return "\n".join(parts)


def decode_table_annotation(value: object) -> str:
    """解码 MinerU 标注字段的 JSON 字符串数组并跳过空占位。"""

    if value is None:
        return ""
    if isinstance(value, list):
        return "\n".join(
            str(item).strip()
            for item in value
            if item is not None and str(item).strip()
        )
    text = str(value).strip()
    if not text or text == "[]":
        return ""
    try:
        decoded = json.loads(text)
    except (TypeError, ValueError):
        return text
    if isinstance(decoded, list):
        return "\n".join(
            str(item).strip()
            for item in decoded
            if item is not None and str(item).strip()
        )
    return text


# 旧内部调用名称保留，避免外部脚本在升级期间断裂。
_table_annotation_to_text = decode_table_annotation
