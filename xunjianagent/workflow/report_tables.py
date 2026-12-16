"""报告来源表格的安全清理与长表投影。"""

from __future__ import annotations

from dataclasses import dataclass, field
from html import escape
from html.parser import HTMLParser
import re


_ALLOWED_TAGS = frozenset(
    {"table", "thead", "tbody", "tfoot", "tr", "th", "td"},
)
_ROW_ATTRS = frozenset({"rowspan", "colspan"})
_POSITIVE_INTEGER = re.compile(r"^[1-9][0-9]*$")
_SUPPRESSED_TAGS = frozenset({"script", "style"})


@dataclass(slots=True)
class _Node:
    tag: str
    attrs: tuple[tuple[str, str], ...] = ()
    children: list[_Node | str] = field(default_factory=list)


class _TableHtmlParser(HTMLParser):
    """只把白名单结构写入小型树，未知标签本身不会进入结果。"""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root: list[_Node | str] = []
        self._stack: list[_Node] = []
        self._suppressed_depth = 0

    def _append(self, value: _Node | str) -> None:
        if self._stack:
            self._stack[-1].children.append(value)
        else:
            self.root.append(value)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        normalized = tag.casefold()
        if self._suppressed_depth:
            if normalized in _SUPPRESSED_TAGS:
                self._suppressed_depth += 1
            return
        if normalized in _SUPPRESSED_TAGS:
            self._suppressed_depth = 1
            return
        if normalized not in _ALLOWED_TAGS:
            return
        kept_attrs: list[tuple[str, str]] = []
        for name, value in attrs:
            if name.casefold() not in _ROW_ATTRS or value is None:
                continue
            normalized_value = value.strip()
            if _POSITIVE_INTEGER.fullmatch(normalized_value):
                kept_attrs.append((name.casefold(), str(int(normalized_value))))
        node = _Node(normalized, tuple(kept_attrs))
        self._append(node)
        self._stack.append(node)

    def handle_startendtag(
        self,
        tag: str,
        attrs: list[tuple[str, str | None]],
    ) -> None:
        self.handle_starttag(tag, attrs)
        if tag.casefold() in _ALLOWED_TAGS and self._stack:
            self._stack.pop()

    def handle_endtag(self, tag: str) -> None:
        normalized = tag.casefold()
        if self._suppressed_depth:
            if normalized in _SUPPRESSED_TAGS:
                self._suppressed_depth -= 1
            return
        if normalized not in _ALLOWED_TAGS:
            return
        for index in range(len(self._stack) - 1, -1, -1):
            if self._stack[index].tag == normalized:
                del self._stack[index:]
                return

    def handle_data(self, data: str) -> None:
        if not self._suppressed_depth and data:
            self._append(escape(data, quote=False))

    def handle_comment(self, _data: str) -> None:
        return

    def handle_decl(self, _decl: str) -> None:
        return


@dataclass(frozen=True, slots=True)
class SanitizedTable:
    """清理后的完整表格与长表前五行投影。"""

    full_html: str
    compact_html: str
    row_count: int


def sanitize_table_html(table_body: str | None) -> SanitizedTable | None:
    """清理 MinerU 表格 HTML，并返回可安全嵌入报告的结构。"""

    if not table_body or not table_body.strip():
        return None
    parser = _TableHtmlParser()
    try:
        parser.feed(table_body)
        parser.close()
    except (ValueError, TypeError):
        return None
    table = _first_table(parser.root)
    if table is None:
        return None
    row_count = _count_rows(table)
    if row_count < 1:
        return None
    compact = _clone_with_row_limit(table, 5, [0])
    if compact is None:
        return None
    return SanitizedTable(
        full_html=_serialize(table),
        compact_html=_serialize(compact),
        row_count=row_count,
    )


def _first_table(nodes: list[_Node | str]) -> _Node | None:
    for node in nodes:
        if isinstance(node, _Node):
            if node.tag == "table":
                return node
            nested = _first_table(node.children)
            if nested is not None:
                return nested
    return None


def _count_rows(node: _Node) -> int:
    return sum(
        (1 if child.tag == "tr" else 0) + _count_rows(child)
        for child in node.children
        if isinstance(child, _Node)
    )


def _clone_with_row_limit(
    node: _Node,
    limit: int,
    row_state: list[int],
) -> _Node | None:
    if node.tag == "tr":
        row_number = row_state[0]
        row_state[0] += 1
        if row_number >= limit:
            return None
    clone = _Node(node.tag, node.attrs)
    for child in node.children:
        if isinstance(child, str):
            clone.children.append(child)
        else:
            copied = _clone_with_row_limit(child, limit, row_state)
            if copied is not None:
                clone.children.append(copied)
    return clone


def _serialize(node: _Node) -> str:
    attrs = "".join(
        f' {name}="{escape(value, quote=True)}"'
        for name, value in node.attrs
    )
    children = "".join(
        child if isinstance(child, str) else _serialize(child)
        for child in node.children
    )
    return f"<{node.tag}{attrs}>{children}</{node.tag}>"
