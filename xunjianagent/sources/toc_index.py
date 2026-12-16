"""公司信息库数据源层 —— MinerU 全文库的只读访问工具。

数据源为 ``mineru_testset_content.sqlite3``（MinerU 批量解析上市公司公告
得到的全文库，schema 与访问隔离见 ``mineru_db``）。装载时
（``from_sqlite``）按公司选择文档并从内容块流实时重建 TOC 导航与附注
科目索引；``read_section_text`` 直接按节的块范围拼接原文，不依赖外部
docx/PDF 文件。

多文档类型支持：每条索引记录携带 ``doc_type``，查询 API 可按类型过滤。
问询函/问询函回复属于 Agent 禁止阅读内容，通过 ``FORBIDDEN_DOC_TYPES``
黑名单在装载期直接拒绝。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from xunjianagent.sources import mineru_db
from xunjianagent.sources.toc_rules import (
    C_ZONE_END_RE,
    _ACCOUNT_RE,
    _C_ZONE_START,
    _DIR_TAIL_RE,
    _NUMBER_RE,
    heading_level_of,
    is_b_zone,
)
from xunjianagent.sources.types import (
    SourceExcerpt,
    SourceIdentity,
    SourceKind,
    SourceLocator,
    fingerprint_text,
)


# 管理层讨论与分析（MD&A）的章节别名归一化表。
# search_toc 是纯子串匹配、无同义词表：年报第三节标题在全部公司高度统一为
# "管理层讨论与分析"，但上交所模板（如 600071.SH）下有 "经营情况讨论与分析" 子节，
# 旧版年报用 "董事会报告"。若 LLM 用这些别名去搜，对深交所公司会全部落空。
# 此处把完整命中的别名归一到 catalog 通用的 "管理层讨论与分析"，保证 MD&A 稳定定位。
_SECTION_ALIASES: dict[str, str] = {
    "经营情况讨论与分析": "管理层讨论与分析",
    "经营分析": "管理层讨论与分析",
    "经营情况": "管理层讨论与分析",
    "董事会报告": "管理层讨论与分析",
}


def _normalize_section_query(query: str) -> str:
    """把 MD&A 别名归一到通用词；非别名原样返回（去空格后精确匹配，避免子串误伤）。"""

    compact = "".join(query.split())
    return _SECTION_ALIASES.get(compact, query)


# 禁止索引/禁止访问的文档类型黑名单。
# 问询函/问询函回复属于评测期 Agent 禁止阅读的内容（风险验证本质是预测"是否会被
# 问询"，若 Agent 能读到历史问询函即等同于看到答案集，会破坏问询预测与验证的有效性）。
# 该黑名单作为单一事实来源：装载期据此直接 raise，避免静默漏放。
FORBIDDEN_DOC_TYPES: frozenset[str] = frozenset({"inquiry_letter", "inquiry_reply"})


@dataclass(frozen=True, slots=True)
class TocEntry:
    """A 区 TOC 树的单个节点（纯导航元数据，不存原文全文）。"""

    entry_id: str
    """不透明定位串，如 ``toc:000038.SZ:2021:annual_report:P18``（新式）或
    ``toc:000038.SZ:2021年报:P18``（老式，加载时自动迁移为新式）。"""

    level: int
    """层级：JSON 索引为 1-3（第X节/一、/1、）；MinerU 全文库为五级标题
    层级 1-5（第X节/一、/（一）/1、/（1））。"""

    title: str
    """章节标题（已清 ``\\u0007`` 残留）。"""

    page_actual: int
    """Word 物理页（封面第 1 页）→ 对应 ``SourceLocator.page_numbers``。
    MinerU 全文库路径为 PDF 物理页（page_idx + 1）。"""

    page_nominal: int | None
    """页脚标注页 → 对应 ``SourceLocator.printed_pages``。"""

    preview: str = ''
    """零成本增强：该页首段前 200 字。"""

    number_hits: tuple[str, ...] = ()
    """零成本增强：正则抽取的金额/百分比列表。"""

    item_index_start: int = -1
    """MinerU 全文库路径：该节标题块在文档内容流中的 item_index（含标题块
    自身）；-1 表示该条目无内容流范围（JSON 索引路径）。"""

    item_index_end: int = -1
    """MinerU 全文库路径：内容流排他上界（下一同级/更高级标题块或流末）。"""


@dataclass(frozen=True, slots=True)
class SectionContentItem:
    """章节内一个可被 Agent 选择的完整段落或表格。"""

    item_no: int
    type: str
    content: str
    source_id: str = field(repr=False)
    title: str = field(repr=False)
    locator: SourceLocator = field(repr=False)
    content_fingerprint: str = field(repr=False)

    def as_excerpt(self) -> SourceExcerpt:
        """把内部内容项转换为来源层的受控证据对象。"""

        return SourceExcerpt(
            identity=SourceIdentity(
                kind=SourceKind.COMPANY,
                source_id=self.source_id,
            ),
            title=self.title,
            quoted_text=self.content,
            locator=self.locator,
            content_fingerprint=self.content_fingerprint,
        )


@dataclass(frozen=True, slots=True)
class SectionText:
    """一次章节读取返回的标题、内容项和截断标记。"""

    entry_id: str
    title: str
    items: tuple[SectionContentItem, ...]
    truncated: bool
    # 以下两个属性仅供仍使用旧来源对象的内部适配器读取，工具 JSON 不会序列化。
    locator: SourceLocator | None = field(default=None, repr=False)
    content_fingerprint: str = field(default="", repr=False)

    @property
    def quoted_text(self) -> str:
        """兼容旧的内部调用，返回内容项按顺序拼接的文本。"""

        return "\n".join(item.content for item in self.items)

    def select_quote(self, quoted_text: str | None = None):
        """兼容旧测试/调用，将引用归入命中的单个内容项。"""

        selected = self.quoted_text if quoted_text is None else quoted_text
        if not selected:
            raise ValueError("实际引用必须是已读取来源中的非空连续原文")
        for item in self.items:
            if selected in item.content:
                return item.as_excerpt().select_quote(selected)
        if self.locator is not None:
            return SourceExcerpt(
                identity=SourceIdentity(
                    kind=SourceKind.COMPANY,
                    source_id=f"{self.entry_id}:legacy",
                ),
                title=self.title,
                quoted_text=self.quoted_text,
                locator=self.locator,
                content_fingerprint=(
                    self.content_fingerprint
                    or fingerprint_text(self.quoted_text)
                ),
            ).select_quote(selected)
        raise ValueError("实际引用必须是已读取来源中的非空连续原文")


@dataclass(frozen=True, slots=True)
class AccountItem:
    """C 区附注科目索引表的单条（纯导航元数据）。"""

    item_id: str
    """如 ``acc:000038.SZ:2021:annual_report:商誉:P134``（新式）或
    ``acc:000038.SZ:2021年报:商誉:P134``（老式，加载时自动迁移为新式）。"""

    account_name: str
    """科目名，如"商誉""应收账款"。"""

    section_path: str
    """所属章节路径，如"1. 商誉"。"""

    page_actual: int
    """Word 物理页。"""

    page_nominal: int | None
    """页脚标注页。"""

    item_index_start: int = -1
    """科目标题在文档内容流中的位置。"""

    item_index_end: int = -1
    """科目内容范围的排他上界。"""


def _account_item_index_start(account: AccountItem) -> int:
    """取得附注科目锚点；兼容尚未携带范围字段的旧内存记录。"""

    if account.item_index_start >= 0:
        return account.item_index_start
    marker = ":P"
    suffix = account.item_id.rsplit(marker, 1)[-1]
    if account.item_id.endswith(suffix) and suffix.isdigit():
        return int(suffix)
    return -1


def _toc_entry_index_start(entry: TocEntry) -> int:
    """取得目录条目锚点；兼容尚未携带范围字段的旧内存记录。"""

    if entry.item_index_start >= 0:
        return entry.item_index_start
    marker = ":P"
    suffix = entry.entry_id.rsplit(marker, 1)[-1]
    if entry.entry_id.endswith(suffix) and suffix.isdigit():
        return int(suffix)
    return -1


@dataclass(frozen=True, slots=True)
class _IndexRecord:
    """内部存储记录：将 TocEntry/AccountItem 按公司+文档分组索引。"""

    company_code: str
    fiscal_year: int
    document_ref: str
    """文档引用文件名（relative_pdf 的 basename，如 ``cn_1216706125.pdf``）。"""

    toc_entries: tuple[TocEntry, ...]
    account_items: tuple[AccountItem, ...]
    doc_type: str
    """文档类型，如 ``annual_report``/``semi_report``/``q1_report`` 等。"""

    doc_id: str
    """同类型同年度多文档时的区分标识（PDF 文件名去后缀，如 ``cn_1216706125``）。"""

    content_blocks: tuple[Any, ...] = ()
    """该文档按 item_index 排序的内容块流（text 与已文本化的 table，见
    ``mineru_db.ContentBlock``）。``read_section_text`` 按节的 item_index
    范围构造内容项，不依赖外部 docx/PDF 文件。"""

    title: str = ''
    """documents.title（识别出的文档标题）。"""


def _collect_children(
    entries: tuple[TocEntry, ...],
    parent_idx: int,
) -> tuple[tuple[TocEntry, bool, int], ...]:
    """收集 entries[parent_idx] 的直属子级，并判定叶子、统计各子级的直属子级数。

    扫描规则（与内容项构造使用同一节边界判定）：
    - 从 parent 的下一项向后，遇到 ``level <= parent.level`` 即到达兄弟边界、停止；
    - ``level == parent.level + 1`` 是直属子级；
    - 更深层（``level > parent.level + 1``）的孙级不单独返回，但计入其所属
      子级的 descendants 计数与叶子判定。

    叶子判定：子级条目到其下一个 ``level <= 自身 level`` 条目的区间内不存在
    ``level == 自身 level + 1`` 的条目。
    """
    parent_level = entries[parent_idx].level
    n = len(entries)
    children: list[tuple[TocEntry, bool, int]] = []
    i = parent_idx + 1
    while i < n and entries[i].level > parent_level:
        child = entries[i]
        if child.level == parent_level + 1:
            # 向后扫该 child 的直属区间：统计直属子级数，同时判定叶子
            # （找到一个更深层条目即可断定非叶子）。
            count = 0
            is_leaf = True
            j = i + 1
            while j < n and entries[j].level > child.level:
                if entries[j].level == child.level + 1:
                    count += 1
                    is_leaf = False
                j += 1
            children.append((child, is_leaf, count))
        i += 1
    return tuple(children)


def _build_record_from_blocks(
    selection: mineru_db.DocumentSelection,
    content_blocks: tuple[Any, ...],
) -> _IndexRecord:
    """从 MinerU 内容块流重建单文档的索引记录（TOC 树 + 附注科目）。

    标题块判定：``heading_level`` 非空（新文档未跑二次识别时回退
    ``toc_rules.heading_level_of`` 正则），再经 B 区报表行黑名单过滤
    （"一、流动资产："类报表行会带编号前缀命中标题模式但不是章节）。
    level 1 标题按全文去重，抑制目录页与正文标题的重复条目。
    """
    code = selection.company_code
    year = selection.fiscal_year
    doc_type = selection.doc_type
    doc_id = selection.doc_id
    prefix = f"{code}:{year}:{doc_type}:{doc_id}"

    headings: list[tuple[int, int, int, str]] = []
    seen_l1: set[str] = set()
    heading_indexes: set[int] = set()
    for block in content_blocks:
        if block.kind != "text":
            continue
        title = block.text.strip()
        level = (
            block.heading_level
            if block.heading_level is not None
            else heading_level_of(title)
        )
        if level is None:
            continue
        if not title or is_b_zone(title):
            continue
        if level == 1:
            if title in seen_l1:
                continue
            seen_l1.add(title)
        headings.append((block.item_index, block.page_idx or 0, level, title))
        heading_indexes.add(block.item_index)

    # 节边界：到下一个 level <= 自身 的标题块（排他）；无后继则到流末。
    last_index = content_blocks[-1].item_index if content_blocks else 0
    toc_entries: list[TocEntry] = []
    for i, (item_index, page_idx, level, title) in enumerate(headings):
        end = last_index + 1
        for j in range(i + 1, len(headings)):
            if headings[j][2] <= level:
                end = headings[j][0]
                break
        preview, number_hits = _preview_and_hits(
            content_blocks, item_index, end, heading_indexes
        )
        toc_entries.append(
            TocEntry(
                entry_id=f"toc:{prefix}:P{item_index}",
                level=level,
                title=title,
                page_actual=page_idx + 1,
                page_nominal=None,
                preview=preview,
                number_hits=number_hits,
                item_index_start=item_index,
                item_index_end=end,
            )
        )

    account_items = _rebuild_account_items(prefix, content_blocks)

    return _IndexRecord(
        company_code=code,
        fiscal_year=year,
        document_ref=selection.relative_pdf.rsplit("/", 1)[-1],
        toc_entries=tuple(toc_entries),
        account_items=tuple(account_items),
        doc_type=doc_type,
        doc_id=doc_id,
        content_blocks=content_blocks,
        title=selection.title,
    )


# preview 截断长度与 number_hits 扫描的正文窗口（对齐旧索引零成本增强的量级）。
_PREVIEW_MAX_CHARS = 200
_HITS_SCAN_CHARS = 500
_HITS_MAX_COUNT = 20


def _preview_and_hits(
    content_blocks: tuple[Any, ...],
    start: int,
    end: int,
    heading_indexes: set[int],
) -> tuple[str, tuple[str, ...]]:
    """取节范围内首个非标题文本块作 preview，并对窗口内正文抽取 number_hits。"""
    preview = ""
    hits: list[str] = []
    total = 0
    for block in content_blocks:
        if block.item_index <= start:
            continue
        if block.item_index >= end:
            break
        if not preview and block.item_index not in heading_indexes:
            preview = block.text[:_PREVIEW_MAX_CHARS]
        hits.extend(_NUMBER_RE.findall(block.text))
        total += len(block.text)
        if total >= _HITS_SCAN_CHARS:
            break
    return preview, tuple(hits[:_HITS_MAX_COUNT])


def _rebuild_account_items(
    prefix: str,
    content_blocks: tuple[Any, ...],
) -> list[AccountItem]:
    """从内容块流重建 C 区附注科目索引（状态机与旧 nocom 提取器同源）。

    C 区入口 = "七、合并财务报表项目注释"（排除带页码尾巴的目录条目），
    出口 = "八、"及之后的后续大节；科目行 = 科目名白名单正则命中（``1、
    货币资金`` 等编号前缀形态）。每个内容位置都是独立公告条目，即使科目名
    重复也不按标题合并。
    """
    items: list[AccountItem] = []
    in_c_zone = False
    current: AccountItem | None = None
    current_position: int | None = None
    last_index = content_blocks[-1].item_index if content_blocks else 0

    def close_current(end: int) -> None:
        nonlocal current, current_position
        if current is None or current_position is None:
            return
        items[current_position] = AccountItem(
            item_id=current.item_id,
            account_name=current.account_name,
            section_path=current.section_path,
            page_actual=current.page_actual,
            page_nominal=current.page_nominal,
            item_index_start=current.item_index_start,
            item_index_end=end,
        )
        current = None
        current_position = None

    for block in content_blocks:
        if block.kind != "text":
            continue
        text = block.text.strip()
        if not text:
            continue
        if _C_ZONE_START.match(text) and not _DIR_TAIL_RE.search(text):
            in_c_zone = True
            continue
        if not in_c_zone:
            continue
        if C_ZONE_END_RE.match(text) and len(text) < 30:
            close_current(block.item_index)
            break
        match = _ACCOUNT_RE.match(text)
        if match is None:
            continue
        account_name = match.group(1)
        close_current(block.item_index)
        current = AccountItem(
            item_id=f"acc:{prefix}:{account_name}:P{block.item_index}",
            account_name=account_name,
            section_path=text,
            page_actual=(block.page_idx or 0) + 1,
            page_nominal=None,
            item_index_start=block.item_index,
            item_index_end=-1,
        )
        items.append(current)
        current_position = len(items) - 1
    close_current(last_index + 1)
    return items


class TocIndexTool:
    """公司信息库（MinerU 全文库）的只读访问工具。

    提供公告文档的浏览、搜索、读取原文等方法；通常经 ``from_sqlite``
    工厂构造。所有访问均为只读。
    """

    def __init__(self, records: list[_IndexRecord]) -> None:
        """直接构造（通常用 ``from_sqlite`` 工厂方法）。

        Args:
            records: 索引记录列表（每份文档一条，含内容块流）。
        """
        self._records = tuple(records)
        # 构建快速查找索引
        self._entries_by_id: dict[str, TocEntry] = {}
        self._accounts_by_id: dict[str, AccountItem] = {}
        # entry_id → 所属 _IndexRecord。read_section_text 据此取该文档的
        # 内容块流按节拼接回源，多文档加载时不会跨文档串档。
        self._record_by_entry: dict[str, _IndexRecord] = {}
        self._canonical_entry_id_by_id: dict[str, str] = {}
        for rec in self._records:
            for entry in rec.toc_entries:
                self._entries_by_id[entry.entry_id] = entry
                self._record_by_entry[entry.entry_id] = rec
                self._canonical_entry_id_by_id[entry.entry_id] = entry.entry_id
            account_starts = {
                acc.item_id: _account_item_index_start(acc)
                for acc in rec.account_items
            }
            for acc in rec.account_items:
                self._accounts_by_id[acc.item_id] = acc
                start = account_starts[acc.item_id]
                matching_entry = next(
                    (
                        entry
                        for entry in rec.toc_entries
                        if (
                            start >= 0
                            and _toc_entry_index_start(entry) == start
                        )
                    ),
                    None,
                )
                later_starts = [
                    value
                    for value in account_starts.values()
                    if value >= 0 and value > start
                ]
                end = (
                    acc.item_index_end
                    if acc.item_index_end >= 0
                    else min(later_starts, default=(
                        rec.content_blocks[-1].item_index + 1
                        if rec.content_blocks
                        else max(start + 1, 0)
                    ))
                )
                readable_entry = matching_entry or TocEntry(
                    entry_id=acc.item_id,
                    level=5,
                    title=acc.account_name,
                    page_actual=acc.page_actual,
                    page_nominal=acc.page_nominal,
                    item_index_start=start,
                    item_index_end=end,
                )
                self._entries_by_id[acc.item_id] = readable_entry
                self._record_by_entry[acc.item_id] = rec
                self._canonical_entry_id_by_id[acc.item_id] = (
                    matching_entry.entry_id
                    if matching_entry is not None
                    else acc.item_id
                )

    @classmethod
    def from_sqlite(
        cls,
        db_path: Path,
        *,
        company_code: str,
        anchor_year: int | None = None,
    ) -> TocIndexTool:
        """从 MinerU 全文库按公司装载（``mineru_testset_content.sqlite3``）。

        文档选择语义与旧 JSON 索引的 ``match_toc_indices`` 一致：主年报锚定
        ``anchor_year``（缺省取最新年报），补充报告取锚定年及前一年的其他
        类型，年报在前。公司数据未补充时自然返回空记录（查询 API 空结果）。

        TOC 与附注科目在装载期从内容块流实时重建（不维护派生表，库随时
        重建/补充文档零同步成本）：标题块 = ``heading_level`` 非空（缺失回退
        五级正则），经 B 区报表行黑名单过滤；``read_section_text`` 直接按节
        的 item_index 范围从块流拼接，不依赖外部 docx/PDF 文件。

        Args:
            db_path: MinerU 全文库路径。
            company_code: 公司证券代码。
            anchor_year: 任务基准披露年；缺省按最新年报锚定。

        Raises:
            FileNotFoundError: 库文件不存在。
            mineru_db.MineruSchemaError: 库结构不符合契约。
            ValueError: 选中文档含 ``FORBIDDEN_DOC_TYPES``（问询函安全边界，
                装载期显式失败而非静默跳过）。
        """
        connection = mineru_db.open_info_db(db_path)
        try:
            selections = mineru_db.select_documents(
                connection, company_code, anchor_year=anchor_year
            )
            for selection in selections:
                if selection.doc_type in FORBIDDEN_DOC_TYPES:
                    raise ValueError(
                        f"拒绝装载禁止类型的文档（doc_type="
                        f"{selection.doc_type!r}）：问询函/问询函回复属于 "
                        f"Agent 禁止阅读内容，不可进入信息库。"
                        f" 文档={selection.relative_pdf}"
                    )
            records = [
                _build_record_from_blocks(
                    selection,
                    tuple(
                        mineru_db.load_document_content(
                            connection, selection.document_id
                        )
                    ),
                )
                for selection in selections
            ]
        finally:
            connection.close()
        return cls(records=records)

    # ---- 查询 API ----

    def list_doc_types(self, company_code: str) -> tuple[str, ...]:
        """列出某公司在信息库中可用的文档类型。

        供 ReAct Agent 在查询前先了解该公司有哪些公告类型可读，避免盲搜。
        例如 ``('annual_report', 'semi_report', 'q1_report')``。

        Args:
            company_code: 公司代码。

        Returns:
            按出现顺序去重的 doc_type 元组（可能为空）。
        """
        seen: list[str] = []
        for rec in self._records:
            if rec.company_code == company_code and rec.doc_type not in seen:
                seen.append(rec.doc_type)
        return tuple(seen)

    def latest_period(self, company_code: str, doc_type: str) -> int | None:
        """返回某公司某文档类型在信息库中的最新披露年（索引年份）。

        披露年与量化模型特征表的样本披露日年份同源（如 2024 目录的年报 =
        2023 年度报告，披露日 2024-03-29，索引年份 2024），供执行层解析
        任务的基准报告期。记录缺失时返回 None。

        Args:
            company_code: 公司代码。
            doc_type: 文档类型，如 ``annual_report``/``semi_report``/``q1_report``。

        Returns:
            最新披露年；该公司该文档类型无记录时返回 None。
        """
        years = [
            rec.fiscal_year
            for rec in self._records
            if rec.company_code == company_code and rec.doc_type == doc_type
        ]
        return max(years) if years else None

    def browse_toc(
        self,
        company_code: str,
        *,
        section: str | None = None,
        doc_type: str | None = None,
    ) -> tuple[TocEntry, ...]:
        """浏览 A 区 TOC 树，可选按 section / doc_type 过滤。

        Args:
            company_code: 公司代码。
            section: 可选，按章节标题模糊过滤（如"管理层讨论"）。
            doc_type: 可选，限定文档类型（如 ``annual_report``/``semi_report``）。
                不传则跨所有类型返回，保持向后兼容。

        Returns:
            匹配的 TocEntry 元组（可能为空）。
        """
        result: list[TocEntry] = []
        for rec in self._records:
            if rec.company_code != company_code:
                continue
            if doc_type is not None and rec.doc_type != doc_type:
                continue
            for entry in rec.toc_entries:
                if section and section not in entry.title:
                    continue
                result.append(entry)
        return tuple(result)

    def browse_toc_children(
        self,
        company_code: str,
        *,
        parent_entry_id: str,
        doc_type: str | None = None,
    ) -> tuple[tuple[TocEntry, bool, int], ...]:
        """分级下钻：返回指定条目的直属子级及叶子标记、子级计数。

    直属子级 = parent 之后 ``level == parent.level + 1`` 的条目；向后扫描到
    ``level <= parent.level``（兄弟或更高层级标题）即停止；更深层（level >
    parent.level + 1）的孙级条目不单独返回。父子关系与内容项构造的节边界
    判定一致，按 level + 文档内顺序推断。

        Args:
            company_code: 公司代码。
            parent_entry_id: 父条目 entry_id。
            doc_type: 可选，限定文档类型；与 parent 所属类型不符时不参与匹配。

        Returns:
            ``(子级条目, 是否叶子, 直属子级数)`` 三元组序列。叶子 = 该子级条目
            自身区间内不存在 ``level == 自身 level + 1`` 的条目；叶子条目的
           直属子级数恒为 0。parent 无直属子级（本身是叶子或层级跳跃）时返回空。

        Raises:
            ValueError: parent_entry_id 在指定公司（及可选 doc_type）下不存在。
        """
        for rec in self._records:
            if rec.company_code != company_code:
                continue
            if doc_type is not None and rec.doc_type != doc_type:
                continue
            entries = rec.toc_entries
            for idx, entry in enumerate(entries):
                if entry.entry_id == parent_entry_id:
                    return _collect_children(entries, idx)
        raise ValueError(f'entry_id 不存在：{parent_entry_id}')

    def search_toc(
        self,
        company_code: str,
        *,
        query: str,
        doc_type: str | None = None,
    ) -> tuple[TocEntry, ...]:
        """按关键词搜索 TOC 标题、preview 和 number_hits。

        Args:
            company_code: 公司代码。
            query: 搜索关键词（大小写不敏感子串匹配）。
            doc_type: 可选，限定文档类型；不传则跨所有类型。

        Returns:
            匹配的 TocEntry 元组。
        """
        q = _normalize_section_query(query).lower()
        result: list[TocEntry] = []
        for rec in self._records:
            if rec.company_code != company_code:
                continue
            if doc_type is not None and rec.doc_type != doc_type:
                continue
            for entry in rec.toc_entries:
                if (
                    q in entry.title.lower()
                    or q in entry.preview.lower()
                    or any(q in nh.lower() for nh in entry.number_hits)
                ):
                    result.append(entry)
        return tuple(result)

    def list_accounts(
        self,
        company_code: str,
        *,
        doc_type: str | None = None,
    ) -> tuple[AccountItem, ...]:
        """列出 C 区附注科目索引表。

        Args:
            company_code: 公司代码。
            doc_type: 可选，限定文档类型；不传则跨所有类型。

        Returns:
            该公司所有 AccountItem 元组。
        """
        result: list[AccountItem] = []
        for rec in self._records:
            if rec.company_code != company_code:
                continue
            if doc_type is not None and rec.doc_type != doc_type:
                continue
            result.extend(rec.account_items)
        return tuple(result)

    def search_accounts(
        self,
        company_code: str,
        *,
        account_keyword: str,
        doc_type: str | None = None,
    ) -> tuple[AccountItem, ...]:
        """按科目名关键词搜索 C 区科目索引。

        Args:
            company_code: 公司代码。
            account_keyword: 科目名关键词（如"商誉""应收账款"）。
            doc_type: 可选，限定文档类型；不传则跨所有类型。

        Returns:
            匹配的 AccountItem 元组。
        """
        kw = account_keyword.lower()
        result: list[AccountItem] = []
        for rec in self._records:
            if rec.company_code != company_code:
                continue
            if doc_type is not None and rec.doc_type != doc_type:
                continue
            for acc in rec.account_items:
                if kw in acc.account_name.lower() or kw in acc.section_path.lower():
                    result.append(acc)
        return tuple(result)

    def read_section_text(self, entry_id: str) -> SectionText | None:
        """按章节返回有序的完整段落/表格内容项。

        内容项编号在章节内从 1 开始，依据信息库内容流顺序确定。章节标题
        不进入编号；章节范围内的下级标题作为普通文本项保留。返回结果只
        暴露 Agent 阅读所需的内容项，来源定位和指纹保留在内部内容项对象中，
        由提交工具在选择后生成。
        """

        entry = self._entries_by_id.get(entry_id)
        if entry is None:
            return None
        record = self._record_by_entry.get(entry_id)
        if record is None:
            return SectionText(entry_id, entry.title, (), False)
        items, truncated = _section_content_items(
            record,
            entry,
            apply_limit=True,
        )
        return SectionText(
            entry_id=entry_id,
            title=entry.title,
            items=tuple(items),
            truncated=truncated,
            locator=SourceLocator(
                document_reference=record.document_ref,
                page_numbers=(entry.page_actual,),
                printed_pages=(
                    (entry.page_nominal,)
                    if entry.page_nominal is not None
                    else ()
                ),
                section=entry.title,
            ),
            content_fingerprint=fingerprint_text(
                "\n".join(item.content for item in items)
            ),
        )

    def canonical_entry_id(self, entry_id: str) -> str | None:
        """返回可读取公告条目的稳定内部身份。"""

        return self._canonical_entry_id_by_id.get(entry_id)

    def resolve_section_item(
        self,
        entry_id: str,
        item_no: int,
    ) -> SectionContentItem | None:
        """按章节选择器解析完整内容项（不受读取软上限影响）。"""

        if type(item_no) is not int or item_no < 1:
            return None
        entry = self._entries_by_id.get(entry_id)
        record = self._record_by_entry.get(entry_id)
        if entry is None or record is None:
            return None
        items, _ = _section_content_items(
            record,
            entry,
            apply_limit=False,
        )
        if item_no > len(items):
            return None
        return items[item_no - 1]

    def get_entry(self, entry_id: str) -> TocEntry | None:
        """按 entry_id 获取单条 TocEntry。"""
        return self._entries_by_id.get(entry_id)

    def get_account(self, item_id: str) -> AccountItem | None:
        """按 item_id 获取单条 AccountItem。"""
        return self._accounts_by_id.get(item_id)

# 单节回源正文的最大字符数（避免超长章节灌爆上下文）。
_SECTION_TEXT_MAX_CHARS = 2000


def _canonical_source_id(record: Any, block: Any) -> str:
    """按底层文档内容项位置生成稳定的公司来源身份。"""

    return (
        f"company:{record.company_code}:{record.fiscal_year}:"
        f"{record.doc_type}:{record.doc_id}:item:{block.item_index}:{block.kind}"
    )


def _owning_section(record: Any, item_index: int) -> TocEntry | None:
    """返回内容项实际归属的最近、最深章节。"""

    candidates = [
        entry
        for entry in record.toc_entries
        if entry.item_index_start >= 0
        and entry.item_index_start <= item_index
        and (
            entry.item_index_end < 0
            or item_index < entry.item_index_end
        )
    ]
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda entry: (entry.level, entry.item_index_start),
    )


def _section_content_items(
    record: Any,
    entry: TocEntry,
    *,
    apply_limit: bool,
) -> tuple[list[SectionContentItem], bool]:
    """构造章节完整内容流，并按需应用 2000 字软上限。"""

    section_end = entry.item_index_end
    if section_end < 0:
        section_end = (
            record.content_blocks[-1].item_index + 1
            if record.content_blocks
            else entry.item_index_start + 1
        )
    full_items: list[SectionContentItem] = []
    for block in record.content_blocks:
        if block.item_index <= entry.item_index_start:
            continue
        if block.item_index >= section_end:
            break
        content = str(getattr(block, "text", "") or "")
        if not content.strip():
            continue
        owner = _owning_section(record, block.item_index) or entry
        page_number = (
            (block.page_idx + 1,)
            if block.page_idx is not None
            else (owner.page_actual,)
        )
        locator = SourceLocator(
            document_reference=record.document_ref,
            page_numbers=page_number,
            printed_pages=(
                (owner.page_nominal,)
                if owner.page_nominal is not None
                else ()
            ),
            section=owner.title,
        )
        full_items.append(
            SectionContentItem(
                item_no=len(full_items) + 1,
                type=block.kind,
                content=content,
                source_id=_canonical_source_id(record, block),
                title=owner.title,
                locator=locator,
                content_fingerprint=fingerprint_text(content),
            )
        )

    if not apply_limit:
        return full_items, False
    selected: list[SectionContentItem] = []
    total = 0
    for item in full_items:
        selected.append(item)
        total += len(item.content)
        if total >= _SECTION_TEXT_MAX_CHARS:
            break
    return selected, len(selected) < len(full_items)
