"""索引器注册表 —— doc_type 到索引器的集中映射。

按设计方案，构建脚本按目录段查 registry 分发到对应 indexer。新增一种公告类型
= 加一行注册，不改构建主流程。问询函/问询函回复等禁止类型在此层显式拦截
（``is_forbidden`` / ``get_indexer`` 对黑名单类型返回 None 或 raise），避免误索引。

当前已实现：
- 厚报告族（年报/半年报/季报）：``ThickReportIndexer``
- 短公告族（业绩预告/风险提示/权益分派）：复用 ``ThickReportIndexer``，但
  TOC 提取带标题兜底——纯段落式公告（无"第X节/一、/1、"编号标题，如重组
  复牌公告）以公告标题作为 level 1 锚点条目，保证每份公告至少可读。

registry 工厂默认返回 nocom 版的厚报告索引器（跨平台、无 Word 依赖）；COM 版由
构建脚本按需自行构造并注入（见 ``scripts.indexing.build_toc_index``）。
"""

from __future__ import annotations

from typing import Any, Protocol

from scripts.indexing.thick_report import ThickReportIndexer
from xunjianagent.sources.toc_index import FORBIDDEN_DOC_TYPES

# 默认索引的厚报告族文档类型（短公告族见下）。
THICK_REPORT_TYPES = frozenset({
    "annual_report",
    "semi_report",
    "q1_report",
    "q3_report",
})

# 短公告族：业绩预告/风险提示/权益分派。文档短（通常 20-60 段），无完整附注，
# 仅做标题索引（复用厚报告族的 TOC 识别规则，with_accounts=False）。
SHORT_NOTICE_TYPES = frozenset({
    "performance_forecast",
    "risk_warning",
    "equity_distribution",
})

# 所有受支持的文档类型（厚报告 + 短公告）。
SUPPORTED_TYPES = THICK_REPORT_TYPES | SHORT_NOTICE_TYPES

# 标题兜底时排除的段落特征（证券代码行/公告编号行/日期行等非标题要素）。
_NOTICE_TITLE_EXCLUDE = ('证券代码', '证券简称', '公告编号', '公告编码', '二〇', '年 月 日')


def _short_notice_toc_extractor(docx_path: str, **kwargs: Any) -> list[dict]:
    """短公告族 TOC 提取：常规规则 + 标题兜底。

    先走 nocom 提取器的"第X节/一、/1、"识别；结果为空（纯段落式公告，如
    《关于披露重组预案的一般风险提示暨公司股票复牌公告》通篇无编号标题）时，
    取公告标题段（前若干非空段中排除证券代码/编号行后的短句）构造 1 条
    level 1 条目，使整份公告在信息库中至少有一个可读锚点。
    """
    from scripts.indexing import extract_docx_toc_nocom as nocom_extractor

    flat = nocom_extractor.extract(docx_path, **kwargs)
    if flat:
        return flat

    from docx import Document

    doc = Document(docx_path)
    para_idx = 0
    title: str | None = None
    for para in doc.paragraphs:
        para_idx += 1
        text = para.text.replace('\u0007', '').strip()
        if not text or any(mark in text for mark in _NOTICE_TITLE_EXCLUDE):
            continue
        # 标题段：较早出现、长度受限的短句；含"公告/报告/说明书"优先。
        if len(text) <= 42:
            title = text
            if any(word in text for word in ('公告', '报告', '说明书')):
                break
    if title is None:
        return []

    return [{
        'p': para_idx,
        'lvl': 1,
        'text': title,
        'page_actual': max(1, para_idx // 3),
        'page_nominal': None,
        'preview': '',
    }]


class DocIndexer(Protocol):
    """索引器协议：所有族（厚报告/短公告/问答）的索引器都满足。"""

    def extract(
        self,
        docx_path: str,
        *,
        company_code: str,
        fiscal_year: int,
        doc_type: str,
        doc_id: str,
        **kwargs,
    ) -> dict:
        """对单个 docx 构建标准 DocIndex dict。"""
        ...


def is_forbidden(doc_type: str) -> bool:
    """该文档类型是否属于禁止索引（问询函/回复等 Agent 禁阅内容）。"""
    return doc_type in FORBIDDEN_DOC_TYPES


def is_supported(doc_type: str) -> bool:
    """该文档类型是否已被 registry 支持索引。

    禁止类型不算支持（即使技术上可索引）；问询函等禁阅内容不算。
    """
    return doc_type in SUPPORTED_TYPES and not is_forbidden(doc_type)


def build_default_registry() -> dict[str, DocIndexer]:
    """构造默认 registry（nocom 版索引器，无 Word 依赖）。

    - 厚报告族：年报/半年报开启 C 区附注科目提取（nocom 版 account 提取器，
      page_actual=None，回源不依赖页码）；季报关闭（无完整附注）。
      即便某份半年报是简版（无 C 区），``extract`` 也会优雅降级为空，不会报错。
    - 短公告族：业绩预告/风险提示/权益分派，复用厚报告族 TOC 识别规则做标题索引，
      ``with_accounts=False``（无附注）。

    COM 版（``scripts.indexing.build_toc_index``）保留为高精度可选路径：它注入带 Word 页码的
    extractor，可产精确 page_actual；但 nocom 版已足够支撑回源闭环。

    Returns:
        ``doc_type -> DocIndexer`` 映射，覆盖厚报告族 + 短公告族所有支持类型。
    """
    from scripts.indexing import extract_account_index_nocom as nocom_account
    from scripts.indexing import extract_docx_toc_nocom as nocom_extractor

    # 开启 C 区附注科目提取的厚报告类型（年报 + 半年报；季报无完整附注）。
    with_accounts_types = frozenset({"annual_report", "semi_report"})

    registry: dict[str, DocIndexer] = {}
    # 厚报告族
    for doc_type in THICK_REPORT_TYPES:
        if is_forbidden(doc_type):
            continue
        registry[doc_type] = ThickReportIndexer(
            toc_extractor=nocom_extractor.extract,
            account_extractor=(
                nocom_account.extract
                if doc_type in with_accounts_types
                else None
            ),
            with_accounts=doc_type in with_accounts_types,
        )
    # 短公告族：复用厚报告 TOC 识别 + 标题兜底，仅标题索引，无 C 区
    for doc_type in SHORT_NOTICE_TYPES:
        if is_forbidden(doc_type):
            continue
        registry[doc_type] = ThickReportIndexer(
            toc_extractor=_short_notice_toc_extractor,
            account_extractor=None,
            with_accounts=False,
        )
    return registry
