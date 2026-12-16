"""厚报告族索引器 —— 年报 / 半年报 / 季报。

把原 COM 单文件构建脚本与 nocom 批量构建脚本里
高度重复的「拼 entry_id + number_hits + account 组装」逻辑抽到一个地方，并把
文档类型（doc_type）参数化，使年报不再是硬编码特例。

设计要点：
- 索引器**不直接依赖具体的 extractor**，而是接收已提取的 toc / account 列表作为
  输入（依赖注入）。COM 版与 nocom 版各自的 extractor 保持不变，仅产出原始 dict
  列表后交给本索引器组装为标准 ``DocIndex``。这样既消除两脚本的重复拼装逻辑，
  又便于单测用 mock 数据驱动。
- entry_id 模板从硬编码的 ``{year}年报`` 升级为 ``{year}:{doc_type}``，与 P1 的
  新式 schema 对齐。问询函等禁止类型在 registry 层拦截，不会进入本索引器。
"""

from __future__ import annotations

from typing import Any, Protocol

# 零成本增强：金额/百分比正则（唯一定义源在包内 toc_rules，此处转出）。
from xunjianagent.sources.toc_rules import _NUMBER_RE

# 本管线（旧 JSON 索引构建）的 schema 版本；运行时已切换 MinerU 全文库
# （xunjianagent/sources/mineru_db.py），不再消费这些 JSON。
SCHEMA_VERSION = 5


class TocExtractor(Protocol):
    """A 区 TOC 提取器的协议（COM 版与 nocom 版都满足）。"""

    def __call__(self, docx_path: str, *args: Any, **kwargs: Any) -> list[dict]:
        """返回扁平 TOC 列表，每条含 lvl/text/page_actual/page_nominal。"""
        ...


class AccountExtractor(Protocol):
    """C 区附注科目提取器的协议（仅 COM 版实现）。"""

    def __call__(self, docx_path: str, *args: Any, **kwargs: Any) -> list[dict]:
        """返回科目列表，每条含 account_name/page_actual/page_nominal/section_path。"""
        ...


class PreviewExtractor(Protocol):
    """零成本增强 preview 提取器的协议。

    COM 版按物理页取首段（依赖 Word COM）；nocom 版不提供，preview 留空。
    """

    def __call__(self, docx_path: str, page_actual: int) -> str:
        """返回该物理页首段前 N 字的预览文本。"""
        ...


class ThickReportIndexer:
    """厚报告族（年报 / 半年报 / 季报）索引器。

    复用现有 extractor（COM 或 nocom）的输出，组装为标准 ``DocIndex`` dict。
    通过 ``with_accounts`` 开关控制是否提取 C 区附注科目（季报通常无完整附注，
    关闭即可）。

    实例方法 ``extract`` 是纯组装，不做任何 I/O 副作用（不读 docx、不写文件），
    docx 读取由传入的 extractor 负责；落盘由调用方（构建脚本）负责。这使索引器
    可被单测用 mock extractor 驱动，且与平台（Windows/COM）解耦。
    """

    def __init__(
        self,
        *,
        toc_extractor: TocExtractor,
        account_extractor: AccountExtractor | None = None,
        with_accounts: bool = True,
        preview_extractor: PreviewExtractor | None = None,
    ) -> None:
        """初始化厚报告索引器。

        Args:
            toc_extractor: A 区 TOC 提取器（如 ``extract_docx_toc_nocom.extract`` 或
                ``extract_docx_toc_pages.extract``）。
            account_extractor: C 区附注科目提取器（如 ``extract_account_index.extract``）。
                仅 ``with_accounts=True`` 时被调用；为 None 时跳过 C 区。
            with_accounts: 是否提取 C 区附注科目。年报/半年报开启，季报关闭。
            preview_extractor: 零成本增强 preview 提取器（如 COM 版按物理页取首段）。
                nocom 版不提供，preview 留空（与现状一致）。
        """
        self._toc_extractor = toc_extractor
        self._account_extractor = account_extractor
        self._with_accounts = with_accounts
        self._preview_extractor = preview_extractor

    def extract(
        self,
        docx_path: str,
        *,
        company_code: str,
        fiscal_year: int,
        doc_type: str,
        doc_id: str,
        toc_kwargs: dict | None = None,
    ) -> dict:
        """对单个 docx 构建标准 ``DocIndex`` dict。

        Args:
            docx_path: docx 文件路径（传给 extractor）。
            company_code: 公司代码。
            fiscal_year: 财年。
            doc_type: 文档类型（annual_report/semi_report/q1_report/q3_report）。
            doc_id: 文档标识（通常为 docx 文件名去后缀）。
            toc_kwargs: 传给 toc_extractor 的额外参数（如 COM 版的 output_dir）。

        Returns:
            标准 ``DocIndex`` dict，含 schema_version/doc_type/doc_id/toc_entries/
            account_items，可直接 json.dump 落盘（旧 JSON 索引产物）。
        """
        import os

        flat_toc = self._toc_extractor(docx_path, **(toc_kwargs or {}))

        # ---- A 区：组装 TocEntry ----
        toc_entries: list[dict] = []
        for i, item in enumerate(flat_toc):
            pa = item.get('page_actual')
            pn = item.get('page_nominal')
            # entry_id v4 模板：toc:{code}:{year}:{doc_type}:{doc_id}:P{anchor}
            # anchor 优先用段落序（extractor 返回的 'p'，文档内唯一），
            # 保证同文档内 id 不重复（nocom 版 page_actual 为 3 段≈1 页的
            # 近似值，多个标题可能同页而撞 id）；无段落序时回退 page_actual，
            # 两者皆缺用序号。
            anchor = item.get('p') or pa
            entry_id = (
                f'toc:{company_code}:{fiscal_year}:{doc_type}:{doc_id}:P{anchor}'
                if anchor
                else f'toc:{company_code}:{fiscal_year}:{doc_type}:{doc_id}:idx{i}'
            )
            # preview 优先用 toc item 自带的（nocom 版可能预填），否则用 COM 版
            # 的 preview_extractor 按物理页抽取；两者都没有则留空。
            preview = item.get('preview', '')
            if not preview and pa and self._preview_extractor is not None:
                try:
                    preview = self._preview_extractor(docx_path, pa)
                except Exception:
                    preview = ''
            # number_hits 综合标题与 preview 文本抽取
            number_hits = _NUMBER_RE.findall(
                item.get('text', '') + (preview or '')
            )
            toc_entries.append({
                'entry_id': entry_id,
                'level': item['lvl'],
                'title': item['text'],
                'page_actual': pa,
                'page_nominal': pn,
                'preview': preview,
                'number_hits': number_hits,
            })

        # ---- C 区：附注科目（可选）----
        account_items: list[dict] = []
        if self._with_accounts and self._account_extractor is not None:
            try:
                raw_accounts = self._account_extractor(docx_path)
            except Exception:
                # 科目抽取失败不阻断 TOC 构建，降级为空（与旧版行为一致）。
                raw_accounts = []
            for acc in raw_accounts:
                pa = acc.get('page_actual')
                account_name = acc['account_name']
                # item_id v4 模板：acc:{code}:{year}:{doc_type}:{doc_id}:{account}:P{pa}
                item_id = (
                    f'acc:{company_code}:{fiscal_year}:{doc_type}:{doc_id}:{account_name}:P{pa}'
                    if pa
                    else f'acc:{company_code}:{fiscal_year}:{doc_type}:{doc_id}:{account_name}'
                )
                account_items.append({
                    'item_id': item_id,
                    'account_name': account_name,
                    'section_path': acc.get('section_path', ''),
                    'page_actual': pa,
                    'page_nominal': acc.get('page_nominal'),
                })

        return {
            'schema_version': SCHEMA_VERSION,
            'company_code': company_code,
            'fiscal_year': fiscal_year,
            'doc_type': doc_type,
            'doc_id': doc_id,
            'docx_file': os.path.basename(docx_path),
            'toc_entries': toc_entries,
            'account_items': account_items,
        }
