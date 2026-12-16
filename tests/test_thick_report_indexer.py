"""P2 单测：ThickReportIndexer 与 IndexerRegistry。

用 mock extractor 驱动，不依赖 Word COM / python-docx，可在任意平台运行。
覆盖：entry_id 新式模板、doc_type 注入、preview/number_hits 组装、C 区开关、
registry 分发与问询函黑名单、产出 JSON 的结构完整性。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.indexing.registry import (
    THICK_REPORT_TYPES,
    build_default_registry,
    is_forbidden,
    is_supported,
)
from scripts.indexing.thick_report import ThickReportIndexer
from xunjianagent.sources.toc_index import FORBIDDEN_DOC_TYPES


# ---------------------------------------------------------------------------
# 测试夹具：mock extractor
# ---------------------------------------------------------------------------

def _mock_toc_extractor(docx_path: str, **kwargs) -> list[dict]:
    """模拟 A 区 TOC 提取器输出（含真实页码）。"""
    return [
        {'lvl': 1, 'text': '第一节 重要提示', 'page_actual': 3, 'page_nominal': None},
        {'lvl': 1, 'text': '第二节 公司简介', 'page_actual': 8, 'page_nominal': 4},
        {'lvl': 2, 'text': '一、公司基本信息', 'page_actual': 9, 'page_nominal': 5},
    ]


def _mock_account_extractor(docx_path: str, **kwargs) -> list[dict]:
    """模拟 C 区科目提取器输出。"""
    return [
        {'account_name': '商誉', 'page_actual': 134, 'page_nominal': 130,
         'section_path': '1. 商誉'},
        {'account_name': '应收账款', 'page_actual': 140, 'page_nominal': 136,
         'section_path': '2. 应收账款'},
    ]


def _mock_preview_extractor(docx_path: str, page_actual: int) -> str:
    """模拟按物理页取首段 preview。"""
    return f'第{page_actual}页首段预览文本，含金额1.2亿元。'


# ---------------------------------------------------------------------------
# 1. ThickReportIndexer：entry_id 模板与 doc_type 注入
# ---------------------------------------------------------------------------

class TestEntryIdTemplate:
    def test_toc_entry_id_uses_new_doctype_template(self):
        idx = ThickReportIndexer(
            toc_extractor=_mock_toc_extractor,
            account_extractor=None,
            with_accounts=False,
        )
        result = idx.extract(
            'fake.docx', company_code='000038.SZ', fiscal_year=2022,
            doc_type='semi_report', doc_id='cn_x',
        )
        e0 = result['toc_entries'][0]
        assert e0['entry_id'] == 'toc:000038.SZ:2022:semi_report:cn_x:P3'
        assert '年报' not in e0['entry_id']

    def test_toc_entry_id_without_page_uses_idx(self):
        """无 page_actual 的条目用 idx 序号而非页码。"""
        def toc_no_page(docx_path, **kw):
            return [{'lvl': 2, 'text': '一、概况', 'page_actual': None, 'page_nominal': None}]
        idx = ThickReportIndexer(toc_extractor=toc_no_page, with_accounts=False)
        result = idx.extract(
            'fake.docx', company_code='C', fiscal_year=2024,
            doc_type='q1_report', doc_id='d',
        )
        assert result['toc_entries'][0]['entry_id'] == 'toc:C:2024:q1_report:d:idx0'

    def test_account_item_id_uses_doctype_template(self):
        idx = ThickReportIndexer(
            toc_extractor=_mock_toc_extractor,
            account_extractor=_mock_account_extractor,
            with_accounts=True,
        )
        result = idx.extract(
            'fake.docx', company_code='000038.SZ', fiscal_year=2022,
            doc_type='annual_report', doc_id='cn_x',
        )
        a0 = result['account_items'][0]
        assert a0['item_id'] == 'acc:000038.SZ:2022:annual_report:cn_x:商誉:P134'

    def test_doctype_isolated_in_different_runs(self):
        """同一索引器对不同 doc_type 产出互不串扰的 entry_id。"""
        idx = ThickReportIndexer(
            toc_extractor=_mock_toc_extractor, with_accounts=False
        )
        annual = idx.extract(
            'fake.docx', company_code='C', fiscal_year=2024,
            doc_type='annual_report', doc_id='a',
        )
        semi = idx.extract(
            'fake.docx', company_code='C', fiscal_year=2024,
            doc_type='semi_report', doc_id='s',
        )
        assert annual['toc_entries'][0]['entry_id'] != semi['toc_entries'][0]['entry_id']


# ---------------------------------------------------------------------------
# 2. ThickReportIndexer：preview / number_hits 组装
# ---------------------------------------------------------------------------

class TestZeroCostEnhancement:
    def test_preview_extractor_called_by_page(self):
        idx = ThickReportIndexer(
            toc_extractor=_mock_toc_extractor,
            with_accounts=False,
            preview_extractor=_mock_preview_extractor,
        )
        result = idx.extract(
            'fake.docx', company_code='C', fiscal_year=2024,
            doc_type='annual_report', doc_id='d',
        )
        e0 = result['toc_entries'][0]
        assert e0['preview'] == '第3页首段预览文本，含金额1.2亿元。'

    def test_number_hits_extracted_from_title_and_preview(self):
        idx = ThickReportIndexer(
            toc_extractor=_mock_toc_extractor,
            with_accounts=False,
            preview_extractor=_mock_preview_extractor,
        )
        result = idx.extract(
            'fake.docx', company_code='C', fiscal_year=2024,
            doc_type='annual_report', doc_id='d',
        )
        e0 = result['toc_entries'][0]
        assert '1.2亿元' in e0['number_hits']

    def test_no_preview_extractor_leaves_empty(self):
        idx = ThickReportIndexer(
            toc_extractor=_mock_toc_extractor, with_accounts=False,
        )
        result = idx.extract(
            'fake.docx', company_code='C', fiscal_year=2024,
            doc_type='annual_report', doc_id='d',
        )
        assert result['toc_entries'][0]['preview'] == ''


# ---------------------------------------------------------------------------
# 3. ThickReportIndexer：C 区开关与 schema 产出
# ---------------------------------------------------------------------------

class TestAccountsAndSchema:
    def test_with_accounts_false_skips_c_zone(self):
        idx = ThickReportIndexer(
            toc_extractor=_mock_toc_extractor,
            account_extractor=_mock_account_extractor,
            with_accounts=False,  # 即使注入了 extractor 也不调用
        )
        result = idx.extract(
            'fake.docx', company_code='C', fiscal_year=2024,
            doc_type='q1_report', doc_id='d',
        )
        assert result['account_items'] == []

    def test_with_accounts_true_collects_accounts(self):
        idx = ThickReportIndexer(
            toc_extractor=_mock_toc_extractor,
            account_extractor=_mock_account_extractor,
            with_accounts=True,
        )
        result = idx.extract(
            'fake.docx', company_code='C', fiscal_year=2024,
            doc_type='annual_report', doc_id='d',
        )
        assert len(result['account_items']) == 2

    def test_account_extractor_failure_degrades_gracefully(self):
        def boom(docx_path, **kw):
            raise RuntimeError('Word COM 不可用')
        idx = ThickReportIndexer(
            toc_extractor=_mock_toc_extractor,
            account_extractor=boom,
            with_accounts=True,
        )
        result = idx.extract(
            'fake.docx', company_code='C', fiscal_year=2024,
            doc_type='annual_report', doc_id='d',
        )
        # 科目抽取失败不应阻断 TOC 构建
        assert len(result['toc_entries']) == 3
        assert result['account_items'] == []

    def test_output_includes_full_v2_schema(self):
        idx = ThickReportIndexer(
            toc_extractor=_mock_toc_extractor, with_accounts=False,
        )
        result = idx.extract(
            'fake.docx', company_code='000038.SZ', fiscal_year=2022,
            doc_type='semi_report', doc_id='cn_abc',
        )
        from scripts.indexing.thick_report import SCHEMA_VERSION
        assert result['schema_version'] == SCHEMA_VERSION
        assert result['doc_type'] == 'semi_report'
        assert result['doc_id'] == 'cn_abc'
        assert result['docx_file'] == 'fake.docx'


# ---------------------------------------------------------------------------
# 4. Registry：分发与黑名单
# ---------------------------------------------------------------------------

class TestRegistry:
    def test_default_registry_covers_all_supported_types(self):
        from scripts.indexing.registry import SUPPORTED_TYPES
        reg = build_default_registry()
        # 默认 registry 覆盖厚报告族 + 短公告族全部支持类型
        assert set(reg.keys()) == set(SUPPORTED_TYPES)
        for indexer in reg.values():
            assert isinstance(indexer, ThickReportIndexer)

    def test_registry_short_notice_without_accounts(self):
        """短公告族索引器应关闭 C 区：用 mock extractor 验证 account_items 为空。"""
        # registry 实例的 toc_extractor 是真实的（会读文件），故用 mock 构造同配置索引器
        idx = ThickReportIndexer(
            toc_extractor=_mock_toc_extractor,
            account_extractor=None,
            with_accounts=False,
        )
        result = idx.extract(
            'fake.docx', company_code='C', fiscal_year=2024,
            doc_type='performance_forecast', doc_id='pf',
        )
        assert result['account_items'] == []

    def test_is_forbidden_inquiry_types(self):
        for ft in FORBIDDEN_DOC_TYPES:
            assert is_forbidden(ft)

    def test_is_supported_logic(self):
        # 厚报告族支持
        assert is_supported('annual_report')
        assert is_supported('semi_report')
        assert is_supported('q1_report')
        assert is_supported('q3_report')
        # 短公告族已支持（P7）
        assert is_supported('performance_forecast')
        assert is_supported('risk_warning')
        assert is_supported('equity_distribution')
        # 问询函禁止
        assert not is_supported('inquiry_letter')
        assert not is_supported('inquiry_reply')


# ---------------------------------------------------------------------------
# 5. 端到端：索引器产出的 JSON 结构完整性
# （旧 from_json 加载闭环已随 JSON 索引后端退役删除；运行时数据源为
#   MinerU 全文库，见 tests/test_mineru_info_db.py。）
# ---------------------------------------------------------------------------

class TestEndToEndOutputShape:
    def test_indexer_output_is_json_serializable_with_entries(self, tmp_path: Path):
        """索引器产出可 json 落盘，条目结构完整（entry_id 含 doc_type/doc_id 段）。"""
        idx = ThickReportIndexer(
            toc_extractor=_mock_toc_extractor,
            account_extractor=_mock_account_extractor,
            with_accounts=True,
            preview_extractor=_mock_preview_extractor,
        )
        index = idx.extract(
            'fake.docx', company_code='000038.SZ', fiscal_year=2024,
            doc_type='semi_report', doc_id='cn_e2e',
        )
        p = tmp_path / 'semi_索引.json'
        p.write_text(json.dumps(index, ensure_ascii=False), encoding='utf-8')

        loaded = json.loads(p.read_text(encoding='utf-8'))
        assert loaded['doc_type'] == 'semi_report'
        assert len(loaded['toc_entries']) == 3
        for entry in loaded['toc_entries']:
            # entry_id v4 模板：toc:{code}:{year}:{doc_type}:{doc_id}:P{anchor}
            assert f":2024:semi_report:cn_e2e:" in entry['entry_id']

    def test_indexer_output_with_mixed_types_ids_isolated(self, tmp_path: Path):
        """多类型索引聚合后，entry_id 被 doc_type 隔离不冲突。"""
        idx = ThickReportIndexer(
            toc_extractor=_mock_toc_extractor, with_accounts=False,
        )
        annual = idx.extract(
            'fake.docx', company_code='C', fiscal_year=2024,
            doc_type='annual_report', doc_id='a',
        )
        semi = idx.extract(
            'fake.docx', company_code='C', fiscal_year=2024,
            doc_type='semi_report', doc_id='s',
        )
        p = tmp_path / 'mixed_索引.json'
        p.write_text(json.dumps([annual, semi], ensure_ascii=False), encoding='utf-8')

        loaded = json.loads(p.read_text(encoding='utf-8'))
        annual_ids = {
            e['entry_id'] for r in loaded
            if r['doc_type'] == 'annual_report' for e in r['toc_entries']
        }
        semi_ids = {
            e['entry_id'] for r in loaded
            if r['doc_type'] == 'semi_report' for e in r['toc_entries']
        }
        assert len(annual_ids) == 3 and len(semi_ids) == 3
        assert annual_ids.isdisjoint(semi_ids)


# ---------------------------------------------------------------------------
# 6. P3：nocom 版 account 提取（真实数据集成测试）
# ---------------------------------------------------------------------------

# 项目内 docx 数据集根目录（真实样本）。
_DATASET_DIR = Path(__file__).resolve().parents[1] / "test-dataset"


def _find_real_docx(doc_type: str) -> Path | None:
    """从 pdf_source_mapping.csv 找一份指定类型的真实 docx 样本。"""
    import csv
    mapping = _DATASET_DIR / "pdf_source_mapping.csv"
    transform = _DATASET_DIR / "transform_data"
    if not mapping.is_file():
        return None
    with open(mapping, encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            parts = row["original_path"].replace("\\", "/").split("/")
            if "定期报告数据集" not in parts:
                continue
            idx = parts.index("定期报告数据集")
            if idx + 3 >= len(parts) or parts[idx + 3] != doc_type:
                continue
            cn_id = row["filename"].replace(".pdf", "")
            docx = transform / f"{cn_id}.docx"
            if docx.is_file():
                return docx
    return None


@pytest.mark.skipif(
    not _DATASET_DIR.is_dir(),
    reason="缺少 test-dataset 数据集目录",
)
class TestNocomAccountExtraction:
    """P3：验证 nocom 版 account 提取器在真实年报/半年报上能产出 C 区科目。

    这些测试需要真实 docx 数据；CI 无数据集时自动跳过。
    """

    def test_annual_report_extracts_accounts(self):
        docx = _find_real_docx("annual_report")
        if docx is None:
            pytest.skip("无年报真实样本")
        from scripts.indexing import extract_account_index_nocom as nocom_acc
        accounts = nocom_acc.extract(str(docx))
        # 真实年报应有数十个科目
        assert len(accounts) > 10
        names = {a["account_name"] for a in accounts}
        # 经典科目应在其中
        assert "货币资金" in names or "应收账款" in names
        # nocom 版 page_actual 恒为 None（回源不依赖它）
        assert all(a["page_actual"] is None for a in accounts)

    def test_semi_report_extracts_accounts_when_czone_exists(self):
        """有 C 区的完整版半年报应能提取科目；简版（无 C 区）返回空也不报错。"""
        docx = _find_real_docx("semi_report")
        if docx is None:
            pytest.skip("无半年报真实样本")
        from scripts.indexing import extract_account_index_nocom as nocom_acc
        accounts = nocom_acc.extract(str(docx))
        # 至少不应抛异常；有 C 区时 > 0，简版时 == 0
        assert isinstance(accounts, list)


# ---------------------------------------------------------------------------
# 7. P7：短公告族索引（真实数据集成测试）
# ---------------------------------------------------------------------------

@pytest.mark.skipif(
    not _DATASET_DIR.is_dir(),
    reason="缺少 test-dataset 数据集目录",
)
class TestShortNoticeIndexing:
    """P7：验证短公告族（业绩预告/风险提示/权益分派）能正确产出标题索引。"""

    @pytest.mark.parametrize("doc_type", [
        "performance_forecast", "risk_warning", "equity_distribution",
    ])
    def test_short_notice_produces_title_index(self, doc_type: str):
        docx = _find_real_docx(doc_type)
        if docx is None:
            pytest.skip(f"无 {doc_type} 真实样本")
        reg = build_default_registry()
        idx = reg[doc_type]
        result = idx.extract(
            str(docx), company_code='TEST', fiscal_year=2024,
            doc_type=doc_type, doc_id='test',
        )
        # 短公告应有标题索引（TOC 非空）
        assert len(result["toc_entries"]) > 0
        # 短公告无 C 区科目
        assert result["account_items"] == []
        # entry_id 用新式 doc_type 模板
        for e in result["toc_entries"]:
            assert f":{doc_type}:" in e["entry_id"]
