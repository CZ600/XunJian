#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_toc_index.py
离线构建公司信息库索引 JSON（COM 版，需 Windows + MS Word）。

用 Word COM 获取真实的 Word 物理页码（page_actual）与页脚标注页（page_nominal），
并通过 extract_account_index 抽取 C 区附注科目，组装为标准索引 JSON。

流程（组装逻辑已下沉到 ``ThickReportIndexer``，本脚本只负责 COM 侧 extractor
与 preview 抽取器的注入，以及落盘）：
1. extract_docx_toc_pages.extract() 获取 A 区 TOC 树（含真实页码）
2. ThickReportIndexer 统一组装 entry_id（新式 doc_type 模板）+ preview + number_hits
3. extract_account_index.extract() 获取 C 区附注科目索引（可选）
4. 输出 output/toc_extract/{code}_{year}_{doc_type}_{doc_id}_索引.json

用法：
  uv run python -m scripts.indexing.build_toc_index <input.docx> --company <code> --year <fiscal_year> [--type annual_report] [-o <output_dir>]

依赖：pywin32、python-docx（本机已安装 Microsoft Word）
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from scripts.indexing import extract_account_index as account_extractor
from scripts.indexing import extract_docx_toc_pages as toc_extractor
from scripts.indexing.registry import is_forbidden
from scripts.indexing.thick_report import ThickReportIndexer

# preview/number_hits 不在构建期用 Word COM 提取：COM 的 Range.Information(页码)
# 每段 ~50ms，一份年报数万段会使构建耗时数十分钟。改为 build_index 落盘后调用
# backfill_preview.backfill_index，用 python-docx 按标题定位章节首段回填（详见
# scripts/indexing/backfill_preview.py），既快又稳、不依赖 Word COM。


def build_index(
    docx_path: str,
    company_code: str,
    fiscal_year: int,
    doc_type: str = 'annual_report',
    output_dir: str = 'output/toc_extract',
    *,
    with_accounts: bool | None = None,
) -> Path:
    """构建完整的公司信息库索引 JSON（COM 版，精确页码 + C 区科目）。

    Args:
        docx_path: Word 文档路径。
        company_code: 公司代码，如 "000038.SZ"。
        fiscal_year: 财年，如 2021。
        doc_type: 文档类型，默认 ``annual_report``；可传 ``semi_report``/``q1_report``
            /``q3_report`` 构建其它定期报告。
        output_dir: 输出目录。
        with_accounts: 是否提取 C 区附注科目。默认按 doc_type 推断——年报/半年报开启，
            季报关闭；可显式覆盖。

    Returns:
        输出的 JSON 文件路径。
    """
    if is_forbidden(doc_type):
        raise ValueError(
            f'禁止构建禁止类型的索引（doc_type={doc_type!r}）：'
            '问询函/问询函回复属于 Agent 禁阅内容。'
        )

    if with_accounts is None:
        with_accounts = doc_type in {'annual_report', 'semi_report'}

    print(f'[1/2] 初始化 COM 版厚报告索引器（doc_type={doc_type}, with_accounts={with_accounts}）')
    indexer = ThickReportIndexer(
        toc_extractor=toc_extractor.extract,
        account_extractor=account_extractor.extract if with_accounts else None,
        with_accounts=with_accounts,
        preview_extractor=None,  # preview 由落盘后 backfill（python-docx）补全
    )

    # COM 版 extract_docx_toc_pages.extract 需要 out_dir 参数，用于输出调试用的
    # 目录/页码 md/csv/json。通过 toc_kwargs 注入。
    print(f'[2/2] 提取 TOC + 科目并组装索引：{docx_path}')
    doc_id = os.path.splitext(os.path.basename(docx_path))[0]
    index = indexer.extract(
        docx_path,
        company_code=company_code,
        fiscal_year=fiscal_year,
        doc_type=doc_type,
        doc_id=doc_id,
        toc_kwargs={'out_dir': output_dir},
    )

    # 组装输出（落盘仍由本脚本负责）
    import json

    os.makedirs(output_dir, exist_ok=True)
    out_path = Path(output_dir) / f'{company_code}_{fiscal_year}_{doc_type}_{doc_id}_索引.json'
    with open(out_path, 'w', encoding='utf-8') as fh:
        json.dump(index, fh, ensure_ascii=False, indent=2)

    # preview/number_hits 用 python-docx 按标题回填（不依赖 Word COM，详见
    # backfill_preview.py）：构建期 COM 每段调 Information(页码) 会反复触发 Word 重排、
    # 破坏分页稳定性（实测导致目录行混入、page_actual 漂移），改在落盘后用 python-docx
    # 按标题定位章节首段回填，既快又稳。
    from scripts.indexing.backfill_preview import backfill_index as _backfill_index
    pv_filled, pv_total, _ = _backfill_index(out_path, force=True)

    print(f'已输出索引：{out_path}')
    print(f'  TOC 条目：{len(index["toc_entries"])} 条')
    print(f'  附注科目：{len(index["account_items"])} 条')
    print(f'  preview 回填：{pv_filled}/{pv_total} 条（python-docx）')
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description='构建公司信息库索引 JSON（COM 版）',
    )
    parser.add_argument('docx', help='Word 文档路径')
    parser.add_argument('--company', required=True, help='公司代码，如 000038.SZ')
    parser.add_argument('--year', type=int, required=True, help='财年，如 2021')
    parser.add_argument(
        '--type', default='annual_report',
        help='文档类型：annual_report(默认)/semi_report/q1_report/q3_report',
    )
    parser.add_argument('-o', '--output', default='output/toc_extract', help='输出目录')
    args = parser.parse_args()

    if not os.path.isfile(args.docx):
        print(f'错误：文件不存在 {args.docx}', file=sys.stderr)
        sys.exit(1)

    build_index(
        docx_path=args.docx,
        company_code=args.company,
        fiscal_year=args.year,
        doc_type=args.type,
        output_dir=args.output,
    )


if __name__ == '__main__':
    main()
