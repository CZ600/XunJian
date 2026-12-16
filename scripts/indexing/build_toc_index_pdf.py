#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""build_toc_index_pdf.py —— PDF 直读版索引构建（issue 06 材料口径修订）。

不做 pdf2docx 转换，直接用 PyMuPDF 从总资料库 PDF 抽取 TOC 与附注
科目，经 ``ThickReportIndexer`` 组装为与 docx 路径同 schema（v4）的
标准索引 JSON。标题/科目识别规则与 docx 路径零改动（见
``extract_pdf_toc``），保证两路径产出同构、与先导 8 家可比。

与 COM 版（``build_toc_index.py``）的差异：

- 无 Word 依赖，跨平台；页码来自 PDF 物理页（1-based），非 Word 分页；
- preview 留空：先导 docx 索引实测 preview 为空（backfill 未命中），
  为保持同一测量过程，PDF 版不引入 docx 路径没有的信息增强；
- ``docx_file`` 字段写 PDF 文件名。``TocIndexTool._resolve_docx_path``
  的优先级 3 数据集回退按 ``{base}/{code}/{year}/{doc_type}/{docx_file}``
  解析，故 PDF 需复制到 ``test-dataset/定期报告数据集`` 同构布局；
  正文回源按扩展名分派（``toc_index.py`` 的 PDF 分支）。

用法（仓库根目录）::

    uv run python -m scripts.indexing.build_toc_index_pdf <input.pdf> \
        --company 000507.SZ --year 2022 [--type annual_report] \
        [-o output/toc_extract]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from scripts.indexing.extract_pdf_toc import (
    extract_accounts,
    extract_notice_toc,
    extract_toc,
)
from scripts.indexing.registry import SHORT_NOTICE_TYPES, is_forbidden
from scripts.indexing.thick_report import ThickReportIndexer


def build_default_pdf_registry() -> dict:
    """PDF 直读版 registry：厚报告族 + 短公告族（对齐 registry 布局）。

    - 厚报告族：年报/半年报开启 C 区附注（PDF 版 page_actual 为真实
      物理页）；季报关闭；
    - 短公告族：``extract_notice_toc``（常规规则 + 公告标题兜底），
      仅标题索引，无 C 区。
    """

    from scripts.indexing.registry import THICK_REPORT_TYPES

    with_accounts_types = frozenset({'annual_report', 'semi_report'})
    registry: dict = {}
    for doc_type in sorted(THICK_REPORT_TYPES):
        registry[doc_type] = ThickReportIndexer(
            toc_extractor=extract_toc,
            account_extractor=(
                extract_accounts if doc_type in with_accounts_types else None
            ),
            with_accounts=doc_type in with_accounts_types,
            preview_extractor=None,
        )
    for doc_type in sorted(SHORT_NOTICE_TYPES):
        registry[doc_type] = ThickReportIndexer(
            toc_extractor=extract_notice_toc,
            account_extractor=None,
            with_accounts=False,
            preview_extractor=None,
        )
    return registry


def build_index(
    pdf_path: str,
    company_code: str,
    fiscal_year: int,
    doc_type: str = 'annual_report',
    output_dir: str = 'output/toc_extract',
    *,
    with_accounts: bool | None = None,
) -> Path:
    """对单个 PDF 构建标准 ``DocIndex`` JSON 并落盘。

    Args:
        pdf_path: PDF 文件路径。
        company_code: 公司代码，如 "000507.SZ"。
        fiscal_year: 索引年份（披露年口径，与 docx 路径一致）。
        doc_type: 文档类型（厚报告族 + 短公告族均支持）。
        output_dir: 输出目录。
        with_accounts: 保留参数以对齐 COM 版签名；PDF 版按 doc_type
            由 registry 推断（年报/半年报开启），显式传入无效。

    Returns:
        输出的 JSON 文件路径。
    """
    if is_forbidden(doc_type):
        raise ValueError(
            f'禁止构建禁止类型的索引（doc_type={doc_type!r}）：'
            '问询函/问询函回复属于 Agent 禁阅内容。'
        )
    del with_accounts  # registry 按 doc_type 推断

    indexer = build_default_pdf_registry()[doc_type]

    doc_id = os.path.splitext(os.path.basename(pdf_path))[0]
    index = indexer.extract(
        pdf_path,
        company_code=company_code,
        fiscal_year=fiscal_year,
        doc_type=doc_type,
        doc_id=doc_id,
    )

    os.makedirs(output_dir, exist_ok=True)
    out_path = (
        Path(output_dir)
        / f'{company_code}_{fiscal_year}_{doc_type}_{doc_id}_索引.json'
    )
    with open(out_path, 'w', encoding='utf-8') as fh:
        json.dump(index, fh, ensure_ascii=False, indent=2)

    print(
        f'已输出索引：{out_path}'
        f'（TOC {len(index["toc_entries"])} 条，'
        f'附注 {len(index["account_items"])} 条）',
    )
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description='构建公司信息库索引 JSON（PDF 直读版）',
    )
    parser.add_argument('pdf', help='PDF 文档路径')
    parser.add_argument('--company', required=True, help='公司代码，如 000507.SZ')
    parser.add_argument('--year', type=int, required=True, help='索引年份（披露年口径）')
    parser.add_argument(
        '--type', default='annual_report',
        help='文档类型：annual_report(默认)/semi_report/q1_report/q3_report'
             '/performance_forecast/risk_warning/equity_distribution',
    )
    parser.add_argument('-o', '--output', default='output/toc_extract', help='输出目录')
    args = parser.parse_args()

    if not os.path.isfile(args.pdf):
        print(f'错误：文件不存在 {args.pdf}', file=sys.stderr)
        sys.exit(1)

    build_index(
        pdf_path=args.pdf,
        company_code=args.company,
        fiscal_year=args.year,
        doc_type=args.type,
        output_dir=args.output,
    )


if __name__ == '__main__':
    main()
