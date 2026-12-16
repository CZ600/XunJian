#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""extract_pdf_toc.py —— PDF 直读版 TOC / 附注科目提取器。

issue 06（2026-08-24）材料口径修订：双臂标注材料不做 pdf2docx 转换，
直接用 PyMuPDF 从总资料库 PDF 抽取信息建索引。本模块提供与
``extract_docx_toc_pages``（COM 版）/``extract_docx_toc_nocom``（nocom 版）
同构的提取接口，交给 ``ThickReportIndexer`` 组装为标准 ``DocIndex``。

与 docx 路径的一致性设计（先导 8 家与本批必须同一测量过程）：

- **标题识别规则零改动**：直接 import ``extract_docx_toc_pages`` 的
  ``classify``/``is_real``/``is_b_zone``（第X节=1 / 一、=2 / N、=3，
  B 区报表行黑名单），保证两路径产出同构 TOC 树；
- **附注科目规则零改动**：直接 import ``extract_account_index`` 的
  C 区入口/科目/明细行正则，同一批科目关键词；
- **页码口径**：page_actual = PDF 物理页（1-based），与 Word 物理页
  同为"文档第 N 页"口径；page_nominal 从页脚打印页码 best-effort
  提取（提取不到置 None，与 nocom 版一致）；
- **差异声明**（meta 口径落盘）：docx 路径的正文回源按标题在 docx
  段落流中定位，PDF 路径按物理页读取；两者文本同源（docx 本就是
  从同一 PDF 用 pdf2docx 转的），差异属排版噪声级。

页眉/页脚过滤：PyMuPDF 的 ``get_text`` 会把页眉（常含"第X节 XXXX
年度报告"残留）与页脚页码混入行流，而 Word COM 版读的是正文段落
（页眉在 header story 里，天然不含）。故按行 bbox 的纵向位置剔除
首尾 6% 区域的行，对齐 COM 版的输入分布。

用法（一般不直接调用，由 ``build_toc_index_pdf.py`` 驱动）::

    uv run python -m scripts.indexing.extract_pdf_toc <input.pdf> [-o out.json]
"""

from __future__ import annotations

import json
import os
import re
import sys

import pymupdf

from xunjianagent.sources.toc_rules import (
    _ACCOUNT_RE,
    _C_ZONE_START,
    _DETAIL_LINE_RE,
    _DIR_TAIL_RE,
    classify,
    is_b_zone,
    is_real,
)

# 页眉/页脚纵向裁剪比例（相对页面高度）。页脚取行底坐标判断
# （实测巨潮年报页码行 y1≈791/842≈0.94，行顶在 0.92 附近，按行顶
# 0.94 裁剪会漏裁，故页脚用行底 0.92、页眉用行顶 0.06）。
_HEADER_RATIO = 0.06
_FOOTER_RATIO = 0.92

# 页脚打印页码形态：独立数字（"3"）或"N / M"。
_FOOTER_PAGE_RE = re.compile(r'^(\d{1,4})(?:\s*/\s*\d{1,4})?$')

_C_ZONE_END_RE = re.compile(r'^[八九十]+[、.．]')

# C 区子章节跟踪：编号前缀 + 短中文行（与 extract_account_index 一致）。
_SUB_SECTION_RE = re.compile(r'^\d+[、.．]\s*')


def _iter_pages(pdf_path: str):
    """逐页产出 ``(page_no, lines, footer_page)``。

    page_no 为 1-based 物理页；lines 为该页正文行文本（span 按序拼接，
    纵向剔除页眉/页脚区域）；footer_page 为页脚打印页码（无则 None）。
    """

    doc = pymupdf.open(pdf_path)
    try:
        for page_index in range(doc.page_count):
            page = doc[page_index]
            height = page.rect.height
            lines: list[tuple[float, str]] = []
            footer_candidates: list[tuple[float, str]] = []
            for block in page.get_text('dict')['blocks']:
                if block.get('type') != 0:
                    continue
                for line in block['lines']:
                    text = ''.join(
                        span['text'] for span in line['spans']
                    ).strip()
                    if not text:
                        continue
                    y0, y1 = line['bbox'][1], line['bbox'][3]
                    # 页眉按行顶判定（实测巨潮年报页眉 y0≈44、正文首行
                    # y0≈60+；按行底 0.06 判定会让 y1≈56 的页眉漏裁）。
                    if y0 <= height * _HEADER_RATIO:
                        continue
                    if y1 >= height * _FOOTER_RATIO:
                        m = _FOOTER_PAGE_RE.match(text)
                        if m:
                            footer_candidates.append((y0, m.group(1)))
                        continue
                    lines.append((y0, text))
            lines.sort(key=lambda item: item[0])
            footer_page = None
            if footer_candidates:
                # 取最靠下的候选（页脚最底部那行最可能是页码）
                footer_page = int(
                    max(footer_candidates, key=lambda item: item[0])[1],
                )
            yield page_index + 1, [t for _, t in lines], footer_page
    finally:
        doc.close()


def extract_toc(pdf_path: str) -> list[dict]:
    """从 PDF 提取扁平 TOC 列表（与 docx extractor 同构）。

    Returns:
        list[dict]: 每条含 lvl/text/page_actual/page_nominal/p。
        ``p`` 为全文档行序号（entry_id anchor 用，文档内唯一）。
    """

    entries: list[dict] = []
    p = 0
    for page_no, lines, footer_page in _iter_pages(pdf_path):
        for text in lines:
            p += 1
            lvl = classify(text)
            if lvl == 0 or not is_real(text, lvl):
                continue
            if is_b_zone(text):
                continue
            entries.append({
                'lvl': lvl,
                'text': text,
                'page_actual': page_no,
                'page_nominal': footer_page,
                'p': p,
            })
    return entries


def extract_accounts(pdf_path: str) -> list[dict]:
    """从 PDF 提取 C 区附注科目索引（与 COM 版同构）。

    Returns:
        list[dict]: 每条含 account_name/page_actual/page_nominal/section_path。
    """

    accounts: list[dict] = []
    seen: set[str] = set()
    in_c_zone = False
    for page_no, lines, _footer in _iter_pages(pdf_path):
        for text in lines:
            if not in_c_zone:
                if _C_ZONE_START.match(text) and not _DIR_TAIL_RE.search(text):
                    in_c_zone = True
                continue
            if _C_ZONE_END_RE.match(text) and len(text) < 30:
                # C 区结束：后续大节（八、/九、/十、）之后不再是附注
                # 科目区，直接终止扫描（与 COM 版单层遍历 break 等价）。
                return accounts
            m = _ACCOUNT_RE.match(text)
            if not m:
                continue
            account_name = m.group(1)
            if account_name in seen:
                continue
            seen.add(account_name)
            accounts.append({
                'account_name': account_name,
                'page_actual': page_no,
                'page_nominal': None,
                # section_path 优先用命中行本身（如"3、应收账款"）
                'section_path': text,
            })
    return accounts


def extract_notice_toc(pdf_path: str) -> list[dict]:
    """短公告族 TOC 提取：常规规则 + 标题兜底（对齐 registry 的
    ``_short_notice_toc_extractor``）。

    纯段落式公告（无"第X节/一、/N、"编号标题，如重组复牌风险提示
    公告）通篇无编号标题时，取公告标题行（前两页排除证券代码/编号/
    日期行后的首个短句）构造 1 条 level 1 条目，保证每份公告至少有
    一个可读锚点。page_actual 为标题真实所在物理页（PDF 版优势：
    nocom 版用"每 3 段≈1 页"近似）。
    """

    flat = extract_toc(pdf_path)
    if flat:
        return flat

    title: str | None = None
    title_page = 1
    p = 0
    from scripts.indexing.registry import _NOTICE_TITLE_EXCLUDE

    for page_no, lines, _footer in _iter_pages(pdf_path):
        for text in lines:
            p += 1
            if any(mark in text for mark in _NOTICE_TITLE_EXCLUDE):
                continue
            if len(text) <= 42:
                title = text
                title_page = page_no
                if any(word in text for word in ('公告', '报告', '说明书')):
                    return [{
                        'lvl': 1,
                        'text': title,
                        'page_actual': title_page,
                        'page_nominal': None,
                        'p': p,
                    }]
    if title is None:
        return []
    return [{
        'lvl': 1,
        'text': title,
        'page_actual': title_page,
        'page_nominal': None,
        'p': p,
    }]


def main() -> None:
    if len(sys.argv) < 2:
        print(
            '用法: uv run python -m scripts.indexing.extract_pdf_toc '
            '<input.pdf> [-o out.json] [--accounts]',
        )
        sys.exit(1)
    src = sys.argv[1]
    result = (
        extract_accounts(src) if '--accounts' in sys.argv else extract_toc(src)
    )
    label = '科目' if '--accounts' in sys.argv else 'TOC 条目'
    print(f'已提取 {len(result)} 条{label}')
    if '-o' in sys.argv:
        out = sys.argv[sys.argv.index('-o') + 1]
        os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
        with open(out, 'w', encoding='utf-8') as fh:
            json.dump(result, fh, ensure_ascii=False, indent=2)
        print(f'已写入 {out}')
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
