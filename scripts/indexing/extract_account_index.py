#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
extract_account_index.py
从 Word(.docx) 年报的 C 区（财务附注）抽取科目索引表。

原理：复用 extract_docx_toc_pages.py 的 Word COM 遍历方式，
定位到"七、合并财务报表项目注释"及之后的段落，按科目名关键词
识别科目行，记录科目名→页码映射。

用法：
  uv run python -m scripts.indexing.extract_account_index <input.docx> [-o <output_json>]

依赖：pywin32（本机已安装 Microsoft Word）
"""

from __future__ import annotations

import json
import os
import re
import sys

import win32com.client

# Word COM 常量
wdActiveEndPageNumber = 3
wdActiveEndAdjustedPageNumber = 1

# ---- C 区定位与科目识别 ----
# 规则的唯一定义源在包内 toc_rules，此处反向 import 并转出（nocom 版经本模块取常量）。
from xunjianagent.sources.toc_rules import (
    _ACCOUNT_KEYWORDS,
    _ACCOUNT_RE,
    _C_ZONE_START,
    _DETAIL_LINE_RE,
    _DIR_TAIL_RE,
    _build_account_pattern,
    CJK,
)

# nocom 版经本模块转出取用
_CJK = CJK


def extract(docx_path: str) -> list[dict]:
    """从 docx 年报提取 C 区附注科目索引。

    Returns:
        list[dict]: 每个科目条目含 account_name, page_actual, page_nominal,
                    section_path（所属上级章节路径）。
    """
    word = win32com.client.Dispatch("Word.Application")
    word.Visible = False
    word.DisplayAlerts = False
    in_c_zone = False
    current_section: str | None = None
    accounts: list[dict] = []
    seen_accounts: set[str] = set()

    try:
        doc = word.Documents.Open(os.path.abspath(docx_path), ReadOnly=True)
        try:
            word.ActiveWindow.View.Type = 3  # wdPrintView
        except Exception:
            pass

        for para in doc.Paragraphs:
            t = para.Range.Text.replace('\r', '').replace('\n', '').replace('\u0007', '').strip()
            if not t:
                continue

            # 检测 C 区入口：第十节"七、合并财务报表项目注释"。
            # 须排除目录条目（标题后跟 Tab/空格+页码），否则会误判到目录区，
            # 紧接其后的"八、..."目录条目立即触发 C 区结束，导致附注被跳过。
            if _C_ZONE_START.match(t) and not _DIR_TAIL_RE.search(t):
                in_c_zone = True
                current_section = t
                continue

            if not in_c_zone:
                continue

            # C 区结束：遇到"八、"或"九、"或"十、"等后续大节
            if re.match(r'^[八九十]+[、.．]', t) and len(t) < 30:
                break

            # 跟踪当前子章节（如"1. 商誉""2. 应收账款"）。
            # 注意须排除科目内部的明细说明行（如"2.截至 X 年 ...""2.期初账面
            # 价值"），否则它们会把 section_path 覆盖成与科目无关的文字，
            # 既失去导航意义又会污染 search_accounts 的关键词匹配。
            if (
                re.match(r'^\d+[、.．]\s*', t)
                and len(t) < 60
                and _CJK.search(t)
                and not _DETAIL_LINE_RE.search(t)
            ):
                current_section = t

            # 匹配科目名
            m = _ACCOUNT_RE.match(t)
            if m:
                account_name = m.group(1)
                if account_name in seen_accounts:
                    continue
                seen_accounts.add(account_name)

                try:
                    phys = para.Range.Information(wdActiveEndPageNumber)
                    nom = para.Range.Information(wdActiveEndAdjustedPageNumber)
                except Exception:
                    phys = nom = None

                # section_path 优先用当前命中行（即"3、应收账款"这样的科目标题），
                # 比可能被明细覆盖的 current_section 更准确，也便于搜索。
                accounts.append({
                    'account_name': account_name,
                    'page_actual': phys,
                    'page_nominal': nom if nom is not None else None,
                    'section_path': t if t else (current_section or ''),
                })

        doc.Close(False)
    finally:
        word.Quit()

    return accounts


def main() -> None:
    if len(sys.argv) < 2:
        print('用法: uv run python -m scripts.indexing.extract_account_index <input.docx> [-o <output_json>]')
        sys.exit(1)

    src = sys.argv[1]
    out = None
    if '-o' in sys.argv:
        out = sys.argv[sys.argv.index('-o') + 1]

    result = extract(src)
    print(f'已提取 {len(result)} 个科目索引')

    if out:
        os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
        with open(out, 'w', encoding='utf-8') as fh:
            json.dump(result, fh, ensure_ascii=False, indent=2)
        print(f'已写入 {out}')
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
