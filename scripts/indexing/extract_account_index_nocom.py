#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
extract_account_index_nocom.py —— 无需 Word COM 的 C 区附注科目提取器。

与 ``extract_account_index.py``（COM 版）的科目识别逻辑完全一致（复用其科目关键词、
C 区入口正则、明细行过滤规则），但用 python-docx 遍历段落，不依赖 pywin32 / MS Word，
可在任意平台运行。

与 COM 版的区别：
- 无法获取 Word 物理页码（page_actual），设为 None。
  回源（read_section_text）按科目名/title 定位，不依赖 page_actual，故闭环不受影响；
  page_actual 仅用于 SourceLocator 的定位元数据展示。
- 无法获取页脚打印页（page_nominal），设为 None。

用法：
  uv run python -m scripts.indexing.extract_account_index_nocom <input.docx> [-o <output_json>]

适用范围：年报、半年报（两者 C 区入口同为"七、合并财务报表项目注释"）。
季报通常无完整附注章节，调用方应通过 ``with_accounts=False`` 跳过。
"""

from __future__ import annotations

import json
import os
import re
import sys

from docx import Document

# 复用 COM 版的纯逻辑常量与正则，确保两版科目识别行为一致。
from . import extract_account_index as _com  # noqa: F401（仅复用模块级常量）

_C_ZONE_START = _com._C_ZONE_START
_DIR_TAIL_RE = _com._DIR_TAIL_RE
_ACCOUNT_RE = _com._ACCOUNT_RE
_DETAIL_LINE_RE = _com._DETAIL_LINE_RE
_CJK = _com._CJK


def extract(docx_path: str) -> list[dict]:
    """从 docx 提取 C 区附注科目索引（不依赖 Word COM）。

    Returns:
        list[dict]: 每个科目条目含 account_name, page_actual(恒 None),
                    page_nominal(恒 None), section_path（所属上级章节路径）。
    """
    doc = Document(docx_path)
    in_c_zone = False
    current_section: str | None = None
    accounts: list[dict] = []
    seen_accounts: set[str] = set()

    for para in doc.paragraphs:
        t = para.text.replace('\r', '').replace('\n', '').replace('\u0007', '').strip()
        if not t:
            continue

        # 检测 C 区入口：与 COM 版一致，须排除带页码尾巴的目录条目。
        if _C_ZONE_START.match(t) and not _DIR_TAIL_RE.search(t):
            in_c_zone = True
            current_section = t
            continue

        if not in_c_zone:
            continue

        # C 区结束：遇到"八、"及之后的后续大节。
        if re.match(r'^[八九十]+[、.．]', t) and len(t) < 30:
            break

        # 跟踪当前子章节（须排除科目内部明细说明行，逻辑与 COM 版一致）。
        if (
            re.match(r'^\d+[、.．]\s*', t)
            and len(t) < 60
            and _CJK.search(t)
            and not _DETAIL_LINE_RE.search(t)
        ):
            current_section = t

        # 匹配科目名。
        m = _ACCOUNT_RE.match(t)
        if m:
            account_name = m.group(1)
            if account_name in seen_accounts:
                continue
            seen_accounts.add(account_name)

            accounts.append({
                'account_name': account_name,
                'page_actual': None,
                'page_nominal': None,
                'section_path': t if t else (current_section or ''),
            })

    return accounts


def main() -> None:
    if len(sys.argv) < 2:
        print('用法: uv run python -m scripts.indexing.extract_account_index_nocom <input.docx> [-o <output_json>]')
        sys.exit(1)

    src = sys.argv[1]
    out = None
    if '-o' in sys.argv:
        out = sys.argv[sys.argv.index('-o') + 1]

    result = extract(src)
    print(f'已提取 {len(result)} 个科目索引（nocom，page_actual=None）')

    if out:
        os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
        with open(out, 'w', encoding='utf-8') as fh:
            json.dump(result, fh, ensure_ascii=False, indent=2)
        print(f'已写入 {out}')
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
