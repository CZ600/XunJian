#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
extract_docx_toc_nocom.py —— 无需 Word COM 的 TOC 提取器。

使用 python-docx 直接解析 docx 文件，提取中文年报的目录结构（章节层级）。
不依赖 pywin32 / MS Word，可在任何平台运行。

与 COM 版的区别：
- page_actual 为物理页估算值（page_estimator.py 版面高度累积模型，
  588 个 COM 真值标定），page_nominal 恒为 None（无排版引擎算不出页脚打印页）
- 章节标题识别规则与 COM 版完全一致
- 章节层级为 3 级：第X节(1) / 一、(2) / 1、(3)；“（一）”“（1）”不再识别

用法：
  uv run python -m scripts.indexing.extract_docx_toc_nocom <input.docx> [-o <output_dir>]
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

from docx import Document

from scripts.indexing.page_estimator import PageEstimator

# 标题识别与 B 区黑名单规则的唯一定义源在包内 toc_rules，此处反向 import。
from xunjianagent.sources.toc_rules import (
    _B_ZONE_PATTERNS,
    CJK,
    RE_L2,
    RE_L4,
    RE_SECTION,
    classify,
    is_b_zone,
    is_real,
)


def build_tree(flat: list[dict]) -> list[dict]:
    """栈算法构建嵌套树（与 COM 版完全一致）。"""
    tree, stack = [], []
    for item in flat:
        node = {
            'level': item['lvl'],
            'text': item['text'],
            'page_actual': item.get('page_actual'),
            'page_nominal': item.get('page_nominal'),
            'children': [],
        }
        lvl = item['lvl']
        while stack and stack[-1]['level'] >= lvl:
            stack.pop()
        (stack[-1]['children'] if stack else tree).append(node)
        while len(stack) >= lvl:
            stack.pop()
        stack.append(node)

    def prune(ns):
        for n in ns:
            prune(n['children']) if n['children'] else n.pop('children')
    prune(tree)
    return tree


def extract(docx_path: str, out_dir: str | None = None) -> list[dict]:
    """从 docx 提取目录结构（不依赖 Word COM）。

    Returns:
        list[dict]: 扁平 TOC 列表，每条含 lvl/text/page_actual(段落序数)/page_nominal(None)
    """
    doc = Document(docx_path)
    # 物理页码估算：按 body 流累积版面高度（详见 page_estimator.py），
    # 段落序号口径与本函数 para_idx 完全一致。
    page_of, _ = PageEstimator().estimate(docx_path)
    toc: list[dict] = []
    seen: set[str] = set()
    para_idx = 0

    for para in doc.paragraphs:
        para_idx += 1
        text = para.text.replace('\u0007', '').strip()
        if not text:
            continue

        lvl = classify(text)
        if not lvl or not is_real(text, lvl):
            continue

        # B 区过滤
        if is_b_zone(text):
            continue

        if lvl == 1:
            if text in seen:
                continue
            seen.add(text)

        # 物理页估算值；段序意外缺失时退回旧的 p//3 粗估兜底
        approx_page = page_of.get(para_idx) or max(1, para_idx // 3)

        toc.append({
            'p': para_idx,
            'lvl': lvl,
            'text': text,
            'page_actual': approx_page,
            'page_nominal': None,
        })

    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        base = os.path.splitext(os.path.basename(docx_path))[0]
        flat_path = os.path.join(out_dir, f'{base}_toc_flat.json')
        tree_path = os.path.join(out_dir, f'{base}_toc_tree.json')

        with open(flat_path, 'w', encoding='utf-8') as fh:
            json.dump(toc, fh, ensure_ascii=False, indent=2)

        nested = {
            'document': os.path.basename(docx_path),
            'total_entries': len(toc),
            'levels': {'1': '第X节', '2': '一、', '3': '1、'},
            'note': 'page_actual=段落序号近似(每3段≈1页)；page_nominal=None(非COM模式)',
            'tree': build_tree(toc),
        }
        with open(tree_path, 'w', encoding='utf-8') as fh:
            json.dump(nested, fh, ensure_ascii=False, indent=2)

    return toc


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print('用法: uv run python -m scripts.indexing.extract_docx_toc_nocom <input.docx> [-o <output_dir>]')
        sys.exit(1)
    src = sys.argv[1]
    out = 'output/toc_extract'
    if '-o' in sys.argv:
        out = sys.argv[sys.argv.index('-o') + 1]
    result = extract(src, out)
    print(f'已提取 {len(result)} 条目录，输出至 {out}')
