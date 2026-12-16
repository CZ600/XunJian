#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
extract_docx_toc_pages.py
提取 Word(.docx) 的目录结构（章节层级）以及每个条目的【真实 Word 物理页码】。

原理：用本机已安装的 MS Word 通过 pywin32 (COM) 打开文档，逐段读取
      Range.Information(wdActiveEndPageNumber) 得到 Word 实际分页后的物理页码。
      这比任何“重新渲染/估算”都权威，因为它就是 Word 自己的分页结果。

用法：
  uv run python -m scripts.indexing.extract_docx_toc_pages <input.docx> [-o <output_dir>]

依赖：pip install pywin32   （且本机已安装 Microsoft Word）

说明：
  - 该年报类文档不依赖 Word 内置标题样式，而是用“第X节 / 一、/ 1、”等中文编号
    作为章节标识，因此按文本模式识别标题；如用于其它类型文档可在此扩展规则。
  - 章节层级为 3 级：第X节(1) / 一、(2) / 1、(3)；“（一）”“（1）”不再识别
    （历史 5 级方案中过细层级会扰乱结构，有效层级树实际只有 3 层）。
  - 文档本身不含分页元数据（无 lastRenderedPageBreak），故必须用 Word 真实分页。
"""
import re, json, csv, os, sys
import win32com.client

wdActiveEndPageNumber = 3          # 物理页（从文档开头第 1 页起算）
wdActiveEndAdjustedPageNumber = 1  # 页脚打印页（分节重排时与物理页不同）

# 标题识别与 B 区黑名单规则的唯一定义源在包内 toc_rules，此处反向 import 并转出。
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


def build_tree(flat):
    """用栈把扁平(按文档顺序、带 lvl)的列表还原成嵌套树。"""
    tree, stack = [], []
    for item in flat:
        node = {'level': item['lvl'], 'text': item['text'],
                'page_actual': item.get('page_actual'),
                'page_nominal': item.get('page_nominal'), 'children': []}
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


def extract(path, out_dir):
    word = win32com.client.Dispatch("Word.Application")
    word.Visible = False
    word.DisplayAlerts = False
    toc, seen = [], set()
    try:
        doc = word.Documents.Open(os.path.abspath(path), ReadOnly=True)
        try:
            word.ActiveWindow.View.Type = 3  # wdPrintView
        except Exception:
            pass
        n = 0
        for para in doc.Paragraphs:
            n += 1
            t = para.Range.Text.replace('\r', '').replace('\n', '').replace('\u0007', '').strip()
            if not t:
                continue
            lvl = classify(t)
            if not lvl or not is_real(t, lvl):
                continue
            # B 区过滤：财务报表本体行项目不进 A 区 TOC 树
            if is_b_zone(t):
                continue
            if lvl == 1:
                if t in seen:
                    continue
                seen.add(t)
            try:
                phys = para.Range.Information(wdActiveEndPageNumber)
                nom = para.Range.Information(wdActiveEndAdjustedPageNumber)
            except Exception:
                phys = nom = None
            toc.append({'p': n, 'lvl': lvl, 'text': t,
                        'page_actual': phys, 'page_nominal': nom})
        doc.Close(False)
    finally:
        word.Quit()

    os.makedirs(out_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(path))[0]
    md, csvp, jp, jph = (os.path.join(out_dir, base + '_目录与页码.md'),
                         os.path.join(out_dir, base + '_目录与页码.csv'),
                         os.path.join(out_dir, base + '_目录与页码.json'),
                         os.path.join(out_dir, base + '_目录层级.json'))
    L = {1: '第X节级', 2: '一、级', 3: '1、级'}
    lines = ['# %s — 目录结构与页码\n' % os.path.basename(path),
             '> 实际Word页码=文档物理页（封面第1页）；标注页码=页脚打印页。\n']
    for r in toc:
        ind = '  ' * (r['lvl'] - 1)
        a = '第%d页' % r['page_actual'] if r['page_actual'] else '?'
        n = '标注%s' % r['page_nominal'] if r['page_nominal'] is not None else '—'
        lines.append('%s* %s　——　实际 %s（%s）' % (ind, r['text'], a, n))
    open(md, 'w', encoding='utf-8').write('\n'.join(lines))
    with open(csvp, 'w', encoding='utf-8-sig', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['层级', '层级名', '标题', '实际Word页码', '标注页码'])
        for r in toc:
            w.writerow([r['lvl'], L.get(r['lvl'], ''), r['text'],
                        r.get('page_actual') or '',
                        r.get('page_nominal') if r.get('page_nominal') is not None else ''])
    json.dump(toc, open(jp, 'w'), ensure_ascii=False, indent=1)
    # 嵌套层级 JSON
    nested = {'document': os.path.basename(path), 'total_entries': len(toc),
              'levels': {str(k): v for k, v in
                         {1: '第X节', 2: '一、', 3: '1、'}.items()},
              'note': 'page_actual=Word 物理页码(封面第1页)；page_nominal=页脚标注页码。',
              'tree': build_tree(toc)}
    json.dump(nested, open(jph, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    print('已提取 %d 条目录，输出至 %s' % (len(toc), out_dir))
    return toc

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print('用法: uv run python -m scripts.indexing.extract_docx_toc_pages <input.docx> [-o <output_dir>]')
        sys.exit(1)
    src = sys.argv[1]
    out = 'output/toc_extract'
    if '-o' in sys.argv:
        out = sys.argv[sys.argv.index('-o') + 1]
    extract(src, out)
