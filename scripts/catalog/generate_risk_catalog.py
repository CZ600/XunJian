#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
将 output/风险分类清单-精简版.md 转换为 risk_catalog.json。

输出到 xunjianagent/risk_hypothesis/data/risk_catalog.json
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any


# ---- 导航规则（按一级分类 + 风险关键词生成合理的导航线索） ----

def _build_navigation(category: str, name: str, members: list[str]) -> str:
    """根据风险类型自动生成验证导航线索。

    规则：
    - 涉及具体科目的 → 指向 C 区附注科目 + A 区相关章节
    - 涉及经营指标的 → 指向 A 区"管理层讨论与分析"
    - 涉及治理的 → 指向 A 区"公司治理" + 相关公告
    - 涉及财务数据的 → 指向 A 区"主要会计数据" + C 区相关科目
    """

    # 关键词 → 导航映射
    category_rules: dict[str, str] = {
        '财务舞弊风险': '读A区"主要会计数据和财务指标" + C区对应科目附注',
        '经营风险': '读A区"管理层讨论与分析/主营业务分析" + C区对应科目附注',
        '治理及运作风险': '读A区"公司治理" + "重要事项" + 相关公告原文',
        '市场风险': '读A区"公司业务概要" + 市场相关披露原文',
        '其他风险': '读A区"重要事项" + C区对应科目附注',
        '退市风险': '读A区"重要提示" + "公司治理"相关章节',
    }

    base = category_rules.get(category, '读A区相关章节 + C区对应科目附注')

    # 具体科目导航细化
    account_map = {
        '商誉': "C区附注'商誉'科目 + A区'主要控股参股公司分析'",
        '应收账款': "C区附注'应收账款'科目 + A区'主要会计数据'",
        '存货': "C区附注'存货'科目 + A区'管理层讨论与分析'",
        '固定资产': "C区附注'固定资产'科目 + A区'主营业务分析'",
        '在建工程': "C区附注'在建工程'科目 + A区'重要事项/重大投资'",
        '无形资产': "C区附注'无形资产'科目",
        '收入': "A区'主要会计数据' + '主营业务分析/收入构成'",
        '毛利率': "A区'主营业务分析/毛利率变动'",
        '现金流': "A区'现金流' + C区'现金流量表附注'",
        '关联交易': "A区'关联交易' + '重要事项'",
        '信息披露': "A区'公司治理' + 年报整体披露质量",
        '审计': "A区'审计报告' + '公司治理/内控'",
        '担保': "A区'重要事项/对外担保'",
        '退市': "A区'重要提示/退市风险警示'",
    }

    for keyword, nav in account_map.items():
        if keyword in name or any(keyword in m for m in members):
            return nav

    return base


def parse_markdown(md_path: str) -> list[dict[str, Any]]:
    """从精简版 Markdown 解析 120 条风险清单。"""
    with open(md_path, 'r', encoding='utf-8') as fh:
        text = fh.read()

    entries: list[dict[str, Any]] = []
    current_category = ''

    # 匹配一级分类标题：### 其他风险（原 66 → 精简 12；片段 195）
    cat_re = re.compile(r'^### (.+?)（原')
    # 匹配规范条目：- **商誉减值计提不充分** （419）
    item_re = re.compile(r'^- \*\*(.+?)\*\* （(\d+)）')
    # 匹配成员条目：  - 坏账准备计提不充分（83）
    member_re = re.compile(r'^  - (.+?)（(\d+)）')

    lines = text.split('\n')
    i = 0
    current_item: dict | None = None
    entry_idx = 0

    while i < len(lines):
        line = lines[i]

        # 检测一级分类
        cat_m = cat_re.match(line)
        if cat_m:
            current_category = cat_m.group(1).strip()
            i += 1
            continue

        # 检测规范条目
        item_m = item_re.match(line)
        if item_m:
            if current_item is not None:
                entries.append(current_item)
            entry_idx += 1
            current_item = {
                'id': f'RC{entry_idx:03d}',
                'primary_category': current_category,
                'standard_name': item_m.group(1).strip(),
                'case_count': int(item_m.group(2)),
                'members': [],
            }
            i += 1
            continue

        # 检测成员条目
        member_m = member_re.match(line)
        if member_m and current_item is not None:
            member_name = member_m.group(1).strip()
            current_item['members'].append(member_name)
            i += 1
            continue

        i += 1

    # 收尾最后一条
    if current_item is not None:
        entries.append(current_item)

    # 为每条添加导航
    for entry in entries:
        entry['navigation'] = _build_navigation(
            entry['primary_category'],
            entry['standard_name'],
            entry.get('members', []),
        )

    return entries


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    md_path = root / 'output' / '风险分类清单-精简版.md'
    out_path = (
        root
        / 'xunjianagent'
        / 'risk_hypothesis'
        / 'data'
        / 'risk_catalog.json'
    )

    if not md_path.is_file():
        print(f'错误：找不到 {md_path}', file=sys.stderr)
        sys.exit(1)

    entries = parse_markdown(str(md_path))
    catalog = {
        'version': '1.0',
        'source': 'results.sqlite3 results表，精简后120条',
        'total': len(entries),
        'entries': entries,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as fh:
        json.dump(catalog, fh, ensure_ascii=False, indent=2)

    print(f'已生成 risk_catalog.json：{len(entries)} 条风险清单')
    print(f'输出路径：{out_path}')


if __name__ == '__main__':
    main()
