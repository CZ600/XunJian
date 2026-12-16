#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
batch_build_index.py —— 批量构建公司信息库索引。

直接扫描 test-dataset/定期报告数据集 的全部 docx（不再依赖 pdf_source_mapping.csv
+ transform_data 中间目录，也不再按类型"只取最新一期"——每个披露年×类型×文档
都会建索引），按 IndexerRegistry 分发到对应索引器，输出标准索引 JSON。

文档类型分发：
- 厚报告族（annual_report/semi_report/q1_report/q3_report）与短公告族
  （performance_forecast/risk_warning/equity_distribution）均由 registry 处理；
- 问询函/问询函回复（inquiry_letter/inquiry_reply）属 Agent 禁阅内容，绝不索引
  （定期报告数据集目录本身不含这两类，registry 层仍保留防御性拦截）。

索引 schema v4：entry_id/item_id 含 doc_id 段，同年同类型多文档不互相覆盖。

nocom 路径（本脚本）无 Word 依赖，C 区附注科目不在此提取（保留由 COM 版
``build_toc_index.py`` 单文件路径产出）。

用法：
  uv run python -m scripts.indexing.batch_build_index
  uv run python -m scripts.indexing.batch_build_index --company 000038.SZ
  uv run python -m scripts.indexing.batch_build_index --type risk_warning
  uv run python -m scripts.indexing.batch_build_index --prune-legacy  # 清理旧式冗余索引
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from scripts.indexing.registry import (
    build_default_registry,
    is_forbidden,
    is_supported,
)


# 旧式索引文件名形态：{code}_{year}年报_索引.json（v1 产物，仅年报）。
_LEGACY_INDEX_RE = re.compile(r'^(\d{6}\.(?:SZ|SH))_(\d{4})年报_索引\.json$')


def _load_doc_index_targets() -> list[dict]:
    """全量扫描定期报告数据集目录，构建索引目标列表。

    枚举 ``定期报告数据集/{code}/{year}/{doc_type}/*.docx`` 的每一个 docx
    （问询函类目录不存在于该数据集；若误入由 registry 层拦截）。相比旧版
    "每个 (公司, 类型) 只取最新一期"的策略，全量构建保证任一披露年的公告
    （如一个年份内的多份 risk_warning）都进入信息库，供按基准披露年锚定的
    资料窗口匹配。

    Returns:
        list[dict]: 每条含 {code, year, doc_type, cn_id, docx_path}。
    """
    root = Path(__file__).resolve().parents[2]
    dataset_dir = root / 'test-dataset' / '定期报告数据集'

    if not dataset_dir.is_dir():
        print(f'错误: 找不到 {dataset_dir}', file=sys.stderr)
        return []

    targets: list[dict] = []
    for company_dir in sorted(dataset_dir.iterdir()):
        if not company_dir.is_dir():
            continue
        for year_dir in sorted(company_dir.iterdir()):
            if not (year_dir.is_dir() and year_dir.name.isdigit()):
                continue
            year = int(year_dir.name)
            for type_dir in sorted(year_dir.iterdir()):
                if not type_dir.is_dir():
                    continue
                doc_type = type_dir.name
                if is_forbidden(doc_type):
                    print(f'  [跳过] {company_dir.name} {year} {doc_type}：'
                          '禁止索引类型（Agent 禁阅）')
                    continue
                for docx_path in sorted(type_dir.glob('*.docx')):
                    if docx_path.name.startswith('~$'):
                        # Word 打开文档时的锁文件（~$xxx.docx），非真实文档。
                        continue
                    targets.append({
                        'code': company_dir.name,
                        'year': year,
                        'doc_type': doc_type,
                        'cn_id': docx_path.stem,
                        'docx_path': docx_path,
                    })
    return targets


# ---- 批量构建 ----

def build_index_for_target(
    target: dict,
    registry: dict,
    output_dir: Path,
) -> Path | None:
    """为单个 (公司, 类型) 目标构建索引 JSON。"""
    code = target['code']
    year = target['year']
    doc_type = target['doc_type']
    doc_id = target['cn_id']
    docx_path = target['docx_path']

    # 三层防线：禁止类型绝不索引（即便误入也应在此拦下）
    if is_forbidden(doc_type):
        print(f'  [跳过] {code} {doc_type}：禁止索引类型（Agent 禁阅）')
        return None

    indexer = registry.get(doc_type)
    if indexer is None:
        if not is_supported(doc_type):
            print(f'  [跳过] {code} {doc_type}：暂未支持的类型')
        return None

    print(f'  {code} {doc_type} ({year}) ... ', end='', flush=True)

    try:
        index = indexer.extract(
            str(docx_path),
            company_code=code,
            fiscal_year=year,
            doc_type=doc_type,
            doc_id=doc_id,
        )

        if not index['toc_entries']:
            print('无目录条目')
            return None

        # 新式文件名：{code}_{year}_{doc_type}_{doc_id}_索引.json
        out_path = output_dir / f'{code}_{year}_{doc_type}_{doc_id}_索引.json'
        out_path.write_text(
            json.dumps(index, ensure_ascii=False, indent=2), 'utf-8'
        )

        n_toc = len(index['toc_entries'])
        n_acc = len(index['account_items'])
        print(f'{n_toc} TOC + {n_acc} 科目 → {out_path.name}')
        return out_path

    except Exception as e:
        print(f'失败: {e}')
        return None


def prune_legacy_indices(output_dir: Path, built_targets: list[dict]) -> int:
    """删除已被本次全量重建覆盖的旧式 ``{code}_{year}年报_索引.json``。

    旧式文件与对应新式 ``{code}_{year}_annual_report_{doc_id}_索引.json``
    指向同一 docx 时纯属冗余（匹配窗口会把两份都当候选，徒增混乱）。
    仅当旧式文件的 (code, fiscal_year, docx_file) 存在新式等价物时删除；
    无等价物（如 docx 已不在数据集目录）则保留并提示人工确认。

    Returns:
        删除的文件数。
    """
    built_keys = {
        (t['code'], t['year'], t['doc_type'], t['cn_id'])
        for t in built_targets
    }
    removed = 0
    for path in sorted(output_dir.glob('*年报_索引.json')):
        matched = _LEGACY_INDEX_RE.match(path.name)
        if not matched:
            print(f'  [保留] 无法解析的旧式文件：{path.name}')
            continue
        code, year_str = matched.groups()
        year = int(year_str)
        try:
            payload = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError):
            print(f'  [保留] 读取失败：{path.name}')
            continue
        docx_file = payload.get('docx_file', '')
        doc_id = Path(docx_file).stem
        if (code, year, 'annual_report', doc_id) in built_keys:
            path.unlink()
            removed += 1
            print(f'  [删除] 旧式冗余索引：{path.name}')
        else:
            print(f'  [保留] 无新式等价物：{path.name}（docx={docx_file}）')
    return removed


def main():
    parser = argparse.ArgumentParser(description='批量构建公司信息库索引')
    parser.add_argument('--company', default=None, help='只构建指定公司（如 000038.SZ）')
    parser.add_argument('--type', default=None, help='只构建指定文档类型（如 semi_report）')
    parser.add_argument('-o', '--output', default='output/toc_extract', help='输出目录')
    parser.add_argument(
        '--prune-legacy',
        action='store_true',
        help='构建后删除已被新式索引覆盖的旧式 {code}_{year}年报_索引.json',
    )
    args = parser.parse_args()

    all_targets = _load_doc_index_targets()
    if not all_targets:
        print('错误: 未找到可用的 docx 文件', file=sys.stderr)
        sys.exit(1)

    # 按筛选条件过滤（prune 判定始终基于全量目标集合）
    targets = list(all_targets)
    if args.company:
        targets = [t for t in targets if t['code'] == args.company]
    if args.type:
        targets = [t for t in targets if t['doc_type'] == args.type]

    registry = build_default_registry()
    supported_types = sorted({t['doc_type'] for t in targets} & set(registry))
    skipped_types = sorted({t['doc_type'] for t in targets} - set(registry))

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f'批量构建：{len(targets)} 个目标（将处理类型 {supported_types}）')
    if skipped_types:
        print(f'  将跳过暂未支持的类型：{skipped_types}\n')
    else:
        print()

    success = 0
    built: list[dict] = []
    for target in targets:
        if build_index_for_target(target, registry, output_dir):
            success += 1
            built.append(target)
    print(f'\n完成: {success}/{len(targets)} 个')

    if args.prune_legacy:
        print('\n清理旧式冗余索引：')
        removed = prune_legacy_indices(output_dir, all_targets)
        print(f'删除 {removed} 个旧式文件')


if __name__ == '__main__':
    main()
