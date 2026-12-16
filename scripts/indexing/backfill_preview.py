#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用 python-docx 为现有索引 backfill preview（不依赖 Word COM）。

背景：Word COM 的 ``Range.Information(wdActiveEndPageNumber)`` 每段约 50ms，
一份年报 2 万段 ≈ 20 分钟，批量构建不可行。现有索引的 ``page_actual`` 已由 COM
提取存盘，仅 ``preview`` 空（导致 ``search_toc`` 对核心财务词召回为 0）。本脚本用
python-docx 按 toc 标题定位章节首段（加载 <1s），回填 ``preview`` 与 ``number_hits``，
使检索召回与摘要预览恢复，且不重新跑 COM。

preview 语义：该标题之后首个 ≥ ``_MIN_LEN`` 字的正文段（跳过子标题/单位行等短段），
在遇到同级或更高级标题时停止。与 COM 版"该物理页首段"略有差异，但对检索召回与
摘要预览等价或更优（章节首段通常比页首段更切题）。

用法：
  # 单文件
  uv run python -m scripts.indexing.backfill_preview <索引.json>
  # 批量（默认 output/toc_extract，跳过 preview 已填充的老年报）
  uv run python -m scripts.indexing.backfill_preview --batch
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from docx import Document  # type: ignore[import-untyped]
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph

from scripts.indexing.thick_report import _NUMBER_RE

_PROJECT = Path(__file__).resolve().parents[2]
_DATASET = _PROJECT / "test-dataset" / "定期报告数据集"
_OUTPUT = _PROJECT / "output" / "toc_extract"

_PREVIEW_MAX_CHARS = 200
# 正文首段最小字数：低于此长度的段落视为标题/单位行（如"单位：股"）跳过。
_MIN_LEN = 30
# 标题层级行内最大扫描窗口（标题后多少段内找首段）。
_SCAN_WINDOW = 40
_NUMERATION = "一二三四五六七八九十"


def _title_kind(text: str) -> int:
    """返回标题层级：1=第X节，2=一、，3=1、，0=非标题。"""
    if not text:
        return 0
    if text.startswith("第") and "节" in text[:5]:
        return 1
    if len(text) > 1 and text[0] in _NUMERATION and text[1] == "、":
        return 2
    if text[0].isdigit() and "、" in text[:3]:
        return 3
    return 0


def _first_section_paragraph(paras: list[str], title: str) -> str:
    """在段落流中定位 ``title``，返回其后首个 ≥ ``_MIN_LEN`` 字的正文段。

    遇到同级或更高级标题（``_title_kind`` 不大于当前标题）即停止，避免越过下一节。
    定位先精确匹配，再退化到包含匹配；定位失败返回空串。
    """
    tk = _title_kind(title)
    start = -1
    for i, p in enumerate(paras):
        if p == title:
            start = i
            break
    if start < 0:
        for i, p in enumerate(paras):
            if title and title in p:
                start = i
                break
    if start < 0:
        return ""
    for q in paras[start + 1: start + 1 + _SCAN_WINDOW]:
        qk = _title_kind(q)
        if qk and qk <= tk:
            break
        if len(q) >= _MIN_LEN:
            return q[:_PREVIEW_MAX_CHARS]
    return ""


def _resolve_docx(index_path: Path, company_code: str, fiscal_year, doc_type: str, docx_file: str,
                  docx_index: dict[str, Path] | None = None) -> Path | None:
    """按 toc_index._resolve_docx_path 同源逻辑定位 docx（索引同目录→自身→数据集目录）。

    ``docx_index`` 为 doc_id → 路径 的全量索引（由 --dataset 根目录扫描建立），
    供数据源不在默认 test-dataset 布局时兜底。
    """
    for cand in (
        index_path.parent / docx_file,
        Path(docx_file),
        _DATASET / company_code / str(fiscal_year) / doc_type / docx_file,
    ):
        if cand.is_file():
            return cand
    if docx_index:
        stem = docx_file[:-5] if docx_file.endswith(".docx") else docx_file
        hit = docx_index.get(stem)
        if hit and hit.is_file():
            return hit
    return None


def _load_blocks(docx_path: Path) -> list[str]:
    """加载 docx 段落+表格文本流（按文档顺序），与 toc_index._load_docx_blocks 同源。

    python-docx 的 ``doc.paragraphs`` 只遍历 ``<w:p>``，会跳过 ``<w:tbl>``，导致
    分布在表格里的财务数据（L3 附注小节尤甚）无法进入 preview。这里按 body 子元素
    顺序遍历，把表格文本化后一并纳入，使 L3 小节的表格内容也能作为 preview 来源、
    被检索召回。
    """
    doc = Document(str(docx_path))
    blocks: list[str] = []
    for child in doc.element.body.iterchildren():
        if child.tag == qn("w:p"):
            text = Paragraph(child, doc).text.strip()  # type: ignore[arg-type]
            if text:
                blocks.append(text)
        elif child.tag == qn("w:tbl"):
            table = Table(child, doc)  # type: ignore[arg-type]
            rows = [" ".join(c.text.strip() for c in row.cells) for row in table.rows]
            joined = " ".join(r for r in rows if r)
            if joined:
                blocks.append(joined)
    return blocks


def build_docx_index(dataset_roots: list[str]) -> dict[str, Path]:
    """递归扫描数据集根，建 doc_id(文件名去 .docx) → 路径 索引。"""
    out: dict[str, Path] = {}
    for root in dataset_roots:
        for dirpath, _, files in os.walk(root):
            for fn in files:
                if fn.endswith(".docx") and fn[:-5].startswith("cn_"):
                    out.setdefault(fn[:-5], Path(dirpath) / fn)
    return out


def backfill_index(index_path: Path, *, force: bool = False,
                   docx_index: dict[str, Path] | None = None) -> tuple[int, int, int] | None:
    """回填单个索引文件的 preview/number_hits。

    Args:
        index_path: 索引 JSON 路径。
        force: 即使 preview 已填充也重算（默认跳过已填充条目）。
        docx_index: --dataset 数据源的 doc_id 索引（可选）。

    Returns:
        (已填充条目数, 总 toc 条目数, 文档数)；docx 不可用时返回 None。
    """
    with open(index_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    items = data if isinstance(data, list) else [data]

    # 任一记录能定位到 docx 即用该 docx 回填其条目；定位不到的记录原样保留。
    docx_cache: dict[Path, list[str]] = {}
    filled = 0
    total = 0
    for item in items:
        docx_file = item.get("docx_file", "")
        doc_type = item.get("doc_type", "annual_report")
        if not docx_file:
            continue
        # PDF 来源的索引（build_toc_index_pdf 产物）不走 python-docx 回填。
        if docx_file.lower().endswith(".pdf"):
            continue
        try:
            docx_path = _resolve_docx(index_path, item["company_code"], item["fiscal_year"], doc_type, docx_file,
                                      docx_index=docx_index)
            if docx_path is None:
                continue
            if docx_path not in docx_cache:
                docx_cache[docx_path] = _load_blocks(docx_path)
            paras = docx_cache[docx_path]
        except Exception as exc:  # 单记录 docx 损坏不影响整文件其余条目
            print(f"    ! {item.get('doc_id', '?')}: {exc}", file=sys.stderr)
            continue
        for e in item.get("toc_entries", []):
            total += 1
            if not force and e.get("preview", "").strip():
                filled += 1
                continue
            preview = _first_section_paragraph(paras, e["title"])
            e["preview"] = preview
            e["number_hits"] = _NUMBER_RE.findall(e["title"] + (preview or ""))
            if preview:
                filled += 1

    with open(index_path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=1)
    return filled, total, len(items)


def main() -> int:
    ap = argparse.ArgumentParser(description="用 python-docx 为现有索引 backfill preview。")
    ap.add_argument("path", nargs="?", help="单个索引 JSON 路径（与 --batch 互斥）")
    ap.add_argument("--batch", action="store_true", help="批量处理 output/toc_extract 下所有索引")
    ap.add_argument("--force", action="store_true", help="即使 preview 已填充也重算")
    ap.add_argument("--dir", default=str(_OUTPUT), help="批量模式索引目录")
    ap.add_argument("--dataset", action="append", default=[],
                    help="额外 docx 数据源根目录，可多次（用于源不在 test-dataset 布局的索引库）")
    args = ap.parse_args()

    docx_index = build_docx_index(args.dataset) if args.dataset else None
    if docx_index:
        print(f"docx 索引建立: {len(docx_index)} 文件")

    if args.batch:
        targets = sorted(Path(args.dir).glob("*_索引.json"))
        print(f"批量处理 {len(targets)} 个索引文件（force={args.force}）")
        grand_filled = grand_total = n_docs = skipped = 0
        for i, p in enumerate(targets, 1):
            # 老年报（preview 本就填充）默认跳过，除非 force。
            is_old = p.name.endswith("年报_索引.json")
            if is_old and not args.force:
                continue
            res = backfill_index(p, force=args.force, docx_index=docx_index)
            if res is None:
                skipped += 1
                print(f"  [{i}/{len(targets)}] {p.name}: 无 docx，跳过")
                continue
            f, t, d = res
            grand_filled += f
            grand_total += t
            n_docs += d
            print(f"  [{i}/{len(targets)}] {p.name}: {f}/{t} 条已填充 preview")
        print(f"\n完成：{grand_filled}/{grand_total} 条已填充 | {n_docs} 文档 | {skipped} 跳过(无docx)")
        return 0

    if not args.path:
        ap.error("请提供索引路径或 --batch")
    res = backfill_index(Path(args.path), force=args.force)
    if res is None:
        print("docx 不可用，无法 backfill", file=sys.stderr)
        return 1
    f, t, d = res
    print(f"{args.path}: {f}/{t} 条已填充 preview（{d} 文档）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
