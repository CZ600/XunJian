#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
calibrate_page_estimator.py —— 用 COM 真值标定并验收 PageEstimator。

真值来源：output/toc_com_intermediates/*_目录与页码.json（Word COM 提取的真实
分页；编码 utf-8→gbk 回退）。文档源按 doc_id 在 --dataset 根目录（{code}/{year}/
{doc_type}/cn_*.docx）下递归查找。

工作内容：
  1. ``--search``：网格搜索 PageEstimator 全局常数，在文档子集上选 MAE 最优组合；
  2. 选定常数全量复验，输出与 ``p//3`` 基线的对比报告（MAE/P50/P95，
     按 doc_type 分组），markdown 落盘 --report。
  3. 选定参数需人工写回 page_estimator.py 模块头常数并注明日期。

用法::

    uv run python -m scripts.indexing.calibrate_page_estimator --search \
        --dataset test-dataset/定期报告数据集 \
        --dataset <年报数据集目录>
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

from scripts.indexing.page_estimator import PageEstimator

_PROJECT = Path(__file__).resolve().parents[2]
_INTERMEDIATES = _PROJECT / "output" / "toc_com_intermediates"

# 网格：以 page_estimator.py 模块头当前标定值为中心的邻域（v1 选定
# tbl_line_factor=1.2 / tbl_row_pad_pt=8.0 / height_scale=1.06，2026-08）。
GRID = [
    dict(tbl_line_factor=tf, tbl_row_pad_pt=pad, height_scale=hs)
    for tf in (1.0, 1.2, 1.35)
    for pad in (5.0, 8.0)
    for hs in (1.0, 1.06)
]


def load_truth() -> dict[str, list[dict]]:
    truth: dict[str, list[dict]] = {}
    for f in glob.glob(str(_INTERMEDIATES / "*_目录与页码.json")):
        data = None
        for enc in ("utf-8", "gbk"):
            try:
                data = json.load(open(f, encoding=enc))
                break
            except Exception:
                continue
        doc_id = os.path.basename(f).split("_目录")[0]
        if isinstance(data, list) and data:
            truth[doc_id] = data
    return truth


def index_dataset(roots: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for root in roots:
        for dirpath, _, files in os.walk(root):
            for fn in files:
                if fn.endswith(".docx") and fn[:-5].startswith("cn_"):
                    out.setdefault(fn[:-5], os.path.join(dirpath, fn))
    return out


def _summarize(errs) -> str:
    if not errs:
        return "无配对条目"
    srt = sorted(errs)
    return (f"MAE={statistics.mean(errs):.1f} P50={srt[len(srt)//2]} "
            f"P95={srt[min(int(len(srt)*.95), len(srt)-1)]} max={srt[-1]}")


def evaluate(truth, docs, params, limit=None) -> dict:
    """一趟遍历同时产出估算页与标记文本页；基线 p//3 同批对照。"""
    est = PageEstimator(**(params or {}))
    errs, base_errs = [], []
    by_type = defaultdict(list)
    used, t0 = 0, time.time()
    from docx import Document
    from docx.text.paragraph import Paragraph

    for doc_id, entries in sorted(truth.items()):
        path = docs.get(doc_id)
        if not path:
            continue
        want = {e["text"]: e["page_actual"] for e in entries if e.get("text")}
        dtype = os.path.basename(os.path.dirname(path))
        try:
            doc = Document(path)
        except Exception as exc:
            print(f"  ! 打开失败 {doc_id}: {exc}", file=sys.stderr)
            continue
        if est is not None:
            marks = set(want)
            _, mark_pages = est.estimate(path, marks=marks)
            for text, gpage in mark_pages.items():
                err = abs(gpage - want[text])
                errs.append(err)
                by_type[dtype].append(err)
        n = 0
        for para in doc.paragraphs:
            n += 1
            t = para.text.strip()
            if t in want:
                base_errs.append(abs(max(1, n // 3) - want.pop(t)))
        used += 1
        if limit and used >= limit:
            break
    return {"n_docs": used, "errs": errs, "base": base_errs,
            "by_type": by_type, "secs": time.time() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", action="append", default=[],
                    help="文档根目录，可多次；默认 test-dataset/定期报告数据集")
    ap.add_argument("--search", action="store_true", help="网格搜索常数")
    ap.add_argument("--subset", type=int, default=60,
                    help="搜索阶段使用的文档数上限")
    ap.add_argument("--limit", type=int, default=None, help="全量复验文档数上限")
    ap.add_argument("--report",
                    default=str(_PROJECT / "output" / "reports" /
                                "page_estimate_report.md"))
    args = ap.parse_args()

    roots = args.dataset or [str(_PROJECT / "test-dataset" / "定期报告数据集")]
    truth = load_truth()
    docs = index_dataset(roots)
    print(f"真值 {len(truth)} 文档，数据集可配对 "
          f"{sum(1 for d in truth if d in docs)}")

    best, best_mae = None, None
    if args.search:
        print(f"网格搜索 {len(GRID)} 组 × ≤{args.subset} 文档 …")
        for i, params in enumerate(GRID):
            r = evaluate(truth, docs, params, limit=args.subset)
            mae = statistics.mean(r["errs"]) if r["errs"] else 9e9
            flag = ""
            if best_mae is None or mae < best_mae:
                best, best_mae, flag = params, mae, " <-- 最优"
            print(f"  [{i+1}/{len(GRID)}] MAE={mae:.1f} {params}{flag}")
    params = best or {}

    full = evaluate(truth, docs, params, limit=args.limit)
    new_s, base_s = _summarize(full["errs"]), _summarize(full["base"])
    print(f"\nPageEstimator({params or '模块默认'}) : {new_s}"
          f"  [{full['n_docs']} 文档 {full['secs']:.0f}s]")
    print(f"基线 p//3                        : {base_s}")
    for dt, errs in sorted(full["by_type"].items(), key=lambda kv: -len(kv[1])):
        print(f"   {dt}: {_summarize(errs)}")

    def cells(s):
        p = s.split()
        return (p[0].split("=")[1], p[1].split("=")[1], p[2].split("=")[1])

    nb, bb = cells(new_s), cells(base_s)
    os.makedirs(os.path.dirname(args.report), exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as fh:
        fh.write(
            "# 页码估算校准报告\n\n"
            f"- 真值：output/toc_com_intermediates（COM Word 分页），"
            f"本次复验 {full['n_docs']} 文档\n"
            f"- 选定参数：`{json.dumps(params, ensure_ascii=False)}`\n"
            f"- 运行时间：{time.strftime('%Y-%m-%d %H:%M')}\n\n"
            "| 方案 | 条目 | MAE | P50 | P95 |\n|---|---|---|---|---|\n"
            f"| 基线 p//3 | {len(full['base'])} | {bb[0]} | {bb[1]} | {bb[2]} |\n"
            f"| PageEstimator | {len(full['errs'])} | {nb[0]} | {nb[1]}"
            f" | {nb[2]} |\n\n## 按 doc_type\n\n")
        for dt, errs in sorted(full["by_type"].items(),
                               key=lambda kv: -len(kv[1])):
            fh.write(f"- **{dt}**: {_summarize(errs)}\n")
    print(f"报告已写入 {args.report}")


if __name__ == "__main__":
    main()
