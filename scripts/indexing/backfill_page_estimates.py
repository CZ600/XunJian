#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
backfill_page_estimates.py —— 就地回填现有索引 JSON 的 page_actual。

背景：历史 nocom 构建的索引库（如 output/full_dataset_toc_extract）里
page_actual 是 ``max(1, p//3)`` 段序粗估，实测 MAE 186 页。本脚本利用
entry_id 中稳定的 ``P{顶层段序}`` 锚，用 page_estimator.py 的物理版面
模型重算每个条目的页码并就地更新：

  - 只改 toc_entries[].page_actual；title/preview/number_hits/page_nominal 不动；
  - schema_version 升至 5，并写入 meta.page_estimate 记录方法与时间；
  - 已带 meta.page_estimate 且非 --force 时跳过（断点续跑）；
  - 结束时在 --dir 下落盘 _backfill_summary.json 统计。

docx 定位：--dataset 根目录递归扫描（{code}/{year}/{doc_type}/cn_*.docx，
可多次传入）；也尝试索引同目录与绝对路径。

用法::

    uv run python -m scripts.indexing.backfill_page_estimates \
        --dir output/full_dataset_toc_extract \
        --dataset <年报数据集目录> \
        [--only-docids 命名清单.json] [--limit N] [--force]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

from scripts.indexing.page_estimator import PageEstimator

PROJECT = Path(__file__).resolve().parents[2]

SCHEMA_VERSION = 5
ANCHOR_RE = re.compile(r":P(\d+)$")


def index_datasets(roots: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for root in roots:
        for dirpath, _, files in os.walk(root):
            for fn in files:
                if fn.endswith(".docx") and fn[:-5].startswith("cn_"):
                    out.setdefault(fn[:-5], os.path.join(dirpath, fn))
    return out


def resolve_docx(entry: dict, docs: dict[str, str], dirpath: str) -> str | None:
    docx_file = entry.get("docx_file")
    cands = [os.path.join(dirpath, docx_file), docx_file]
    did = entry.get("doc_id")
    if did:
        cands.append(docs.get(did, ""))
    for c in cands:
        if c and os.path.isfile(c):
            return c
    return None


def backfill_index(index_path: Path, est: PageEstimator,
                   docs: dict[str, str], force=False,
                   only_nominal_missing=False) -> tuple[str, int]:
    """返回 ('updated'|'skipped'|'no_docx'|'error', 处理条目数)。"""
    with open(index_path, encoding="utf-8") as fh:
        data = json.load(fh)
    meta = data.get("meta") or {}
    if meta.get("page_estimate", {}).get("method") == "layout_v1" and not force:
        return "skipped", 0
    ents = data.get("toc_entries", [])
    if only_nominal_missing and ents:
        # 保护：已有真实分页（page_nominal 大多非空，即 COM 产物）的文件不动
        n_missing = sum(1 for e in ents if e.get("page_nominal") is None)
        if n_missing * 2 < len(ents):
            return "skipped", 0
    docx_path = resolve_docx(data, docs, str(index_path.parent))
    if not docx_path:
        return "no_docx", 0
    anchors, marks = {}, set()
    for ent in data.get("toc_entries", []):
        m = ANCHOR_RE.search(ent.get("entry_id", ""))
        if not m:
            continue
        p_no = int(m.group(1))
        anchors[id(ent)] = p_no
        marks.add(ent.get("title", ""))
    try:
        page_of, mark_pages = est.estimate(docx_path, marks=marks)
    except Exception as exc:
        print(f"  ! {os.path.basename(index_path)}: {exc}", file=sys.stderr)
        return "error", 0
    changed = 0
    for ent in data["toc_entries"]:
        p_no = anchors.get(id(ent))
        new_page = None
        if p_no is not None:
            new_page = page_of.get(p_no)
        if new_page is None:
            # 段序锚失效时退回按标题文本定位的首个命中页
            new_page = mark_pages.get(ent.get("title", ""))
        if new_page is not None and new_page != ent.get("page_actual"):
            ent["page_actual"] = int(new_page)
            changed += 1
    data["schema_version"] = SCHEMA_VERSION
    data.setdefault("meta", {})["page_estimate"] = {
        "method": "layout_v1",
        "calibrated_on": "com_truth_588docs",
        "backfilled_at": time.strftime("%Y-%m-%d %H:%M"),
        "changed_entries": changed,
    }
    tmp = f"{index_path}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False)
    os.replace(tmp, index_path)
    return "updated", changed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="索引 JSON 目录")
    ap.add_argument("--dataset", action="append", default=[],
                    help="docx 根目录，可多次")
    ap.add_argument("--only-docids", help="只处理指定 doc_id 清单(JSON 数组文件)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--force", action="store_true", help="已回填过也重算")
    ap.add_argument("--only-nominal-missing", action="store_true",
                    help="跳过 page_nominal 大多非空的文件（保护 COM 真值产物）")
    args = ap.parse_args()

    ddir = Path(args.dir)
    paths = sorted(ddir.glob("*_索引.json"))
    if args.only_docids:
        only = {d if str(d).startswith("cn_") else f"cn_{d}"
                for d in json.load(open(args.only_docids, encoding="utf-8"))}

        def doc_id_of(p: Path) -> str:
            # 文件名 {code}_{year}_{type}_cn_{id}_索引.json → cn_{id}
            return "_".join(p.name[: -len("_索引.json")].split("_")[-2:])

        paths = [p for p in paths if doc_id_of(p) in only]
    roots = args.dataset or [str(PROJECT / "test-dataset" / "定期报告数据集")]
    docs = index_datasets(roots)
    est = PageEstimator()
    stat = {"updated": 0, "skipped": 0, "no_docx": 0, "error": 0}
    t0 = time.time()
    no_docx_files = []
    errors = []
    total_changed = 0
    done = 0
    for i, path in enumerate(paths, 1):
        status, changed = backfill_index(
            path, est, docs, force=args.force,
            only_nominal_missing=args.only_nominal_missing)
        stat[status] += 1
        total_changed += changed
        if status == "no_docx":
            no_docx_files.append(path.name)
        elif status == "error":
            errors.append(path.name)
        if status == "updated":
            done += 1
            if done % 200 == 0:
                print(f"  进度 {i}/{len(paths)} 已更新 {done} "
                      f"(耗时 {time.time()-t0:.0f}s)")
        if args.limit and done >= args.limit:
            break
    summary = {
        "dir": str(ddir), "finished_at": time.strftime("%Y-%m-%d %H:%M"),
        "elapsed_secs": round(time.time() - t0), **stat,
        "changed_entries_total": total_changed,
        "no_docx_samples": no_docx_files[:20],
        "errors": errors[:20],
    }
    out = ddir / "_backfill_summary.json"
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if stat["no_docx"] or stat["error"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
