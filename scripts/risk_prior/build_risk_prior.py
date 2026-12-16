# -*- coding: utf-8 -*-
"""离线聚合风险类型先验权重表 v1（构成比口径，供融合打分体系查表）。

从案例库 ``results.sqlite3``（问询函解析库，只含被问询公司）与
``risk_hypothesis/data/risk_catalog.json``（54 条 TAG 权威目录）产出：

1. ``risk_prior.csv`` —— TAG / 一级分类两级行的构成比权重长表；
2. ``risk_cooccurrence.csv`` —— 54×54 文档级共现上三角（n_docs + jaccard）；
3. ``risk_prior.meta.json`` —— 口径声明、参数与源库指纹。

v1 口径（重要）：案例库无负例公司，只能估 P(TAG|被问询) 的构成比，
估不出似然比 P(被问询|TAG)。权重定义::

    p  = (n_docs + 0.5) / (N_docs + 1)          # Jeffreys 平滑
    p̄  = 54 条 TAG 平滑构成比的几何平均
    beta_raw = log(p / p̄)                        # Σbeta_raw ≡ 0（中心化）
    beta     = (n·beta_raw + K·beta_c)/(n + K)   # 向分类锚收缩，K=50

负值表示该 TAG 在问询函中的构成比低于平均；绝对量级无意义，由融合层
w_a 吸收，仅相对差异有效。库内"其他XX"二级类型不产出行（agent 的
risk_type 只引用目录条目），只经 primary_type 统计入分类锚。

名称归一：目录 ``资金体外循环 / 占用嫌疑`` 与库内 ``资金体外循环/占用嫌疑``
归一为同一键；产出行的 ``tag`` 列保留目录原名，``tag_key`` 为归一键。

用法（仓库根目录）::

    uv run python scripts/risk_prior/build_risk_prior.py
    uv run python scripts/risk_prior/build_risk_prior.py --input results.sqlite3
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from xunjianagent.risk_hypothesis.risk_prior import (  # noqa: E402
    normalize_tag_name,
)

_CATALOG_PATH = (
    _REPO_ROOT / "xunjianagent" / "risk_hypothesis" / "data" / "risk_catalog.json"
)
_DEFAULT_INPUT = _REPO_ROOT / "results.sqlite3"
_DEFAULT_OUTPUT_DIR = (
    _REPO_ROOT / "xunjianagent" / "risk_hypothesis" / "data"
)

SHRINK_K = 50
"""收缩强度：文档数达到 K 的 TAG 基本保留自身权重，不足者向分类锚靠拢。"""

_JEFFREYS_ALPHA = 0.5
"""拉普拉斯/Jeffreys 平滑伪计数，保证零覆盖 TAG 的构成比为有限正值。"""

PRIOR_COLUMNS = [
    "kind", "tag", "tag_key", "primary_category",
    "n_docs", "n_companies", "p_composition", "beta_raw", "beta",
]

COOCCURRENCE_COLUMNS = [
    "tag_a", "tag_b", "n_docs_a", "n_docs_b", "n_docs_ab", "jaccard",
]


def load_catalog_entries(
    catalog_path: Path = _CATALOG_PATH,
) -> list[dict[str, str]]:
    """读取权威目录，返回 [{tag, tag_key, primary_category}]（按文件序）。"""
    with open(catalog_path, encoding="utf-8") as fh:
        catalog = json.load(fh)
    return [
        {
            "tag": entry["standard_name"],
            "tag_key": normalize_tag_name(entry["standard_name"]),
            "primary_category": entry["primary_category"],
        }
        for entry in catalog["entries"]
    ]


def compute_risk_prior(
    catalog_entries: Sequence[Mapping[str, str]],
    tag_doc_counts: Mapping[str, int],
    tag_company_counts: Mapping[str, int],
    category_doc_counts: Mapping[str, int],
    category_company_counts: Mapping[str, int],
    total_docs: int,
    shrink_k: int = SHRINK_K,
) -> Any:
    """由文档级计数计算 TAG / 分类两级行的构成比权重长表。

    所有构成比共用 Jeffreys 平滑 ``p = (n + 0.5) / (N + 1)``；p̄ 取全部
    目录 TAG（含零覆盖）平滑构成比的几何平均，保证 ``Σbeta_raw ≡ 0``。
    分类行不做收缩（其 n 通常远大于 K），``beta_raw`` 与 ``beta`` 同值。
    """
    import pandas as pd

    if total_docs <= 0:
        raise ValueError("total_docs 必须为正（案例库为空）")
    denominator = total_docs + 2 * _JEFFREYS_ALPHA

    def smoothed(n: int) -> float:
        return (n + _JEFFREYS_ALPHA) / denominator

    p_tags = {
        entry["tag_key"]: smoothed(tag_doc_counts.get(entry["tag_key"], 0))
        for entry in catalog_entries
    }
    log_p_bar = sum(math.log(p) for p in p_tags.values()) / len(p_tags)

    def beta_of(n_docs: int) -> float:
        return math.log(smoothed(n_docs)) - log_p_bar

    category_beta = {
        category: beta_of(category_doc_counts.get(category, 0))
        for category in {e["primary_category"] for e in catalog_entries}
    }

    rows: list[dict[str, Any]] = []
    for entry in catalog_entries:
        key = entry["tag_key"]
        n_docs = tag_doc_counts.get(key, 0)
        beta_raw = beta_of(n_docs)
        anchor = category_beta[entry["primary_category"]]
        beta = (n_docs * beta_raw + shrink_k * anchor) / (n_docs + shrink_k)
        rows.append({
            "kind": "tag",
            "tag": entry["tag"],
            "tag_key": key,
            "primary_category": entry["primary_category"],
            "n_docs": n_docs,
            "n_companies": tag_company_counts.get(key, 0),
            "p_composition": p_tags[key],
            "beta_raw": beta_raw,
            "beta": beta,
        })
    for category in sorted(category_beta):
        n_docs = category_doc_counts.get(category, 0)
        beta = category_beta[category]
        rows.append({
            "kind": "category",
            "tag": category,
            "tag_key": category,
            "primary_category": category,
            "n_docs": n_docs,
            "n_companies": category_company_counts.get(category, 0),
            "p_composition": smoothed(n_docs),
            "beta_raw": beta,
            "beta": beta,
        })
    return pd.DataFrame(rows, columns=PRIOR_COLUMNS)


def compute_cooccurrence(
    doc_tags: Mapping[str, Iterable[str]],
    tag_keys: Sequence[str],
) -> Any:
    """按文档级 TAG 集合计算上三角共现表（n_docs + jaccard）。

    ``doc_tags`` 为 函ID → 该函出现的 TAG 归一键集合；``tag_keys`` 限定
    产出矩阵的维（权威目录顺序）。自共现不输出。
    """
    import pandas as pd

    ordered = list(dict.fromkeys(tag_keys))
    doc_sets = [set(tags) for tags in doc_tags.values()]
    doc_count = Counter()
    for tags in doc_sets:
        doc_count.update(tags)
    rows = []
    for i, a in enumerate(ordered):
        for b in ordered[i + 1:]:
            n_ab = sum(1 for tags in doc_sets if a in tags and b in tags)
            n_a, n_b = doc_count[a], doc_count[b]
            union = n_a + n_b - n_ab
            rows.append({
                "tag_a": a,
                "tag_b": b,
                "n_docs_a": n_a,
                "n_docs_b": n_b,
                "n_docs_ab": n_ab,
                "jaccard": (n_ab / union) if union else 0.0,
            })
    return pd.DataFrame(rows, columns=COOCCURRENCE_COLUMNS)


def load_case_library(
    db_path: Path,
    tag_keys: set[str],
) -> dict[str, Any]:
    """读案例库，产出先验/共现计算所需的文档级聚合。

    TAG 命中仅认归一后在目录内的 secondary_type；其余（"其他XX"等）
    只进 primary_type 分类统计。返回 total_docs / 各计数器 / 每函 TAG 集
    / 源库指纹与未匹配类型明细。
    """
    con = sqlite3.connect(db_path)
    try:
        cur = con.cursor()
        doc_rows = cur.execute(
            "SELECT document_id, company_code FROM documents "
            "WHERE status = 'completed'"
        ).fetchall()
        result_rows = cur.execute(
            "SELECT document_id, secondary_type, primary_type FROM results"
        ).fetchall()
        fingerprint = {
            "n_documents": cur.execute(
                "SELECT COUNT(*) FROM documents"
            ).fetchone()[0],
            "n_companies": cur.execute(
                "SELECT COUNT(DISTINCT company_code) FROM documents"
            ).fetchone()[0],
            "max_updated_at": cur.execute(
                "SELECT MAX(updated_at) FROM documents"
            ).fetchone()[0],
            "n_results": cur.execute(
                "SELECT COUNT(*) FROM results"
            ).fetchone()[0],
        }
    finally:
        con.close()

    doc_company = dict(doc_rows)
    valid_docs = set(doc_company)
    tag_docs: dict[str, set[str]] = {}
    doc_tags: dict[str, set[str]] = {}
    category_docs: dict[str, set[str]] = {}
    unmatched_types: Counter = Counter()
    for document_id, secondary_type, primary_type in result_rows:
        if document_id not in valid_docs or not secondary_type:
            continue
        if primary_type:
            category_docs.setdefault(primary_type.strip(), set()).add(document_id)
        key = normalize_tag_name(secondary_type)
        if key in tag_keys:
            tag_docs.setdefault(key, set()).add(document_id)
            doc_tags.setdefault(document_id, set()).add(key)
        else:
            unmatched_types[secondary_type.strip()] += 1

    tag_doc_counts = {key: len(docs) for key, docs in tag_docs.items()}
    tag_company_counts = {
        key: len({doc_company[d] for d in docs})
        for key, docs in tag_docs.items()
    }
    category_doc_counts = {
        category: len(docs) for category, docs in category_docs.items()
    }
    category_company_counts = {
        category: len({doc_company[d] for d in docs})
        for category, docs in category_docs.items()
    }
    return {
        "total_docs": len(valid_docs),
        "tag_doc_counts": tag_doc_counts,
        "tag_company_counts": tag_company_counts,
        "category_doc_counts": category_doc_counts,
        "category_company_counts": category_company_counts,
        # 正排 文函ID → TAG 归一键集合，直接喂 compute_cooccurrence
        "doc_tags": doc_tags,
        "unmatched_types": unmatched_types,
        "fingerprint": fingerprint,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="从案例库聚合风险类型先验权重表（v1 构成比口径）",
    )
    parser.add_argument("--input", type=Path, default=_DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=_DEFAULT_OUTPUT_DIR)
    parser.add_argument("--catalog", type=Path, default=_CATALOG_PATH)
    args = parser.parse_args()

    if not args.input.is_file():
        raise SystemExit(f"案例库不存在：{args.input}")
    catalog_entries = load_catalog_entries(args.catalog)
    tag_keys = {entry["tag_key"] for entry in catalog_entries}

    library = load_case_library(args.input, tag_keys)
    prior = compute_risk_prior(
        catalog_entries,
        library["tag_doc_counts"],
        library["tag_company_counts"],
        library["category_doc_counts"],
        library["category_company_counts"],
        library["total_docs"],
    )
    cooccurrence = compute_cooccurrence(library["doc_tags"], sorted(tag_keys))

    # ---- 目录/库交叉校验 ----
    tag_rows = prior[prior["kind"] == "tag"]
    zero_cover = tag_rows[tag_rows["n_docs"] == 0]["tag"].tolist()
    print(f"案例库：{library['total_docs']} 函 / "
          f"{library['fingerprint']['n_companies']} 公司 / "
          f"{library['fingerprint']['n_results']} 条风险条目")
    print(f"目录 TAG 覆盖：{len(tag_rows) - len(zero_cover)}/{len(tag_rows)}"
          + (f"，零覆盖：{zero_cover}" if zero_cover else ""))
    unmatched = library["unmatched_types"]
    if unmatched:
        detail = "、".join(
            f"{name}×{count}"
            for name, count in unmatched.most_common(20)
        )
        print(f"库内未匹配目录的二级类型（仅入分类锚）：{detail}"
              + (" 等" if len(unmatched) > 20 else ""))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    prior_path = args.output_dir / "risk_prior.csv"
    cooccurrence_path = args.output_dir / "risk_cooccurrence.csv"
    meta_path = args.output_dir / "risk_prior.meta.json"
    prior.to_csv(
        prior_path, index=False, encoding="utf-8-sig", float_format="%.6g",
    )
    cooccurrence.to_csv(
        cooccurrence_path, index=False, encoding="utf-8-sig", float_format="%.6g",
    )

    meta = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source_file": args.input.name,
        "source_fingerprint": library["fingerprint"],
        "output_rows": len(prior),
        "tags": int(len(tag_rows)),
        "categories": int(len(prior[prior["kind"] == "category"])),
        "cooccurrence_pairs": len(cooccurrence),
        "shrink_k": SHRINK_K,
        "smoothing": "jeffreys (n+0.5)/(N+1)",
        "weight_scale": (
            "beta = log(p/p̄)，p̄ 为 54 条 TAG 平滑构成比的几何平均；"
            "Σbeta_raw ≡ 0，负值表示构成比低于平均；绝对量级由融合层 w_a "
            "吸收，仅相对差异有效"
        ),
        "caliber": (
            "v1 构成比口径：P(TAG|被问询)，案例库只含被问询公司，非似然比；"
            "文档级计数（一函多段同 TAG 只计一次）；库内其他XX二级类型不产出行，"
            "只经 primary_type 入分类锚"
        ),
    }
    meta_path.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    top = tag_rows.nlargest(5, "beta")[["tag", "n_docs", "beta"]]
    print(f"已写入：{prior_path}（{len(prior)} 行）")
    print(f"已写入：{cooccurrence_path}（{len(cooccurrence)} 对）")
    print(f"已写入：{meta_path}")
    print("收缩后权重 top5：")
    for _, row in top.iterrows():
        print(f"  {row['tag']}: n_docs={int(row['n_docs'])}, beta={row['beta']:.3f}")


if __name__ == "__main__":
    main()
