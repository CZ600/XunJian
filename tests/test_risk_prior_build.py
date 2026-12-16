"""风险类型先验权重表离线聚合的验收测试。

对应 .scratch/risk-prior/issues/01-build-risk-prior.md。
用小 fixture 验证权重公式、平滑中心化、收缩、共现计数与案例库
加载口径（斜杠归一、文档级去重、"其他XX"入分类锚），不依赖真实
案例库的精确值。
"""

from __future__ import annotations

import math
import sqlite3

import pytest

pytest.importorskip("pandas")

from scripts.risk_prior.build_risk_prior import (  # noqa: E402
    compute_cooccurrence,
    compute_risk_prior,
    load_case_library,
    normalize_tag_name,
)

# ---- fixture：3 条 TAG × 2 个分类 ----

_ENTRIES = [
    {"tag": "毛利率异动", "tag_key": "毛利率异动", "primary_category": "财务风险"},
    {
        "tag": "资金体外循环 / 占用嫌疑",
        "tag_key": "资金体外循环/占用嫌疑",
        "primary_category": "财务舞弊风险",
    },
    {"tag": "披露不准确", "tag_key": "披露不准确", "primary_category": "信息披露风险"},
]

_TAG_DOCS = {"毛利率异动": 80, "资金体外循环/占用嫌疑": 20}
_TAG_COS = {"毛利率异动": 50, "资金体外循环/占用嫌疑": 15}
_CAT_DOCS = {"财务风险": 100, "财务舞弊风险": 30, "信息披露风险": 10}
_CAT_COS = {"财务风险": 70, "财务舞弊风险": 25, "信息披露风险": 8}
_N = 200
_DENOM = _N + 1  # Jeffreys: (n+0.5)/(N+1)


def _prior():
    return compute_risk_prior(_ENTRIES, _TAG_DOCS, _TAG_COS, _CAT_DOCS, _CAT_COS, _N)


def test_normalize_merges_slash_variants() -> None:
    assert (
        normalize_tag_name("资金体外循环 / 占用嫌疑")
        == normalize_tag_name("资金体外循环/占用嫌疑")
        == "资金体外循环/占用嫌疑"
    )
    assert normalize_tag_name("  应收账款 / 预付  异常 ") == "应收账款/预付 异常"


def test_prior_rows_cover_catalog_and_categories() -> None:
    prior = _prior()
    tags = prior[prior["kind"] == "tag"]
    cats = prior[prior["kind"] == "category"]
    assert len(tags) == 3
    assert len(cats) == 3
    # 行内 tag 列保留目录原名（带空格斜杠），tag_key 为归一键
    row = tags[tags["tag"] == "资金体外循环 / 占用嫌疑"].iloc[0]
    assert row["tag_key"] == "资金体外循环/占用嫌疑"
    # 零覆盖 TAG 也产出行（不缺失）
    assert tags[tags["tag"] == "披露不准确"].iloc[0]["n_docs"] == 0


def test_smoothing_and_geometric_mean_centering() -> None:
    prior = _prior()
    tags = prior[prior["kind"] == "tag"]
    # Jeffreys 平滑：p = (n+0.5)/(N+1)
    assert tags[tags["tag_key"] == "毛利率异动"].iloc[0]["p_composition"] == pytest.approx(
        80.5 / _DENOM,
    )
    # 几何平均中心化：全部目录 TAG 的 beta_raw 之和恒为 0（含零覆盖 TAG）
    assert sum(tags["beta_raw"]) == pytest.approx(0.0, abs=1e-12)


def test_shrinkage_formula_matches_hand_computation() -> None:
    prior = _prior()
    tags = prior[prior["kind"] == "tag"]
    p = {80: 80.5 / _DENOM, 20: 20.5 / _DENOM, 0: 0.5 / _DENOM}
    p_bar = math.exp(sum(math.log(v) for v in p.values()) / 3)

    beta_c_financial = math.log((100.5 / _DENOM) / p_bar)
    beta_c_fraud = math.log((30.5 / _DENOM) / p_bar)

    row_gm = tags[tags["tag_key"] == "毛利率异动"].iloc[0]
    beta_raw_gm = math.log((80.5 / _DENOM) / p_bar)
    assert row_gm["beta_raw"] == pytest.approx(beta_raw_gm)
    # beta = (n·beta_raw + K·beta_c)/(n+K)，K=50
    assert row_gm["beta"] == pytest.approx(
        (80 * beta_raw_gm + 50 * beta_c_financial) / 130,
    )

    # 稀疏 TAG（n=20）被更强拉向分类锚
    row_fund = tags[tags["tag_key"] == "资金体外循环/占用嫌疑"].iloc[0]
    beta_raw_fund = math.log((20.5 / _DENOM) / p_bar)
    assert row_fund["beta"] == pytest.approx(
        (20 * beta_raw_fund + 50 * beta_c_fraud) / 70,
    )

    # 零覆盖 TAG 完全取分类锚（n=0 时收缩公式退化为 beta_c）
    row_disc = tags[tags["tag_key"] == "披露不准确"].iloc[0]
    beta_c_disc = math.log((10.5 / _DENOM) / p_bar)
    assert row_disc["beta"] == pytest.approx(beta_c_disc)


def test_category_rows_unshrunk_and_carry_company_counts() -> None:
    prior = _prior()
    cats = prior[prior["kind"] == "category"]
    row = cats[cats["tag"] == "财务风险"].iloc[0]
    assert row["n_docs"] == 100
    assert row["n_companies"] == 70
    # 分类行不做收缩
    assert row["beta_raw"] == row["beta"]


def test_empty_library_rejected() -> None:
    with pytest.raises(ValueError):
        compute_risk_prior(_ENTRIES, {}, {}, {}, {}, 0)


def test_cooccurrence_upper_triangle_and_jaccard() -> None:
    doc_tags = {
        "d1": {"毛利率异动", "资金体外循环/占用嫌疑"},
        "d2": {"毛利率异动"},
        "d3": {"毛利率异动", "披露不准确"},
    }
    co = compute_cooccurrence(doc_tags, ["毛利率异动", "资金体外循环/占用嫌疑", "披露不准确"])
    # 3 个 TAG → 3 对，无自共现、无重复对
    assert len(co) == 3
    pair = co[
        (co["tag_a"] == "毛利率异动")
        & (co["tag_b"] == "资金体外循环/占用嫌疑")
    ].iloc[0]
    assert pair["n_docs_a"] == 3
    assert pair["n_docs_b"] == 1
    assert pair["n_docs_ab"] == 1
    assert pair["jaccard"] == pytest.approx(1 / 3)
    zero = co[
        (co["tag_a"] == "资金体外循环/占用嫌疑") & (co["tag_b"] == "披露不准确")
    ].iloc[0]
    assert zero["n_docs_ab"] == 0
    assert zero["jaccard"] == 0.0


def _make_library_db(tmp_path):
    db = tmp_path / "cases.sqlite3"
    con = sqlite3.connect(db)
    con.executescript(
        """
        CREATE TABLE documents (
            document_id TEXT, company_code TEXT, letter_year INTEGER,
            letter_type TEXT, title TEXT, status TEXT, attempts INTEGER,
            last_error TEXT, updated_at TEXT
        );
        CREATE TABLE results (
            document_id TEXT, row_index INTEGER, company_code TEXT,
            letter_year INTEGER, letter_type TEXT, primary_type TEXT,
            secondary_type TEXT, performance TEXT, original_text TEXT,
            source_pages TEXT
        );
        INSERT INTO documents VALUES
            ('d1', '000001.SZ', 2023, '年报问询函', 't1', 'completed', 1, NULL, '2026-08-15T01:00:00'),
            ('d2', '000002.SZ', 2023, '关注函', 't2', 'completed', 1, NULL, '2026-08-15T02:00:00'),
            ('d3', '000003.SZ', 2023, '关注函', 't3', 'failed', 2, 'err', '2026-08-15T03:00:00');
        INSERT INTO results (document_id, secondary_type, primary_type) VALUES
            ('d1', '资金体外循环 / 占用嫌疑', '财务舞弊风险'),
            ('d1', '其他财务风险', '财务风险'),
            ('d2', '毛利率异动', '财务风险'),
            ('d2', '毛利率异动', '财务风险'),
            ('d3', '毛利率异动', '财务风险');
        """
    )
    con.commit()
    con.close()
    return db


def test_load_case_library_calibers(tmp_path) -> None:
    db = _make_library_db(tmp_path)
    library = load_case_library(
        db, {"毛利率异动", "资金体外循环/占用嫌疑"},
    )
    # 非完成态文档不计入总数与任何统计
    assert library["total_docs"] == 2
    # 斜杠空格变体归一后命中目录；同函同 TAG 多段只计一次
    assert library["tag_doc_counts"] == {
        "毛利率异动": 1,
        "资金体外循环/占用嫌疑": 1,
    }
    assert library["tag_company_counts"] == {
        "毛利率异动": 1,
        "资金体外循环/占用嫌疑": 1,
    }
    # "其他XX"不入 TAG 行，但经 primary_type 入分类锚
    assert dict(library["unmatched_types"]) == {"其他财务风险": 1}
    assert library["category_doc_counts"]["财务风险"] == 2
    assert library["category_doc_counts"]["财务舞弊风险"] == 1
    # 源库指纹字段齐全
    assert library["fingerprint"]["n_documents"] == 3
    assert library["fingerprint"]["max_updated_at"] == "2026-08-15T03:00:00"


def test_library_doc_tags_feed_cooccurrence(tmp_path) -> None:
    """装配层防回归：库加载的 doc_tags（正排）可直接喂共现计算非零。"""
    db = _make_library_db(tmp_path)
    library = load_case_library(
        db, {"毛利率异动", "资金体外循环/占用嫌疑"},
    )
    assert library["doc_tags"] == {
        "d1": {"资金体外循环/占用嫌疑"},
        "d2": {"毛利率异动"},
    }
    co = compute_cooccurrence(
        library["doc_tags"],
        ["毛利率异动", "资金体外循环/占用嫌疑"],
    )
    assert co.iloc[0]["n_docs_a"] == 1
    assert co.iloc[0]["n_docs_b"] == 1
    assert co.iloc[0]["n_docs_ab"] == 0
