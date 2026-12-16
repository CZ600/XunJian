"""风险类型先验权重查表层的验收测试。

对应 .scratch/risk-prior/issues/02-online-lookup-and-fusion.md。
用临时 CSV fixture 验证归一命中、回退语义与错误处理，不依赖真实表。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from xunjianagent.risk_hypothesis.risk_prior import (
    RiskPriorError,
    global_fallback_beta,
    lookup_category_prior,
    lookup_risk_prior,
    normalize_tag_name,
)

_HEADER = (
    "kind,tag,tag_key,primary_category,n_docs,n_companies,"
    "p_composition,beta_raw,beta\n"
)
_ROWS = (
    "tag,毛利率异动,毛利率异动,财务风险,50,30,0.1,0.3,0.8\n"
    "tag,流动性与偿债能力,流动性与偿债能力,财务风险,60,40,0.12,0.4,1.0\n"
    "tag,收入异常,收入异常,财务风险,30,20,0.06,0.1,0.5\n"
    "tag,资产减值计提,资产减值计提,会计合规风险,100,60,0.2,1.0,1.5\n"
    "tag,资金体外循环 / 占用嫌疑,资金体外循环/占用嫌疑,财务舞弊风险,80,40,0.16,0.6,1.2\n"
    "category,财务风险,财务风险,财务风险,300,200,0.6,1.8,1.8\n"
    "category,会计合规风险,会计合规风险,会计合规风险,210,150,0.42,1.5,1.5\n"
    "category,财务舞弊风险,财务舞弊风险,财务舞弊风险,170,120,0.34,1.3,1.3\n"
)


@pytest.fixture()
def prior_csv(tmp_path: Path) -> Path:
    path = tmp_path / "risk_prior.csv"
    path.write_text(_HEADER + _ROWS, encoding="utf-8-sig")
    return path


def test_normalize_is_shared_authority() -> None:
    # 与构建脚本同源：目录斜杠带空格与库内无空格归一为同一键
    assert normalize_tag_name("资金体外循环 / 占用嫌疑") == "资金体外循环/占用嫌疑"


def test_lookup_hits_exact_and_slash_variant(prior_csv: Path) -> None:
    exact = lookup_risk_prior("资产减值计提", csv_path=prior_csv)
    assert exact is not None
    assert exact.kind == "tag"
    assert exact.primary_category == "会计合规风险"
    assert exact.beta == pytest.approx(1.5)
    assert exact.n_docs == 100

    variant = lookup_risk_prior("资金体外循环 / 占用嫌疑", csv_path=prior_csv)
    assert variant is not None
    assert variant.tag_key == "资金体外循环/占用嫌疑"
    assert variant.beta == pytest.approx(1.2)


def test_lookup_miss_returns_none_and_category_lookup(prior_csv: Path) -> None:
    assert lookup_risk_prior("目录外的自由文本类型", csv_path=prior_csv) is None
    assert lookup_risk_prior("", csv_path=prior_csv) is None
    # TAG 行键与分类行键分离：分类名查 TAG 行不命中
    assert lookup_risk_prior("财务风险", csv_path=prior_csv) is None

    category = lookup_category_prior("财务风险", csv_path=prior_csv)
    assert category is not None
    assert category.kind == "category"
    assert category.beta == pytest.approx(1.8)
    assert lookup_category_prior("不存在的分类", csv_path=prior_csv) is None


def test_global_fallback_is_mean_of_tag_betas(prior_csv: Path) -> None:
    expected = (0.8 + 1.0 + 0.5 + 1.5 + 1.2) / 5
    assert global_fallback_beta(csv_path=prior_csv) == pytest.approx(expected)


def test_missing_table_raises(tmp_path: Path) -> None:
    missing = tmp_path / "absent.csv"
    with pytest.raises(RiskPriorError):
        lookup_risk_prior("资产减值计提", csv_path=missing)


def test_blank_table_raises(tmp_path: Path) -> None:
    blank = tmp_path / "blank.csv"
    blank.write_text(_HEADER, encoding="utf-8-sig")
    with pytest.raises(RiskPriorError):
        lookup_risk_prior("资产减值计提", csv_path=blank)
