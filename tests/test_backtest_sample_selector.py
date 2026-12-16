"""回测选样器的确定性测试（不访问网络、不调真实模型）。"""

from __future__ import annotations

import json
from pathlib import Path

from scripts.evolution.samples import (
    TrainSampleRow,
    load_train_samples,
    scan_annual_index_coverage,
    to_secucode,
)
from scripts.evolution.select_samples import (
    build_backtest_pool,
    build_selection_report,
    select_stratified,
)
from datetime import date


def _row(
    code: str,
    *,
    split: str = "Train",
    fy: int = 2021,
    label: int = 1,
    industry: str = "应用软件",
    report_type: str = "年报",
) -> TrainSampleRow:
    return TrainSampleRow(
        code=code,
        secucode=to_secucode(code),
        split=split,
        fy=fy,
        report_type=report_type,
        disclosure_date=date(fy + 1, 4, 30),
        label=label,
        industry=industry,
    )


def test_证券代码补齐后缀() -> None:
    assert to_secucode("4") == "000004.SZ"
    assert to_secucode("600001") == "600001.SH"
    assert to_secucode("830001") == "830001.BJ"


def test_样本表读取与坏行跳过(tmp_path: Path) -> None:
    csv_path = tmp_path / "samples.csv"
    csv_path.write_text(
        "\ufeffcode,split,fy,report_type,t,label,industry\n"
        "4,Train,2021,年报,2022-04-30,1,应用软件\n"
        "600001,Test,2022,年报,2023-04-28,0,酿酒行业\n"
        "bad,Train,notayear,年报,2022-04-30,1,应用软件\n",
        encoding="utf-8",
    )
    rows = load_train_samples(csv_path)
    assert [row.secucode for row in rows] == ["000004.SZ", "600001.SH"]
    assert rows[0].disclosure_date.isoformat() == "2022-04-30"


def test_索引覆盖扫描只认年报索引(tmp_path: Path) -> None:
    toc = tmp_path / "toc_extract"
    toc.mkdir()
    (toc / "000004.SZ_2021_annual_report_cn_1_索引.json").write_text("{}", encoding="utf-8")
    (toc / "000004.SZ_2021_q1_report_cn_2_索引.json").write_text("{}", encoding="utf-8")
    (toc / "000004.SZ_2022_annual_report_cn_3_索引.json").write_text("{}", encoding="utf-8")
    (toc / "not-a-index.txt").write_text("{}", encoding="utf-8")
    coverage = scan_annual_index_coverage(toc)
    assert coverage == {"000004.SZ": {2021, 2022}}


def test_交集为空时正式池为空且输出缺口() -> None:
    # 现状复现：样本全部 Train 年报，但索引只覆盖 Test 公司
    samples = [_row("4"), _row("600001", split="Test", label=0)]
    coverage = {"000038.SZ": {2021}}
    pool, gaps = build_backtest_pool(samples, coverage)
    assert pool == []
    assert len(gaps) == 1
    assert gaps[0]["secucode"] == "000004.SZ"
    assert gaps[0]["label"] == 1

    report = build_selection_report(pool, [], gaps, gap_limit=5)
    assert report["pool_is_empty"] is True
    assert report["index_gaps"]["positives"][0]["fy"] == 2021


def test_池内分层选样_正例优先且行业分散() -> None:
    samples = [
        _row("4", fy=2021, label=1, industry="应用软件"),
        _row("5", fy=2021, label=1, industry="应用软件"),
        _row("6", fy=2022, label=1, industry="房地产"),
        _row("7", fy=2021, label=0, industry="贸易"),
        _row("8", fy=2022, label=0, industry="贸易"),
    ]
    coverage = {row.secucode: {row.fy} for row in samples}
    pool, gaps = build_backtest_pool(samples, coverage)
    assert len(pool) == 5 and gaps == []

    selected = select_stratified(pool, positives=2, negatives=1)
    positive_rows = [row for row in selected if row.label == 1]
    negative_rows = [row for row in selected if row.label == 0]
    assert len(positive_rows) == 2 and len(negative_rows) == 1
    # 2021 两个正例同行业：行业分散贪心会跨年取 2022 的房地产样本
    assert {row.fy for row in positive_rows} == {2021, 2022}
    assert {row.industry for row in positive_rows} == {"应用软件", "房地产"}


def test_选样清单结构可序列化() -> None:
    samples = [_row("4"), _row("7", label=0)]
    coverage = {row.secucode: {row.fy} for row in samples}
    pool, gaps = build_backtest_pool(samples, coverage)
    report = build_selection_report(
        pool,
        select_stratified(pool, positives=1, negatives=1),
        gaps,
        gap_limit=1,
    )
    encoded = json.dumps(report, ensure_ascii=False)
    decoded = json.loads(encoded)
    assert decoded["caliber"]["split"] == "Train"
    assert decoded["caliber"]["report_type"] == "年报"
    assert decoded["pool_size"] == 2
    assert len(decoded["selected"]) == 2
