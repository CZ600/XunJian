"""全量回测清单生成的确定性测试（临时索引目录，不依赖真实信息库）。"""

from __future__ import annotations

import json
from pathlib import Path

from scripts.evolution.build_full_selection import build_full_selection


def _make_toc_dir(root: Path) -> Path:
    """构造平铺索引目录：三家公司的年报索引（000005 含两个年份）。"""
    toc = root / "toc_extract"
    toc.mkdir()
    names = [
        "000004.SZ_2021_annual_report_cn_1_索引.json",
        "000005.SZ_2021_annual_report_cn_2_索引.json",
        "000005.SZ_2024_annual_report_cn_3_索引.json",
        "000006.SH_2024_annual_report_cn_4_索引.json",
        "000006.SH_2024_risk_warning_cn_5_索引.json",  # 非年报不计入覆盖
        "readme.txt",
    ]
    for name in names:
        (toc / name).write_text("{}", encoding="utf-8")
    return toc


def test_全量清单每公司取最新年报年并join样本表(tmp_path: Path) -> None:
    toc = _make_toc_dir(tmp_path)
    samples_csv = tmp_path / "samples.csv"
    samples_csv.write_text(
        "code,split,fy,report_type,t,label,industry\n"
        "4,Train,2021,年报,2022-04-30,1,综合\n"
        "5,Test,2021,年报,2022-04-30,0,房地产\n",  # 000005 的 2021 行不入选（2024 优先）
        encoding="utf-8-sig",
    )
    letters_csv = tmp_path / "letters.csv"
    letters_csv.write_text(
        "证券代码,公司名,交易所,年份,问询函类型,发函日期,回复日期\n"
        "000004.SZ,国农科技,SZ,2022,年报问询函,2022-05-20,\n",
        encoding="utf-8-sig",
    )

    report = build_full_selection(
        toc_directory=toc,
        samples_csv=samples_csv,
        letters_csv=letters_csv,
    )

    assert report["pool_size"] == 3
    entries = {e["secucode"]: e for e in report["selected"]}
    # 每公司最新年报年；非年报类型与杂项文件不参与
    assert entries["000004.SZ"]["fy"] == 2021
    assert entries["000005.SZ"]["fy"] == 2024
    assert entries["000006.SH"]["fy"] == 2024

    # join 到样本表的行带 label/行业；join 不到的置 null
    assert entries["000004.SZ"]["label"] == 1
    assert entries["000004.SZ"]["industry"] == "综合"
    assert entries["000004.SZ"]["company_name"] == "国农科技"
    assert entries["000005.SZ"]["label"] is None
    assert entries["000006.SH"]["label"] is None
    assert entries["000006.SH"]["code"] == "6"

    # schema 可被 run_backtest.load_selection_entries 消费
    from scripts.evolution.run_backtest import load_selection_entries

    dumped = tmp_path / "selection.json"
    dumped.write_text(
        json.dumps(report, ensure_ascii=False), encoding="utf-8",
    )
    assert load_selection_entries(dumped) == report["selected"]


def test_空索引目录显式报错(tmp_path: Path) -> None:
    import pytest

    with pytest.raises(SystemExit, match="索引目录为空"):
        build_full_selection(
            toc_directory=tmp_path / "missing",
            samples_csv=tmp_path / "samples.csv",
            letters_csv=tmp_path / "letters.csv",
        )
