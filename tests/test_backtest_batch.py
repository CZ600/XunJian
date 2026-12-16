"""回测选样清单分片过滤的确定性测试（不调真实模型）。"""

from __future__ import annotations

from scripts.evolution.run_backtest import shard_selection


def test_分片过滤() -> None:
    selection = [
        {"secucode": f"00000{code}.SZ", "fy": 2021, "label": 0}
        for code in (4, 5, 6, 7, 8, 9)
    ]
    # 公司去重排序后取模：000004/000006/000008 → 片 0，其余 → 片 1
    lane0 = shard_selection(selection, 0, 2)
    lane1 = shard_selection(selection, 1, 2)
    assert [e["secucode"] for e in lane0] == [
        "000004.SZ", "000006.SZ", "000008.SZ",
    ]
    assert [e["secucode"] for e in lane1] == [
        "000005.SZ", "000007.SZ", "000009.SZ",
    ]
    # 两片并集为全量、交集为空
    assert {e["secucode"] for e in lane0} | {e["secucode"] for e in lane1} == {
        e["secucode"] for e in selection
    }
    assert not ({e["secucode"] for e in lane0} & {e["secucode"] for e in lane1})
