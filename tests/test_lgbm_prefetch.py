"""风险假设阶段 LightGBM 前置预测观测事件的契约测试。

预测读取特征表 + 加载模型耗时较长，前端运行追踪需要在等待期即时显示
"正在计算"（lgbm_prefetch_started），完成后再收尾（lgbm_prefetch_done）。
"""

from __future__ import annotations

import contextlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from pydantic import SecretStr

from xunjianagent.config import RuntimeConfig
from xunjianagent.risk_hypothesis import LiveRiskHypothesisAgent
from xunjianagent.sources import TocIndexTool
import xunjianagent.tools.inquiry_prediction as inquiry_module


def _config() -> RuntimeConfig:
    return RuntimeConfig(
        base_url="https://model.example/v1",
        api_key=SecretStr("test-only-secret"),
        model_name="test-model",
    )


def _fake_features(tmp_path: Path) -> Path:
    csv = tmp_path / "features.csv"
    csv.write_text(
        "secucode,fy,label,hist_inquiry_count\n000887.SZ,2022,0,3\n",
        encoding="utf-8-sig",
    )
    return csv


def test_lgbm_prefetch_emits_started_before_done(
    monkeypatch,
    tmp_path: Path,
) -> None:
    events: list[Any] = []

    model = SimpleNamespace(
        predict=lambda rows, **kwargs: {
            "ok": True,
            "predictions": [{"prob": 0.0145, "pred": 0, "threshold": 0.5}],
            "top_features": [
                {
                    "rank": 1,
                    "feature": "hist_inquiry_count",
                    "gain": 0.1,
                    "cn_name": "历史被问询总次数",
                },
            ],
        },
    )
    monkeypatch.setattr(inquiry_module, "_load_model", lambda *args, **kwargs: model)
    monkeypatch.setattr(
        inquiry_module,
        "_select_feature_rows",
        lambda *args, **kwargs: [object()],
    )
    monkeypatch.setattr(
        inquiry_module,
        "_annotate_top_features",
        lambda value: value or [],
    )
    monkeypatch.setattr(
        inquiry_module,
        "_silence_lgbm_stdout",
        lambda: contextlib.nullcontext(),
    )

    agent = LiveRiskHypothesisAgent(
        config=_config(),
        toc_index_tool=TocIndexTool([]),
        observe=events.append,
        lgbm_model_dir=Path("fake-model"),
        lgbm_feature_csv_path=_fake_features(tmp_path),
    )
    signal = agent._prefetch_lgbm_signal("000887.SZ")

    assert signal is not None
    assert signal.prob == 0.0145
    started = [e for e in events if e.name == "lgbm_prefetch_started"]
    done = [e for e in events if e.name == "lgbm_prefetch_done"]
    assert len(started) == 1
    assert len(done) == 1
    # 等待期的"开始"观测应先于"完成"观测到达，前端才能即时显示进行中。
    assert "正在计算" in started[0].summary
    assert events.index(started[0]) < events.index(done[0])


def test_lgbm_prefetch_skips_without_config() -> None:
    events: list[Any] = []
    agent = LiveRiskHypothesisAgent(
        config=_config(),
        toc_index_tool=TocIndexTool([]),
        observe=events.append,
        lgbm_model_dir=None,
        lgbm_feature_csv_path=None,
    )
    assert agent._prefetch_lgbm_signal("000887.SZ") is None
    assert any(e.name == "lgbm_prefetch_skip" for e in events)
