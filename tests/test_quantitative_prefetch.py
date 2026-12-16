"""风险验证阶段量化评估前置确定性调用的单元测试。

量化评估是报告阶段定量一致性说明的必达输入；落库不应依赖 Agent
是否自主调用 predict 工具（曾因此出现报告声明"本轮未提供量化评估"）。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import SecretStr

from xunjianagent.config import RuntimeConfig
from xunjianagent.risk_verification import LiveRiskVerificationAgent
from xunjianagent.tools.inquiry_prediction import (
    build_quantitative_assessment_view,
)
from xunjianagent.workflow import (
    AssessmentTaskView,
    ExecutionCondition,
    HypothesisStatus,
    QuantitativeAssessmentView,
    RiskHypothesisView,
    WorkflowPhase,
)
import xunjianagent.risk_verification.agent as verification_agent_module


def _task(benchmark_year: int | None = 2022) -> AssessmentTaskView:
    return AssessmentTaskView(
        task_id="TASK-T",
        company_code="000036.SZ",
        company_name="华联控股股份有限公司",
        workflow_phase=WorkflowPhase.RISK_VERIFICATION,
        execution_condition=ExecutionCondition.READY,
        revision=1,
        archived_at=None,
        risk_hypotheses=(
            RiskHypothesisView(
                hypothesis_id="HYP-1",
                description="需核查收入确认方向",
                status=HypothesisStatus.PENDING,
                risk_type="收入异常",
                reason="宏观阅读触发。",
            ),
        ),
        risk_points=(),
        audit_records=(),
        report_path=None,
        benchmark_year=benchmark_year,
    )


def _agent(
    *,
    saved: list[tuple[str, QuantitativeAssessmentView]],
    events: list[Any],
    committer: Any = None,
    with_lgbm: bool = True,
) -> LiveRiskVerificationAgent:
    return LiveRiskVerificationAgent(
        config=RuntimeConfig(
            base_url="https://model.example/v1",
            api_key=SecretStr("test-only-secret"),
            model_name="test-model",
        ),
        observe=events.append,
        lgbm_model_dir=Path("fake-model-dir") if with_lgbm else None,
        lgbm_feature_csv_path=(
            Path("fake-features.csv") if with_lgbm else None
        ),
        save_quantitative_assessment=(
            committer
            if committer is not None
            else lambda task_id, assessment: saved.append(
                (task_id, assessment),
            )
        ),
    )


_SUCCESS_RESULT: dict[str, Any] = {
    "ok": True,
    "predictions": [
        {"prob": 0.4231, "threshold": 0.5, "pred": 0, "t": "2022-04-30"},
    ],
    "top_features": [
        {
            "rank": 1,
            "feature": "hist_inquiry_count",
            "gain": 0.21,
            "split": 12.0,
            "cn_name": "历史被问询总次数",
            "meaning": "公司历史上累计被监管问询的次数。",
        },
        {
            "rank": 2,
            "feature": "debt_to_assets_ratio",
            "gain": 0.13,
            "split": 40.0,
            "cn_name": "资产负债率",
            "meaning": "总负债 / 总资产。",
        },
    ],
}


def test_prefetch_saves_assessment_aligned_to_benchmark(
    monkeypatch,
) -> None:
    saved: list[tuple[str, QuantitativeAssessmentView]] = []
    events: list[Any] = []
    calls: list[dict[str, Any]] = []

    def fake_prediction(company_code: str, **kwargs: Any) -> dict[str, Any]:
        calls.append({"company_code": company_code, **kwargs})
        return _SUCCESS_RESULT

    monkeypatch.setattr(
        verification_agent_module,
        "run_quantitative_prediction",
        fake_prediction,
    )

    agent = _agent(saved=saved, events=events)
    agent._prefetch_quantitative_assessment(_task())

    assert len(saved) == 1
    task_id, assessment = saved[0]
    assert task_id == "TASK-T"
    assert assessment.report_type == "年报"
    assert assessment.probability == 0.4231
    assert assessment.prediction == 0
    assert assessment.benchmark_date == "2022-04-30"
    assert [f.cn_name for f in assessment.top_features] == [
        "历史被问询总次数",
        "资产负债率",
    ]
    # 预测按任务基准报告期对齐
    assert calls == [{
        "company_code": "000036.SZ",
        "model_dir": Path("fake-model-dir"),
        "feature_csv_path": Path("fake-features.csv"),
        "report_type": "年报",
        "disclosure_year": 2022,
    }]
    done = [e for e in events if e.name == "quantitative_prefetch_done"]
    assert len(done) == 1
    assert done[0].details["probability"] == 0.4231
    # 预测耗时较长，应先发"开始"观测事件，让前端运行追踪能即时显示在进行中。
    started = [e for e in events if e.name == "quantitative_prefetch_started"]
    assert len(started) == 1
    assert "正在计算" in started[0].summary
    assert started[0].details["report_type"] == "年报"
    # started 在 events 中先于 done（先发开始观测，再跑耗时的预测）。
    assert events.index(started[0]) < events.index(done[0])


def test_prefetch_degrades_without_lgbm_config() -> None:
    saved: list[tuple[str, QuantitativeAssessmentView]] = []
    events: list[Any] = []
    agent = _agent(saved=saved, events=events, with_lgbm=False)
    agent._prefetch_quantitative_assessment(_task())
    assert saved == []
    assert any(e.name == "quantitative_prefetch_skip" for e in events)


def test_prefetch_skips_when_benchmark_unset() -> None:
    saved: list[tuple[str, QuantitativeAssessmentView]] = []
    events: list[Any] = []
    agent = _agent(saved=saved, events=events)
    agent._prefetch_quantitative_assessment(_task(benchmark_year=None))
    assert saved == []
    skip = [e for e in events if e.name == "quantitative_prefetch_skip"]
    assert len(skip) == 1
    assert "基准报告期" in skip[0].summary


def test_prefetch_no_data_degrades_without_saving(monkeypatch) -> None:
    saved: list[tuple[str, QuantitativeAssessmentView]] = []
    events: list[Any] = []
    monkeypatch.setattr(
        verification_agent_module,
        "run_quantitative_prediction",
        lambda *args, **kwargs: {
            "ok": False,
            "errors": [{
                "type": "company_not_found",
                "msg": "特征表中未找到公司。",
            }],
        },
    )
    agent = _agent(saved=saved, events=events)
    agent._prefetch_quantitative_assessment(_task())
    assert saved == []
    assert any(e.name == "quantitative_prefetch_no_data" for e in events)


def test_prefetch_save_failure_does_not_block(monkeypatch) -> None:
    saved: list[tuple[str, QuantitativeAssessmentView]] = []
    events: list[Any] = []

    def broken_committer(
        task_id: str,
        assessment: QuantitativeAssessmentView,
    ) -> None:
        raise RuntimeError("状态库暂时不可写")

    monkeypatch.setattr(
        verification_agent_module,
        "run_quantitative_prediction",
        lambda *args, **kwargs: _SUCCESS_RESULT,
    )
    agent = _agent(
        saved=saved,
        events=events,
        committer=broken_committer,
    )
    # 落库失败只降级为观测事件，不向上抛异常阻塞验证阶段
    agent._prefetch_quantitative_assessment(_task())
    assert saved == []
    assert any(e.name == "quantitative_prefetch_save_failed" for e in events)


def test_build_view_returns_none_without_predictions() -> None:
    assert build_quantitative_assessment_view(
        "年报", {"ok": True, "predictions": []},
    ) is None
    assert build_quantitative_assessment_view(
        "年报", {"ok": False},
    ) is None
    view = build_quantitative_assessment_view("一季报", _SUCCESS_RESULT)
    assert view is not None
    assert view.report_type == "一季报"
