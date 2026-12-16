"""问询概率预测工具的离线单测。

使用 LightGBM 自带的 train_samples_v6_clean.csv 与真实 ModelV8（无需 LLM 端点），
验证工具封装的结构化返回、错误处理与单例幂等性。

注：这些测试依赖 lightgbm/scikit-learn/pandas，未安装时整体跳过。
FunctionTool.__call__ 在 AgentScope 中是协程，故用 asyncio.run 驱动。
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from agentscope.message import ToolResultState

pytest.importorskip("lightgbm")
pytest.importorskip("pandas")

from xunjianagent.tools.inquiry_prediction import (  # noqa: E402
    _load_model,
    _model_cache,
    build_inquiry_prediction_tools,
)
from xunjianagent.tools.context import tool_context  # noqa: E402
from xunjianagent.workflow import QuantitativeAssessmentView  # noqa: E402

_LGBM_DIR = (
    Path(__file__).resolve().parents[1]
    / "xunjianagent"
    / "LightGBM"
)
_FEATURE_CSV = _LGBM_DIR / "data" / "train_samples_v6_clean.csv"
_MODEL_DIR = _LGBM_DIR

# 静态夹具目标公司，且确认存在于特征表中、含年报样本。
_COMPANY_CODE = "000038"


pytestmark = pytest.mark.skipif(
    not (_MODEL_DIR / "models" / "meta.json").is_file()
    or not _FEATURE_CSV.is_file(),
    reason="未找到 LightGBM 模型目录或特征 CSV，跳过预测工具测试",
)


def _payload(chunk) -> dict:
    """从 ToolChunk 中解析出 JSON dict。"""
    return json.loads(chunk.content[0].text)


def _call(tool, **kwargs) -> dict:
    """驱动 async FunctionTool 调用并解析返回 payload。"""
    chunk = asyncio.run(tool(**kwargs))
    return _payload(chunk)


def test_build_tools_returns_two_tools_when_configured() -> None:
    """配置路径时返回两个工具；未配置时返回空列表。"""
    tools = build_inquiry_prediction_tools(
        model_dir=_MODEL_DIR,
        feature_csv_path=_FEATURE_CSV,
    )
    assert len(tools) == 2
    assert [tool.name for tool in tools] == ["predict", "contribution"]

    none_tools = build_inquiry_prediction_tools()
    assert none_tools == []


def test_predict_persists_quantitative_assessment_from_risk_context() -> None:
    """预测成功后保存任务级量化评估，供后续报告阶段只读消费。"""
    saved: list[tuple[str, QuantitativeAssessmentView]] = []
    tools = build_inquiry_prediction_tools(
        model_dir=_MODEL_DIR,
        feature_csv_path=_FEATURE_CSV,
    )

    with tool_context(
        task=type(
            "Task",
            (),
            {
                "task_id": "TASK-LGBM-001",
                "company_code": _COMPANY_CODE,
                "benchmark_report_type": "年报",
                "benchmark_year": 2022,
            },
        )(),
        observe=lambda *_args: None,
        save_quantitative_assessment=lambda task_id, assessment: saved.append(
            (task_id, assessment),
        ),
    ):
        payload = _call(
            tools[0],
            company_code=_COMPANY_CODE,
            report_type="年报",
            top_n=5,
        )

    assert payload["ok"] is True
    assert len(saved) == 1
    task_id, assessment = saved[0]
    assert task_id == "TASK-LGBM-001"
    assert assessment.report_type == "年报"
    assert assessment.probability == payload["predictions"][0]["prob"]
    assert assessment.threshold == payload["predictions"][0]["threshold"]
    assert assessment.prediction == payload["predictions"][0]["pred"]
    assert len(assessment.top_features) == 5
    # 量化评估记录实际取用的披露日（基准报告期对齐）
    assert assessment.benchmark_date == "2022-04-30"


def test_predict_returns_structured_probability_and_contribution() -> None:
    """对真实公司预测，返回合法概率、二分类与 top 特征贡献度。"""
    tools = build_inquiry_prediction_tools(
        model_dir=_MODEL_DIR,
        feature_csv_path=_FEATURE_CSV,
    )

    payload = _call(
        tools[0],
        company_code=_COMPANY_CODE,
        report_type="年报",
        top_n=5,
    )

    assert payload["ok"] is True
    assert payload["n"] == 1
    pred = payload["predictions"][0]
    assert 0.0 <= pred["prob"] <= 1.0
    assert pred["pred"] in {0, 1}
    assert "threshold" in pred
    assert len(payload["top_features"]) == 5
    assert "feature" in payload["top_features"][0]
    # 术语表注入：每个 top 特征都带中文术语与含义
    for item in payload["top_features"]:
        assert "cn_name" in item
        assert "meaning" in item
        assert item["cn_name"], f"特征 {item['feature']} 缺少中文术语"


def test_predict_unknown_company_returns_structured_error_without_raising() -> None:
    """不存在的公司返回 ok=False 结构化错误，不抛异常打断 Agent。"""
    tools = build_inquiry_prediction_tools(
        model_dir=_MODEL_DIR,
        feature_csv_path=_FEATURE_CSV,
    )

    payload = _call(
        tools[0],
        company_code="999999",
        report_type="年报",
        top_n=5,
    )

    assert payload["ok"] is False
    assert payload["errors"]
    assert payload["errors"][0]["type"] == "company_not_found"


def test_predict_unknown_company_uses_formal_error_state() -> None:
    tools = build_inquiry_prediction_tools(
        model_dir=_MODEL_DIR,
        feature_csv_path=_FEATURE_CSV,
    )

    chunk = asyncio.run(
        tools[0](
            company_code="999999",
            report_type="年报",
            top_n=5,
        ),
    )

    assert chunk.state is ToolResultState.ERROR


def test_predict_normalizes_exchange_suffix_in_company_code() -> None:
    """公司代码带交易所后缀（000038.SZ）应归一化为纯数字后匹配 CSV。"""
    tools = build_inquiry_prediction_tools(
        model_dir=_MODEL_DIR,
        feature_csv_path=_FEATURE_CSV,
    )

    payload = _call(
        tools[0],
        company_code="000038.SZ",
        report_type="年报",
        top_n=3,
    )

    assert payload["ok"] is True
    assert payload["n"] == 1


def test_predict_uses_task_benchmark_report_period() -> None:
    """任务固化基准报告期后，按（公司、报告类型、披露年）精确取行。

    基准为（一季报，2022 披露年）时即使 Agent 参数用默认年报，也应落到
    000038 的 2022 一季报样本（t=2022-04-30），而非最新披露日行。
    """
    tools = build_inquiry_prediction_tools(
        model_dir=_MODEL_DIR,
        feature_csv_path=_FEATURE_CSV,
    )

    with tool_context(
        task=type(
            "Task",
            (),
            {
                "task_id": "TASK-LGBM-002",
                "company_code": _COMPANY_CODE,
                "benchmark_report_type": "一季报",
                "benchmark_year": 2022,
            },
        )(),
        observe=lambda *_args: None,
    ):
        payload = _call(tools[0], company_code=_COMPANY_CODE, top_n=3)

    assert payload["ok"] is True
    pred = payload["predictions"][0]
    assert pred["report_type"] == "一季报"
    assert str(pred["t"]).startswith("2022-04-30")


def test_predict_task_without_benchmark_returns_structured_error() -> None:
    """任务存在但未固化基准披露年时返回结构化错误，不回退取最新行。

    这是防回归护栏：若工具重新取"最新披露日"样本，语义研判（历史报告）
    与量化预测（最新样本）会再次错位。
    """
    tools = build_inquiry_prediction_tools(
        model_dir=_MODEL_DIR,
        feature_csv_path=_FEATURE_CSV,
    )

    with tool_context(
        task=type(
            "Task",
            (),
            {
                "task_id": "TASK-LGBM-003",
                "company_code": _COMPANY_CODE,
                "benchmark_report_type": "年报",
                "benchmark_year": None,
            },
        )(),
        observe=lambda *_args: None,
    ):
        payload = _call(tools[0], company_code=_COMPANY_CODE, top_n=3)

    assert payload["ok"] is False
    assert payload["errors"][0]["type"] == "benchmark_not_configured"


def test_predict_benchmark_year_without_matching_sample_returns_not_found() -> None:
    """基准披露年无匹配样本（如数据缺失的未来报告）时提示错误，不静默取最新行。"""
    tools = build_inquiry_prediction_tools(
        model_dir=_MODEL_DIR,
        feature_csv_path=_FEATURE_CSV,
    )

    with tool_context(
        task=type(
            "Task",
            (),
            {
                "task_id": "TASK-LGBM-004",
                "company_code": _COMPANY_CODE,
                "benchmark_report_type": "年报",
                "benchmark_year": 2000,
            },
        )(),
        observe=lambda *_args: None,
    ):
        payload = _call(tools[0], company_code=_COMPANY_CODE, top_n=3)

    assert payload["ok"] is False
    assert payload["errors"][0]["type"] == "company_not_found"
    assert "披露年 2000" in payload["errors"][0]["msg"]


def test_get_feature_contribution_returns_ranked_features() -> None:
    """全局特征贡献度返回有序排名（不需公司样本）。"""
    tools = build_inquiry_prediction_tools(
        model_dir=_MODEL_DIR,
        feature_csv_path=_FEATURE_CSV,
    )

    payload = _call(tools[1], top_n=10)

    assert payload["ok"] is True
    assert len(payload["summary"]) == 10
    assert "feature" in payload["summary"][0]
    assert "gain" in payload["summary"][0]
    # 贡献度榜单同样注入中文术语
    for item in payload["summary"]:
        assert "cn_name" in item
        assert "meaning" in item


def test_model_instance_cached_across_calls() -> None:
    """两次预测复用同一 ModelV8 单例（缓存键命中，不重复加载）。"""
    # 先确保该键已在缓存中（前面的用例已触发加载）
    _load_model(_MODEL_DIR, _FEATURE_CSV)
    after_first_load = len(_model_cache)

    tools = build_inquiry_prediction_tools(
        model_dir=_MODEL_DIR,
        feature_csv_path=_FEATURE_CSV,
    )
    first = _call(tools[0], company_code=_COMPANY_CODE, report_type="年报", top_n=3)
    second = _call(tools[0], company_code=_COMPANY_CODE, report_type="年报", top_n=3)
    cache_after_calls = len(_model_cache)

    # 两次调用共用同一缓存实例，不新增缓存键
    assert cache_after_calls == after_first_load
    assert first["ok"] is True
    assert second["ok"] is True


def test_feature_glossary_covers_all_model_features() -> None:
    """术语表应覆盖模型的全部 89 维特征，确保报告不出现未翻译的裸英文。

    这是一道防回退护栏：若未来模型重训新增特征，此处会失败，提醒同步补术语表。
    """
    import json

    from xunjianagent.tools.inquiry_prediction import _FEATURE_GLOSSARY

    meta = json.loads((_MODEL_DIR / "models" / "meta.json").read_text(encoding="utf-8"))
    feat_list = meta["feature_list"]
    uncovered = [f for f in feat_list if f not in _FEATURE_GLOSSARY]
    assert not uncovered, f"术语表未覆盖以下模型特征: {uncovered}"
