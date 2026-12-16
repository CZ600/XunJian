"""问询概率预测工具 —— 将 LightGBM ModelV8 封装为 Agent 可调用的工具。

设计要点（模型说明见 ``xunjianagent/LightGBM/README.md``）：

- **渐进式增强**：模型/特征未配置时工具不挂载，Agent 仍可凭 LLM 推理完成研判。
- **结构化返回**：依赖 ``ModelV8.predict()/top_features()`` 返回的可 ``json.dumps`` 的 dict
  （含 ``ok`` 字段），失败时返回结构化错误并使用正式 ``ERROR`` 状态。
- **只读工具**：不触碰工作流业务状态，仅供 Agent 研判参考。
- **特征来源解耦**：89 维特征来自 LightGBM 自带的 ``train_samples_v6_clean.csv``
  （标签可信版样本表，schema 同 ``ModelV8`` 原生输入），与公司材料工具（公告原文
  片段）解耦 —— 后者无法实时构造结构化财务/事件特征，故不引入特征桥接层。
"""

from __future__ import annotations

import json
import os
import threading
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from typing import Any, Iterator

from agentscope.message import TextBlock, ToolResultState
from agentscope.tool import FunctionTool, ToolChunk

from xunjianagent.tools.context import current_context
from xunjianagent.workflow import (
    QuantitativeAssessmentView,
    QuantitativeFeatureContributionView,
)

# ModelV8 需按文件路径加载（与其兄弟模块保持一致，见 LightGBM/code/predict.py），
# 故惰性导入并缓存到模块级单例，避免 Agent 多轮调用重复加载 3 个 booster。
_model_lock = threading.Lock()
_model_cache: dict[tuple[str, str], Any] = {}


@contextmanager
def _silence_lgbm_stdout() -> Iterator[None]:
    """临时吞掉 LightGBM 上游特征工程模块的硬编码 print 输出。

    LightGBM 的 baseline_lgbm / v8b / v8d / v9b 等模块用大量 ``print`` 打印特征工程
    调试信息（如 "[特征工程] target encoding..."、"最终特征数"、"⚠️ v8d: 披露宽表不存在"
    等），这些是给离线训练/独立脚本看的人类调试日志，与 Agent 运行无关，却会污染
    Agent 流程的控制台输出，看起来像系统报错。此处仅在 Agent 调用预测时静默这些输出，
    不改 LightGBM 任何一行代码，也不影响 CLI 训练脚本（python predict.py）的人类用法。

    注意：仅屏蔽 stdout 的 print，不屏蔽 stderr；模型真正的异常仍会经结构化 dict 返回。
    """
    with redirect_stdout(open(os.devnull, "w", encoding="utf-8")):
        yield





def _load_model(model_dir: str | Path, feature_csv_path: str | Path) -> Any:
    """惰性加载 ModelV8 实例并缓存；同一 (model_dir, feature_csv) 仅实例化一次。

    ModelV8 自身在首次 ``predict``/``top_features`` 时才加载 3 个 booster（约 2-3 秒），
    这里只保证 wrapper 实例的唯一性。
    """
    key = (str(model_dir), str(feature_csv_path))
    cached = _model_cache.get(key)
    if cached is not None:
        return cached
    with _model_lock:
        cached = _model_cache.get(key)
        if cached is not None:
            return cached
        import importlib.util

        api_path = os.path.join(str(model_dir), "code", "agent_api.py")
        spec = importlib.util.spec_from_file_location("xunjian_lgbm_agent_api", api_path)
        api = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(api)
        model = api.ModelV8(str(model_dir), verbose=False)
        _model_cache[key] = model
        return model


def _to_json_chunk(
    payload: dict[str, Any],
    *,
    state: ToolResultState = ToolResultState.SUCCESS,
) -> ToolChunk:
    """把结构化 dict 包成 ToolChunk，并由调用方明确给出正式状态。"""
    return ToolChunk(
        content=[TextBlock(text=json.dumps(payload, ensure_ascii=False))],
        state=state,
    )


# 模型 89 维特征的权威中文术语表（含义依据 LightGBM/code 各特征工程模块的注释与计算逻辑）。
# 用于把模型内部英文特征名翻译成报告读者能理解的中文术语，避免 LLM 自由翻译导致臆造。
# 未收录的特征回退为“（模型内部特征）”标注，绝不臆造含义。
_FEATURE_GLOSSARY: dict[str, tuple[str, str]] = {
    # —— 问询记忆特征（baseline_lgbm.py / v8b_filled_events.py）——
    "days_since_last_inq": ("距上次被问询天数", "距离公司最近一次被监管问询的天数；越小表示近期刚被问询过。"),
    "hist_inquiry_count": ("历史被问询总次数", "公司历史上累计被监管问询的次数；越多表示问询前科越多。"),
    "hist_type_annual": ("历史年报问询次数", "历史问询中针对年报类型的次数。"),
    "hist_type_attention": ("历史关注类问询次数", "历史问询中关注类函件的次数。"),
    "hist_recency_weighted": ("近期问询加权强度", "对历史问询按时间衰减加权（近期权重高），综合反映近期被问询的强度。"),
    "hist_cnt_bucket_te": ("历史问询次数分桶编码", "把历史问询次数分桶后做目标编码，反映该问询次数区间的历史被问询率。"),
    "days_bucket_te": ("距上次问询分桶编码", "把距上次问询天数分桶后做目标编码，捕捉非线性影响。"),
    "is_first_inquiry": ("是否首次被问询", "公司历史上从未被问询则为 1；首次被问询群体风险特征不同。"),
    "ind_inq_30d": ("同行业近30天问询公司数", "同行业近 30 天被问询的公司数量，反映监管潮效应。"),
    "ind_inq_90d": ("同行业近90天问询公司数", "同行业近 90 天被问询的公司数量，反映监管潮效应。"),
    "ind_inq_180d": ("同行业近180天问询公司数", "同行业近 180 天被问询的公司数量，反映监管潮效应。"),
    # —— 基础财务/市场特征 ——
    "debt_to_assets_ratio": ("资产负债率", "总负债 / 总资产，衡量财务杠杆与偿债压力。"),
    "market_cap": ("总市值", "公司股票总市值。"),
    "net_profit": ("净利润", "归属母公司股东的净利润。"),
    "net_profit_qoq": ("净利润环比", "净利润环比变化率。"),
    "net_profit_yoy": ("净利润同比", "净利润同比变化率。"),
    "net_profit_yoy_growth": ("净利润同比加速度", "净利润同比增速的变化，反映盈利动量。"),
    "operating_cash_flow": ("经营活动现金流量净额", "经营活动产生的现金流量净额。"),
    "operating_cash_flow_yoy": ("经营现金流同比", "经营活动现金流量净额的同比变化率。"),
    "pb_ratio": ("市净率", "股价 / 每股净资产。"),
    "pe_ratio": ("市盈率", "股价 / 每股收益。"),
    "profit_cf_gap": ("利润与现金流缺口", "净利润与经营现金流的差，缺口大说明利润含金量低。"),
    "revenue_yoy_growth": ("营收同比增速", "营业收入同比增速。"),
    "roa": ("总资产收益率(ROA)", "净利润 / 总资产。"),
    "roe": ("净资产收益率(ROE)", "净利润 / 净资产。"),
    "total_revenue": ("营业总收入", "公司营业总收入。"),
    "total_revenue_qoq": ("营收环比", "营业总收入环比变化率。"),
    "total_revenue_yoy": ("营收同比", "营业总收入同比变化率。"),
    # —— 会计科目（ak_*）——
    "ak_monetary_cap": ("货币资金", "资产负债表货币资金余额。"),
    "ak_contract_liability": ("合同负债", "预收性质负债，反映未确认收入。"),
    "ak_short_term_loan": ("短期借款", "一年内到期的借款。"),
    "ak_selling_expense": ("销售费用", "销售相关费用。"),
    "ak_fin_expense": ("财务费用", "融资相关费用。"),
    "ak_rd_expense": ("研发费用", "研发投入。"),
    "ak_operating_profit": ("营业利润", "营业利润（未扣非常损益）。"),
    "ak_credit_impairment_loss": ("信用减值损失", "应收类资产的减值损失。"),
    "ak_inventory_yoy": ("存货同比", "存货同比变化率。"),
    "ak_goodwill_yoy": ("商誉同比", "商誉同比变化率。"),
    "ak_monetary_cap_yoy": ("货币资金同比", "货币资金同比变化率。"),
    "ak_total_assets_yoy": ("总资产同比", "总资产同比变化率。"),
    # —— 衍生比率（d_*）——
    "d_goodwill_to_equity": ("商誉占净资产比", "商誉 / 净资产，比值高则商誉减值风险大。"),
    "d_inv_turnover": ("存货周转率", "反映存货周转效率。"),
    "d_cash_to_stl": ("货币资金/短期借款", "短期偿债能力的现金覆盖度。"),
    "d_int_debt_ratio": ("有息负债率", "有息负债占比。"),
    "d_gross_margin": ("毛利率", "反映主业盈利能力。"),
    "d_total_impairment": ("减值损失合计", "各类减值损失总和。"),
    "d_rd_intensity": ("研发强度", "研发费用 / 营收。"),
    # —— 目标编码（_te）：历史被问询率的统计编码 ——
    "industry_te": ("行业历史被问询率", "该行业历史被问询率的目标编码值。"),
    "fy_te": ("财年历史被问询率", "该财年历史被问询率的目标编码值。"),
    "report_type_te": ("报告类型历史被问询率", "该报告类型历史被问询率的目标编码值。"),
    # —— 缺失指示符（_missing）——
    "pe_ratio_missing": ("市盈率是否缺失", "市盈率缺失指示符。"),
    "pb_ratio_missing": ("市净率是否缺失", "市净率缺失指示符。"),
    "market_cap_missing": ("市值是否缺失", "市值缺失指示符。"),
    # —— 市场特征（mkt_*）——
    "mkt_ret_1d": ("近1日市场收益率", "股票近 1 日涨跌幅。"),
    "mkt_turnover_20d": ("近20日换手率", "股票近 20 日平均换手率。"),
    "mkt_amplitude_max_5d": ("近5日最大振幅", "股票近 5 日最大振幅，反映波动。"),
    "mkt_lhb_last_days": ("近期上龙虎榜天数", "近期登上龙虎榜的天数。"),
    # —— 公告事件特征（evt_*：<事件>_<窗口>，窗口 90d/180d/ever）——
    "evt_preloss_180d": ("近180天预亏公告", "近 180 天是否发布预亏公告（0/1 或计数）。"),
    "evt_preloss_ever": ("历史预亏公告", "历史是否发布预亏公告。"),
    "evt_correction_180d": ("近180天业绩修正", "近 180 天是否发布业绩修正公告。"),
    "evt_correction_ever": ("历史业绩修正", "历史是否发布业绩修正公告。"),
    "evt_correction_90d": ("近90天业绩修正", "近 90 天是否发布业绩修正公告。"),
    "evt_st_removed_180d": ("近180天撤销ST", "近 180 天是否撤销特别处理(ST)。"),
    "evt_st_removed_ever": ("历史撤销ST", "历史是否撤销过 ST。"),
    "evt_st_imposed_180d": ("近180天被实施ST", "近 180 天是否被实施 ST。"),
    "evt_st_imposed_ever": ("历史被实施ST", "历史是否被实施过 ST。"),
    "evt_st_imposed_90d": ("近90天被实施ST", "近 90 天是否被实施 ST。"),
    "evt_turnaround_180d": ("近180天业绩扭亏", "近 180 天是否发布扭亏公告。"),
    "evt_turnaround_ever": ("历史业绩扭亏", "历史是否发布过扭亏公告。"),
    "evt_price_anomaly_180d": ("近180天股价异动", "近 180 天是否发生股价异动。"),
    "evt_price_anomaly_ever": ("历史股价异动", "历史是否发生股价异动。"),
    "evt_price_anomaly_90d": ("近90天股价异动", "近 90 天是否发生股价异动。"),
    "evt_related_trade_180d": ("近180天关联交易", "近 180 天是否发生关联交易事项。"),
    "evt_related_trade_ever": ("历史关联交易", "历史是否发生关联交易事项。"),
    "evt_restruct_180d": ("近180天重组", "近 180 天是否发生重大资产重组。"),
    "evt_restruct_ever": ("历史重组", "历史是否发生重大资产重组。"),
    "evt_restruct_90d": ("近90天重组", "近 90 天是否发生重大资产重组。"),
    "evt_guarantee_180d": ("近180天对外担保", "近 180 天是否发生对外担保事项。"),
    "evt_guarantee_ever": ("历史对外担保", "历史是否发生对外担保事项。"),
    "evt_investigation_180d": ("近180天被立案调查", "近 180 天是否被立案调查。"),
    "evt_investigation_ever": ("历史被立案调查", "历史是否被立案调查。"),
    "evt_investigation_90d": ("近90天被立案调查", "近 90 天是否被立案调查。"),
    "evt_lawsuit_180d": ("近180天重大诉讼", "近 180 天是否发生重大诉讼。"),
    "evt_lawsuit_ever": ("历史重大诉讼", "历史是否发生重大诉讼。"),
    # —— 披露时点特征（disc_*，依赖外部披露宽表，缺失时全为空）——
    "disc_days_to_deadline": ("距披露最后期限天数", "实际披露日距法定最后期限的天数，正值表示踩点/延期。"),
    "disc_is_last_minute": ("是否最后时刻披露", "披露日距期限 7 天内则为 1，反映披露质量存疑。"),
    "disc_gap_days": ("同类报告披露间隔", "本次披露日与上次同类报告披露日的间隔天数。"),
    "disc_gap_vs_industry": ("披露间隔偏离行业", "披露间隔减去同行业同类型中位数。"),
    "disc_gap_vs_history": ("披露间隔偏离自身历史", "披露间隔减去该公司历史同类均值。"),
}


def _annotate_feature(feature_name: str) -> dict[str, str]:
    """为单个特征返回中文术语与含义；未收录时回退为保守标注。"""
    cn, meaning = _FEATURE_GLOSSARY.get(
        feature_name,
        ("（模型内部特征）", "该特征为模型内部工程特征，无对应业务术语。"),
    )
    return {"feature": feature_name, "cn_name": cn, "meaning": meaning}


def _annotate_top_features(top_features: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """给 top_features 列表注入中文术语与含义字段（保留原 feature/gain/split）。"""
    annotated: list[dict[str, Any]] = []
    for item in top_features:
        enriched = dict(item)
        enriched.update(_annotate_feature(item.get("feature", "")))
        annotated.append(enriched)
    return annotated


def _enrich_contribution_result(result: dict[str, Any]) -> dict[str, Any]:
    """给预测/贡献度结果注入中文术语。

    预测返回含 ``top_features``；贡献度工具返回含 ``summary``，两者都注入中文。
    """
    if not result.get("ok"):
        return result
    if result.get("top_features"):
        result["top_features"] = _annotate_top_features(result["top_features"])
    if result.get("summary"):
        result["summary"] = _annotate_top_features(result["summary"])
    return result


def _require_current_company(company_code: str) -> None:
    """校验只能查询当前研判任务的目标公司（与 company_sources._require_company 对齐）。

    归一化后比较，兼容 000038 与 000038.SZ 两种写法。
    """
    try:
        context = current_context()
    except RuntimeError:
        # 在 Agent 运行上下文外（如离线单测直接调用）放行，由调用方保证入参。
        return
    if _normalize_company_code(company_code) != _normalize_company_code(
        context.task.company_code,
    ):
        from xunjianagent.workflow import WorkflowStateError

        raise WorkflowStateError(
            "问询概率预测工具只能查询当前研判任务的目标公司",
        )


def _normalize_company_code(company_code: str) -> str:
    """把公司代码归一化为 6 位数字字符串。

    LightGBM 特征表中 code 为纯数字（如 000038），而研判任务的 company_code 可能带
    交易所后缀（如 000038.SZ）。剥掉 .SZ/.SH/.BJ 等后缀后取前 6 位数字再 zfill(6)，
    保证两侧可比较。
    """
    text = str(company_code).strip().upper()
    # 去掉交易所后缀与多余符号，仅保留数字部分
    for sep in (".", "!", "#"):
        text = text.split(sep)[0]
    digits = "".join(ch for ch in text if ch.isdigit())
    return digits.zfill(6)


def _select_feature_rows(
    df: Any,
    company_code: str,
    report_type: str,
    disclosure_year: int | None = None,
) -> Any:
    """从全量特征表中按公司/报告类型筛行；多期则取最新披露日。

    与 ModelV8 的报告类型分模型选择逻辑配合：仅保留目标 report_type 的行，
    使 HybridB 选用对应子模型（年报/一季报/单模型）。

    disclosure_year 非 None 时按基准披露年精确过滤（特征表 t 的年份 ==
    披露年，与文档信息库索引年份同源），使量化预测与任务基准报告期对齐；
    匹配不到时返回空表，由调用方报错，不回退取最新行。
    """
    import pandas as pd

    normalized = _normalize_company_code(company_code)
    code_mask = df["code"].astype(str).str.zfill(6) == normalized
    sub = df.loc[code_mask]
    if "report_type" in sub.columns:
        sub = sub.loc[sub["report_type"] == report_type]
    if len(sub) == 0:
        return sub
    if disclosure_year is not None and "t" in sub.columns:
        years = pd.to_datetime(sub["t"], errors="coerce").dt.year
        sub = sub.loc[years == disclosure_year]
    if len(sub) == 0:
        return sub
    if "t" in sub.columns:
        sub = sub.sort_values("t", ascending=False)
    return sub.head(1)


def run_quantitative_prediction(
    company_code: str,
    *,
    model_dir: str | Path,
    feature_csv_path: str | Path,
    report_type: str = "年报",
    disclosure_year: int | None = None,
    top_n: int = 10,
) -> dict[str, Any]:
    """确定性执行一次问询概率预测并返回结构化结果（无 Agent 上下文依赖）。

    供 ``predict`` 工具与风险验证阶段的前置确定性调用共用：结果含
    ``ok`` 字段，失败不抛异常。特征表按（公司、报告类型、披露年）取行，
    匹配不到时返回 ``company_not_found`` 结构化错误。
    """
    try:
        import pandas as pd

        df = pd.read_csv(str(feature_csv_path), encoding="utf-8-sig")
        rows = _select_feature_rows(
            df,
            company_code,
            report_type,
            disclosure_year=disclosure_year,
        )
        if len(rows) == 0:
            if disclosure_year is not None:
                msg = (
                    f"特征表中未找到公司 {company_code}"
                    f"（报告类型 {report_type}、披露年 {disclosure_year}）"
                    "的样本，无法对齐基准报告期。"
                )
            else:
                msg = (
                    f"特征表中未找到公司 {company_code}"
                    f"（报告类型 {report_type}）的样本，无法预测。"
                )
            return {
                "ok": False,
                "errors": [{
                    "type": "company_not_found",
                    "msg": msg,
                }],
            }
        model = _load_model(model_dir, feature_csv_path)
        # 单公司单期预测：同比/事件类列在单行上常天然缺失（如 net_profit_yoy），
        # 此时“列 NaN 比例”恒为 100%，会触发为全量数据集设计的 max_nan_ratio 阈值。
        # LightGBM 原生支持 NaN，故对单行放宽缺失率校验；仍保留格式校验（max_bad_ratio）。
        # 特征工程会触发上游模块大量 print，静默以免污染 Agent 控制台。
        with _silence_lgbm_stdout():
            result = model.predict(
                rows,
                validate=True,
                max_nan_ratio=1.0,
                return_contrib=top_n,
            )
        return _enrich_contribution_result(result)
    except Exception as error:  # 兜底：任何内部异常都转成结构化错误，不抛给调用方
        return {
            "ok": False,
            "errors": [{
                "type": "predict_error",
                "msg": f"{type(error).__name__}: {error}",
            }],
        }


def predict_inquiry_probability(
    company_code: str,
    report_type: str = "年报",
    top_n: int = 10,
    *,
    model_dir: str | Path | None = None,
    feature_csv_path: str | Path | None = None,
) -> ToolChunk:
    """预测上市公司被监管问询的概率。

    在风险验证阶段对当前任务目标公司调用，返回问询概率分数、二分类预测、
    所用阈值以及 top-N 特征贡献度，作为语义研判的量化参考。

    基准报告期对齐：任务上下文中已固化基准报告期（报告类型 + 披露年）时，
    按（公司、报告类型、披露年）在特征表中精确取行，保证量化预测与任务
    研判的文档为同一期；任务存在但未固化基准时返回结构化错误，不回退取
    最新披露日行。无任务上下文的离线调用（如单测）保持取最新披露日行。

    Args:
        company_code: 公司证券代码（6 位数字字符串）。
        report_type: 报告类型，可选 年报 / 一季报 / 半年报 / 三季报（默认 年报）。
            任务上下文中已固化基准报告类型时以任务基准为准。
        top_n: 返回 top-N 特征贡献度（默认 10）。
        model_dir: LightGBM 模型目录路径（含 code/ data/ models/）。
        feature_csv_path: 特征 CSV 路径（schema 同 train_samples_v5.csv）。
    """
    _require_current_company(company_code)
    context = _safe_context()
    try:
        context.observe(
            "tool",
            "predict_inquiry_probability",
            f"查询 {company_code}（{report_type}）被问询概率。",
        )
    except RuntimeError:
        pass

    if not model_dir or not feature_csv_path:
        return _to_json_chunk({
            "ok": False,
            "errors": [{
                "type": "not_configured",
                "msg": "LightGBM 模型或特征 CSV 路径未配置，无法预测。",
            }],
        }, state=ToolResultState.ERROR)

    # 基准报告期：任务上下文固化后严格对齐；任务存在但未固化时报错。
    task = getattr(context, "task", None)
    benchmark_year = getattr(task, "benchmark_year", None)
    benchmark_report_type = getattr(task, "benchmark_report_type", None)
    if task is not None and benchmark_year is None:
        return _to_json_chunk({
            "ok": False,
            "errors": [{
                "type": "benchmark_not_configured",
                "msg": (
                    "研判任务未确定基准报告期（披露年），无法对齐量化预测。"
                    "请确认任务基准报告期已由文档库解析或显式指定。"
                ),
            }],
        }, state=ToolResultState.ERROR)
    effective_report_type = benchmark_report_type or report_type

    enriched = run_quantitative_prediction(
        company_code,
        model_dir=model_dir,
        feature_csv_path=feature_csv_path,
        report_type=effective_report_type,
        disclosure_year=benchmark_year,
        top_n=top_n,
    )
    # 落库报告类型用实际预测所用的基准报告类型，与预测行对齐；
    # 落库失败不影响 Agent 拿到预测结果（阶段启动时另有前置确定性落库兜底）。
    try:
        _save_quantitative_assessment(effective_report_type, enriched)
    except Exception:
        pass
    assessment = build_quantitative_assessment_view(effective_report_type, enriched)
    if assessment is not None:
        from xunjianagent.sources.database_sources import (
            build_quantitative_source,
        )

        try:
            excerpt = build_quantitative_source(assessment)
            enriched["source_id"] = excerpt.identity.source_id
            enriched["snapshot_text"] = excerpt.quoted_text
            enriched["content_fingerprint"] = excerpt.content_fingerprint
            access = getattr(context, "risk_source_access", None)
            if access is not None:
                access.record_read(
                    excerpt.identity.source_id,
                    risk_point_id=None,
                )
        except Exception:
            # 来源化失败不影响预测结果返回。
            pass
    return _to_json_chunk(
        enriched,
        state=(
            ToolResultState.ERROR
            if enriched.get("ok") is False
            else ToolResultState.SUCCESS
        ),
    )


def get_feature_contribution(
    top_n: int = 20,
    *,
    model_dir: str | Path | None = None,
    feature_csv_path: str | Path | None = None,
) -> ToolChunk:
    """获取问询概率模型的 top-N 特征贡献度排名（不需公司样本）。

    返回哪些特征最影响问询概率预测，辅助归因解释。权重按预测批次的报告类型分布；
    无样本时退化为等权。

    Args:
        top_n: 保留前 N 个特征（默认 20）。
        model_dir: LightGBM 模型目录路径。
        feature_csv_path: 特征 CSV 路径（仅用于复用同一模型实例缓存键）。
    """
    try:
        context = current_context()
        context.observe(
            "tool",
            "get_feature_contribution",
            f"查询模型 top-{top_n} 特征贡献度。",
        )
    except RuntimeError:
        pass

    if not model_dir:
        return _to_json_chunk({
            "ok": False,
            "errors": [{
                "type": "not_configured",
                "msg": "LightGBM 模型路径未配置，无法获取特征贡献度。",
            }],
        }, state=ToolResultState.ERROR)

    try:
        model = _load_model(model_dir, feature_csv_path or "")
        # top_features 首次会触发模型加载与（若传样本的）特征工程，静默其上游 print。
        with _silence_lgbm_stdout():
            result = model.top_features(n=top_n)
        enriched = _enrich_contribution_result(result)
        return _to_json_chunk(
            enriched,
            state=(
                ToolResultState.ERROR
                if enriched.get("ok") is False
                else ToolResultState.SUCCESS
            ),
        )
    except Exception as error:
        return _to_json_chunk({
            "ok": False,
            "errors": [{
                "type": "contribution_error",
                "msg": f"{type(error).__name__}: {error}",
            }],
        }, state=ToolResultState.ERROR)


def _safe_context() -> Any:
    """获取上下文；Agent 上下文外调用时返回一个 no-op observe 的占位。"""
    try:
        return current_context()
    except RuntimeError:
        class _Noop:
            def observe(self, *args: Any, **kwargs: Any) -> None:
                pass
        return _Noop()


def build_quantitative_assessment_view(
    report_type: str,
    result: dict[str, Any],
) -> QuantitativeAssessmentView | None:
    """把成功预测结果组装为任务级量化评估视图；无 predictions 时返回 None。"""

    predictions = result.get("predictions", [])
    if not result.get("ok") or not predictions:
        return None
    prediction = predictions[0]
    return QuantitativeAssessmentView(
        report_type=report_type,
        probability=float(prediction["prob"]),
        threshold=float(prediction["threshold"]),
        prediction=int(prediction["pred"]),
        top_features=tuple(
            QuantitativeFeatureContributionView(
                rank=int(feature["rank"]),
                feature=str(feature["feature"]),
                gain=float(feature["gain"]),
                split=float(feature.get("split", 0.0)),
                cn_name=str(feature["cn_name"]),
                meaning=str(feature["meaning"]),
            )
            for feature in result.get("top_features", [])
        ),
        benchmark_date=str(prediction["t"])[:10],
    )


def _save_quantitative_assessment(
    report_type: str,
    result: dict[str, Any],
) -> None:
    """把成功预测保存为任务级量化评估；无保存接缝的直接调用保持兼容。"""

    context = _safe_context()
    save = getattr(context, "save_quantitative_assessment", None)
    task = getattr(context, "task", None)
    if save is None or task is None:
        return
    assessment = build_quantitative_assessment_view(report_type, result)
    if assessment is None:
        return
    save(task.task_id, assessment)


def build_inquiry_prediction_tools(
    model_dir: str | Path | None = None,
    feature_csv_path: str | Path | None = None,
) -> list[FunctionTool]:
    """构造问询概率预测工具列表；两路径均未配置时返回空列表（渐进式增强）。

    通过闭包把 model_dir / feature_csv_path 绑定到工具，使 Agent 调用时只需
    提供 company_code / report_type 等业务参数，无需感知模型路径。
    """
    if not model_dir:
        return []

    def predict(
        company_code: str,
        report_type: str = "年报",
        top_n: int = 10,
    ) -> ToolChunk:
        """预测当前任务目标公司被监管问询的概率。

        Args:
            company_code: 公司证券代码（6 位数字字符串）。
            report_type: 报告类型：年报 / 一季报 / 半年报 / 三季报（默认 年报）。
            top_n: 返回 top-N 特征贡献度（默认 10）。
        """
        return predict_inquiry_probability(
            company_code,
            report_type=report_type,
            top_n=top_n,
            model_dir=model_dir,
            feature_csv_path=feature_csv_path,
        )

    def contribution(top_n: int = 20) -> ToolChunk:
        """获取问询概率预测模型的 top-N 特征贡献度排名。

        Args:
            top_n: 保留前 N 个特征（默认 20）。
        """
        return get_feature_contribution(
            top_n=top_n,
            model_dir=model_dir,
            feature_csv_path=feature_csv_path,
        )

    return [
        FunctionTool(predict, is_read_only=True),
        FunctionTool(contribution, is_read_only=True),
    ]
