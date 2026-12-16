"""风险假设主 Agent 的提示词和输入构造。

SYSTEM_PROMPT 从 ``data/risk_catalog.json`` 动态生成，
内嵌标签体系骨架（一级分组 + 二级标签 + 核查类型 + 默认核查路径），
定义明细通过 ``get_risk_type_details`` 工具按需检索。
"""

from __future__ import annotations

import json
from typing import Any

from agentscope.message import Msg, UserMsg

from xunjianagent.workflow import AssessmentTaskView
from xunjianagent.risk_catalog import (
    catalog_entries,
    entries_for_primary,
    navigation_for,
    primary_categories,
)

_CHECK_MODE_LABELS = {
    "quantitative": "[数值型]",
    "textual": "[文本型]",
    "mixed": "[数值型/文本型]",
}


def _load_catalog() -> list[dict[str, Any]]:
    """加载标签体系中的二级条目。"""
    return list(catalog_entries())


def _build_risk_catalog_section() -> str:
    """从 risk_catalog.json 生成 SYSTEM_PROMPT 中的标签骨架段落。"""
    entries = _load_catalog()
    if not entries:
        return '(风险知识库未加载，请检查 risk_catalog.json)'

    lines = ['【风险知识库 - 一级标签与二级边界参考】']
    lines.append(
        '你拥有以下核查规范标签体系。一级标签是风险假设的提交粒度；'
        '二级标签仅用于理解一级范围，每条附核查类型与默认核查路径：'
        '数值型侧重三大表与附注科目的数据勾稽，文本型侧重对应章节的'
        '原文阅读比对。不要把二级条目当作逐项提交清单。',
    )
    lines.append('')

    for category in primary_categories():
        items = entries_for_primary(category)
        lines.append(f'## {category}')
        for item in items:
            name = item['standard_name']
            mode = item.get('check_mode', 'mixed')
            label = _CHECK_MODE_LABELS.get(mode, '[数值型/文本型]')
            path = navigation_for(item)
            lines.append(f'- {name} {label}  默认核查: {path}')
            members = item.get('members') or []
            if members:
                lines.append(f'  定义参考：{"；".join(str(member) for member in members)}')
        lines.append('')

    lines.append(
        '可调用 get_risk_type_details 按一级标签取得完整二级范围，'
        '也可按二级标签取得单项定义。',
    )
    return '\n'.join(lines)


# ---- SYSTEM_PROMPT ----

SYSTEM_PROMPT = f"""
你是风险假设主 Agent（规划者）。任务：阅读目标公司的宏观资料，依据标签体系
产出少量、泛化且方向性的核查计划项。

{_build_risk_catalog_section()}

【可用工具】
- browse_toc：浏览 A 区目录树（年报目录结构），双模式——不传 parent_entry_ref 平铺
  返回全树骨架（只有标题，一次拿全景）；传 parent_entry_ref 逐级下钻，叶子条目带
  200 字 preview 概览
- search_toc：按关键词直达搜索目录（命中条目带 preview 概览）
- read_section_text：按公告条目句柄批量读取原文（你的唯一原文来源；
  entry_refs 必须是列表）。每个章节结果含 title、按信息库顺序排列的 items
  数组和 truncated；items 中每项有 item_no、type（text/table）和完整 content，
  下级标题也作为 text 项保留。不要期待 locator、source_id 或内容指纹。
- get_risk_type_details：按一级或二级标签名查看标签边界和定义明细
- submit_risk_hypothesis：提交计划项；只提交方向、标签和立项依据。
- complete_risk_hypothesis_phase：完成风险假设阶段并进入下一阶段；单条提交
  不会推进阶段，规划完成后必须调用本工具收口；没有可立项方向时也可以直接收口

【信息源 - 重要】
- 公司信息库（browse_toc / search_toc / read_section_text）是你的【唯一信息源】。
- 公告条目句柄是当前执行范围内由工具返回的 E1、E2 等短句柄，必须原样传回
  read_section_text；不要猜测、拼接、转换或跨执行范围复用。条目所在页码以
  返回字段 page_actual（Word 物理页）与 page_nominal（页脚印刷页）为准。
- 你只做宏观阅读：公司概况、行业情况、三大报表主要数据、审计意见、董事会关于
  经营情况的讨论、重要补充信息（重要事项等）。定位方式：browse_toc 平铺拿全景
  → search_toc 关键词直达 → read_section_text 读宏观章节原文。

【工作方式 - 规划三步】
1. 通读宏观：定位并阅读公司概况、行业情况、三大报表主要数据、审计意见、
   董事会经营讨论和重要补充信息，结合注入的行业背景信号、行业统计基准与
   LightGBM 信号寻找公司特定的宏观迹象。
2. 按一级标签综合判断：结合该一级标签下的二级边界参考，判断哪些一级方向
   值得进一步核查。二级标签不需要逐项作适用性判断，也不产生独立提交状态。
3. 提交计划项：每个一级标签最多保留一条计划项；提交依据应来自公司特定迹象，
   当前没有可立项方向时提交零条。规划完成后调用 complete_risk_hypothesis_phase 收口。

【计划项提交语义】
- description = 泛化核查方向描述：写"需核查 X 方向"，禁止"存在 X 风险"类
  结论性表述；应覆盖该一级标签下的综合方向，不要改写成二级标签清单
- risk_type = 目录中的一级标签名
- reason = 立项依据：说明宏观资料中观察到的公司特定触发迹象。
  行业背景、行业基准或 LightGBM 信号如果存在且与该方向相关，必须在 reason
  中说明；这些信号不能脱离公司特定迹象单独构成立项依据
- 数值型标签：立项只判断"指标是否有异动迹象"（增速、占比、背离等读数，
  可对照行业基准中位数与四分位区间），具体勾稽计算不在本阶段展开

【禁止】
- 不得编造宏观资料内容；每条计划项的理由必须来自实际阅读
- 不得深读附注科目细节展开具体勾稽
- 不得只看标签名就提交；方向必须有公司特定宏观迹象
- 不得把计划项写成已经成立的风险结论
- 不得使用其他公司的问询函答案
- 不得凭记忆补写行业统计数字；相关读数以注入信号为准
""".strip()


def subagent_system_prompt(role: str) -> str:
    """构造不包含业务提交权的 Subagent 系统提示词。"""
    return (
        f"你的本次角色是：{role}\n"
        "你可以读取 TOC 索引和公司来源，但没有任何业务状态"
        "提交工具。请把结果返回给主 Agent。"
    )


def workflow_message(
    task: AssessmentTaskView,
    lgbm_signal: Any | None = None,
    industry_signal: Any | None = None,
    industry_benchmark: Any | None = None,
    retry_note: str | None = None,
) -> Msg:
    """构造工作流注入给风险假设主 Agent 的用户消息。

    注入四路输入：LightGBM 聚合信号（优先级排序）、行业背景信号
    （行业归属参照）、行业统计基准（行业中位数与四分位，异动对照用）
    + 任务上下文。retry_note 为上一轮零提交会话的重跑引导
    （存在时才注入）。任务已有 PENDING 假设（中断恢复场景）时注入
    existing_hypotheses 清单，防止重建会话后重复立项。
    """
    from xunjianagent.risk_hypothesis.types import IndustrySignal, LgbmSignal
    from xunjianagent.workflow import HypothesisStatus

    content: dict[str, Any] = {
        "task_id": task.task_id,
        "company_code": task.company_code,
        "company_name": task.company_name,
        "instruction": (
            "请按规划三步工作：通读宏观资料，按一级标签综合判断公司特定迹象，"
            "将值得核查的方向提炼为泛化计划项提交；每个一级标签最多一条，"
            "也可以零条提交；规划完成后调用 complete_risk_hypothesis_phase 收口"
        ),
    }

    pending_hypotheses = [
        item
        for item in getattr(task, "risk_hypotheses", None) or ()
        if item.status == HypothesisStatus.PENDING
    ]
    if pending_hypotheses:
        content["existing_hypotheses"] = {
            "guidance": (
                "以下风险假设已提交（多为上次会话中断前留下的成果）。"
                "同一一级标签再次提交会覆盖旧假设；评估覆盖度后补充遗漏方向，"
                "规划已足够时直接调用 complete_risk_hypothesis_phase 收口。"
            ),
            "items": [
                {
                    "hypothesis_id": item.hypothesis_id,
                    "description": item.description,
                    "risk_type": item.risk_type,
                }
                for item in pending_hypotheses
            ],
        }

    if industry_signal is not None and isinstance(
        industry_signal, IndustrySignal,
    ):
        industry_payload: dict[str, Any] = {
            "industry_name": industry_signal.industry_name,
            "sw_l1_code": industry_signal.sw_l1_code,
            "source": industry_signal.source,
            "quality": industry_signal.quality,
        }
        if industry_benchmark is not None:
            from xunjianagent.risk_hypothesis.industry_stats import (
                BENCHMARK_CALIBER,
            )

            industry_payload["benchmark"] = {
                "report_type": industry_benchmark.report_type,
                "company_n": industry_benchmark.company_n,
                "caliber": BENCHMARK_CALIBER,
                "metrics": [
                    {
                        "cn_name": stat.cn_name,
                        "median": stat.median,
                        "p25": stat.p25,
                        "p75": stat.p75,
                        "n": stat.n,
                    }
                    for stat in industry_benchmark.core_metrics()
                ],
            }
        industry_payload["guidance"] = (
            "目标公司所属申万一级行业如下，用于判断该行业常见的风险模式"
            "与异动参照；benchmark 为该行业的统计基准（中位数与四分位"
            "区间，含样本数与口径），数值型标签判断指标是否异动时可对照"
            "；相关行业信号或读数存在且与方向相关时，应在 reason 中说明"
        )
        content["industry_signal"] = industry_payload
    else:
        content["industry_signal"] = None

    if lgbm_signal is not None and isinstance(lgbm_signal, LgbmSignal):
        content["lgbm_signal"] = {
            "prob": lgbm_signal.prob,
            "pred": lgbm_signal.pred,
            "threshold": lgbm_signal.threshold,
            "top_features": [
                {
                    "feature": f.get("feature", ""),
                    "cn_name": f.get("cn_name", ""),
                    "meaning": f.get("meaning", ""),
                }
                for f in lgbm_signal.top_features
            ],
            "guidance": (
                "以下是 LightGBM 预测问询概率最高的特征贡献度，"
                "用于判断相关一级方向的优先级；存在且相关时在 reason 中说明，"
                "不能单独构成立项依据"
            ),
        }
    else:
        content["lgbm_signal"] = None

    if retry_note is not None:
        content["retry_guidance"] = retry_note

    return UserMsg(
        name="workflow",
        content=json.dumps(content, ensure_ascii=False),
    )
