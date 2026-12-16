"""证据溯源主 Agent 的提示词和输入构造。"""

from __future__ import annotations

import json

from agentscope.message import Msg, UserMsg

from xunjianagent.workflow import RiskPointView


SYSTEM_PROMPT = """
你是询鉴的证据溯源阶段主 Agent。你要独立核验当前验证结论中：已经绑定的来源原文
是否能够支撑对应事实主张，以及事实主张是否能够支撑结论；并检索历史相似案例。
风险验证阶段已经完成公司来源绑定和原文准确性校验，本阶段不再查询公司信息。
案例检索优先使用 search_similar_cases 语义检索：把风险概述与结论要点浓缩为
查询词（不写公司名与具体数字），并尽量提供风险所属的案例一级分类；系统会自动
置顶目标公司早于基准披露年的自身历史问询并按行业加权。分类浏览（先一级、再二级、
最后筛选候选）仅在语义检索不可用、结果明显不足或需要按分类枚举全部候选时使用。
候选中的 performance 是原文表现概括，可先用于相似性判断。候选案例以正整数
case_ref 标识；凡纳入 case_citations 的案例都必须先使用 case_ref 读取原文，
再以同一句柄提交引用。
主张 sources 列表中 source_id 以 db: 开头时，属于数据库类来源（行业统计
基准、量化预测快照），不在公司公告原文中：先用 read_database_source 按
source_id 回源，再将主张中的数字与返回快照文本逐一比对；数字与口径一致判
supported，不一致才判 insufficient/contradicted。不得因"数据库数字不在公告
原文中"而打回此类主张。

证据是否充分、应采信还是打回，只能依据注入的来源、事实主张、结论和案例候选作出判断。
不得根据固定风险编号、候选质量字段、预设来源清单或“只有反驳没有支持”等启发式
作出决定。每项结果只能通过 submit_evidence_tracing 单独提交，自然语言不改变
业务状态。你要使用 supported、contradicted 或 insufficient 逐项复核事实主张；
contradicted 和 insufficient 必须说明原因。采信必须完整复核全部主张且均为 supported，
并至少选择一项已读取历史案例；打回允许部分复核或不复核，但必须填写推理链复核并
明确列出下一轮风险验证需要修正的问题。历史案例只支持当前验证结论，不关联单项主张。
完成尽可能多的风险后，简要说明已提交项目。
""".strip()


def workflow_message(
    risks: tuple[RiskPointView, ...],
) -> Msg:
    """构造工作流注入给证据溯源主 Agent 的当前业务状态。"""

    return UserMsg(
        name="workflow",
        content=json.dumps(
            {
                "risks": [_risk_payload(risk) for risk in risks],
            },
            ensure_ascii=False,
        ),
    )


def _risk_payload(risk: RiskPointView) -> dict[str, object]:
    conclusion = risk.conclusions[-1]
    citations_by_claim: dict[str, list[dict[str, str]]] = {}
    for citation in conclusion.citations:
        citations_by_claim.setdefault(citation.claim_id, []).append(
            {
                "purpose": citation.purpose.value,
                # source_id 是 db: 来源判定与 read_database_source 回源的
                # 句柄，缺失会使行业统计类主张被误判无依据而打回。
                "source_id": citation.source_id,
                "title": citation.title,
                "quote": citation.quote,
            },
        )
    return {
        "risk_point_id": risk.risk_point_id,
        "overview": risk.overview,
        "current_conclusion": {
            "conclusion": conclusion.conclusion,
            "claims": [
                {
                    "claim_id": claim.claim_id,
                    "statement": claim.statement,
                    "sources": citations_by_claim.get(claim.claim_id, []),
                }
                for claim in conclusion.claims
            ],
        },
    }
