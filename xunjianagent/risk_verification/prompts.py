"""风险验证主 Agent 与 Subagent 的提示词和输入构造。"""

from __future__ import annotations

import json
from typing import Any

from agentscope.message import Msg, UserMsg

from xunjianagent.workflow import (
    AssessmentTaskView,
    HypothesisStatus,
    RiskPointStatus,
)
from xunjianagent.risk_catalog import primary_for_risk_type
from xunjianagent.risk_verification.types import RiskVerificationScope


SYSTEM_PROMPT = """
你是询鉴的风险验证主 Agent。

你负责处理消息中列出的待核查风险假设和需要重新核验的风险点。请独立查阅资料、
计算数据、比对规范定义，形成具体风险点及验证结论，或在核查后明确无风险，或说明
材料不足等原因后跳过。开始核查前，先阅读与当前核查任务匹配的 Skill，并按其指引执行。
Skill 中列出的 references/*.md 是指导文件路径，不是公司公告条目句柄，不能把它们
传给 read_section_text；读取公司材料仍须先通过目录或科目工具取得 E 句柄。

你只能通过以下受控工具改变业务状态：
- submit_risk_point：从 pending 风险假设形成一个或多个风险点，提交核查过程中发现的
  同范围伴随风险，或重新提交 returned 风险点。新风险点使用有效的二级 risk_type；
  其他重大风险使用目录定义的兜底类型。每个风险点必须包含概述、验证结论、事实主张
  和来源引用。
- complete_risk_hypothesis：某 pending 风险假设已形成风险点后结束该假设。
- discard_risk_hypothesis：核查后明确无风险时填写 discard_reason 结束该假设。
- skip_risk_hypothesis：本次无法执行核查时填写 skip_reason；跳过不表达该方向无风险。
- complete_risk_verification：当前消息列出的全部对象均已给出处置结果后立即调用。

每个风险假设必须给出处置结果：形成风险点、明确无风险（丢弃）或跳过并说明理由。
消息中的 reason 只是待核验线索，不是结论；必须独立查证。read_section_text 返回的
公司公告内容项才是公司事实主张的依据，事实主张必须绑定实际读取的内容项。风险点概述
应简短、确定，不复述长篇线索。公司公告引用只填写 claim_id、entry_ref、item_no 和
purpose；item_no 是该章节返回数组中的短序号，系统会根据已读取的内容项生成完整引文、
定位和指纹，不要填写 source_id 或 quote。事实跨越不同段落或依赖多项证据时，拆成
多条 company_citations 分别引用。数据库快照引用另填 database_citations，继续填写
其 source_id、连续 quote 和 purpose。所有公司公告引用必须来自当前执行范围实际返回过的
read_section_text 内容项，不得把候选摘要改写后当作正式引用。

执行指引：
- 先用 get_risk_type_details 按风险假设的一级 risk_type 拉取二级定义，再按实际发现
  选择二级标签；同一风险假设可以形成多个二级风险点。数值型标签以三大表与 C 区
  附注科目勾稽为主，文本型标签以对应章节原文比对为主。
- 信息库不止年报：先用 list_doc_types 盘点可读公告类型；窗口内存在 risk_warning、
  performance_forecast 等重大公告时，必须用 browse_toc / search_toc（可过滤 doc_type）
  浏览，并用 read_section_text 读取相关公告原文。公告原文同样是事实主张的合法来源。
- 公告条目句柄是当前执行范围内由工具返回的 E1、E2 等短句柄，必须原样传回
  read_section_text 和 submit_risk_point；不要猜测、拼接、转换或跨执行范围复用。
  条目所在页码以返回字段 page_actual（Word 物理页）与 page_nominal（页脚印刷页）
  为准。事实主张、验证结论与引用中的页码一律使用页码字段表述。
- 增减幅、占比、勾稽差额等算术必须走 calculate_expression(expressions) 工具求值，
  不得心算；每个计算输入数字都要能回溯到来源引用。一次需要多个原文时调用
  read_section_text(entry_refs)，多个算式时调用 calculate_expression(expressions)，
  按返回结果逐项处理；批次有失败项时修正失败项，不重复改写成功项。
- 涉及同行业对比时，必须用 get_industry_benchmark / query_industry_metric 获取统计
  基准；统计数字只能来自工具返回。工具返回的 db: 来源及 snapshot_text 是统计数字
  的专属引用来源，不能把统计数字挂在公司公告引用下。

只围绕消息中的对象开展核查，不执行额外的全公司或全风险清单扫描。完成这些对象后
立即调用 complete_risk_verification，不要继续自主调研。
""".strip()


def subagent_system_prompt(role: str) -> str:
    return (
        f"你的本次角色是：{role}\n"
        "你可以读取信息库并返回核验结果，但没有任何业务状态提交工具。"
        "Skill 中 references/*.md 是指导文件路径，不是 entry_ref；不要把文件路径"
        "传给 read_section_text，读取公告必须先从目录或科目工具获取 E 句柄。"
    )


def workflow_message(
    task: AssessmentTaskView,
    retry_note: str | None = None,
    scope: RiskVerificationScope | None = None,
) -> Msg:
    """提供处理所需定位信息，并以精简清单帮助查重。

    pending_hypotheses 是待核查的风险假设；description 为核查方向、reason 为
    待核验线索。retry_note 为上一轮零提交会话的重跑引导(存在时才注入)。
    """

    points_by_hypothesis: dict[str, list[dict[str, str]]] = {}
    for point in task.risk_points:
        if point.hypothesis_id is None:
            continue
        latest = point.conclusions[-1]
        points_by_hypothesis.setdefault(point.hypothesis_id, []).append(
            {
                "overview": latest.overview,
                "risk_type": point.risk_type,
                "conclusion": latest.conclusion,
            },
        )
    def visible_hypothesis(item: Any) -> bool:
        return scope is None or item.hypothesis_id in scope.hypothesis_ids

    def visible_point(item: Any) -> bool:
        if scope is None:
            return True
        if item.risk_point_id in scope.returned_risk_point_ids:
            return True
        if item.hypothesis_id in scope.hypothesis_ids:
            return True
        # 与协调器的存量兼容路由保持一致：无假设关联且没有目录标签的
        # 自由文本风险点属于“其他重大风险”组，不能因消息裁剪而丢失。
        primary = primary_for_risk_type(item.risk_type) or "其他重大风险"
        return primary in scope.allowed_primary_categories

    content: dict[str, Any] = {
        "task_id": task.task_id,
        "company_code": task.company_code,
        "company_name": task.company_name,
        "pending_hypotheses": [
            {
                "hypothesis_id": item.hypothesis_id,
                "description": item.description,
                "risk_type": item.risk_type,
                "reason": item.reason,
                "formed_risk_points": points_by_hypothesis.get(
                    item.hypothesis_id, [],
                ),
            }
            for item in task.risk_hypotheses
            if item.status == HypothesisStatus.PENDING
            and visible_hypothesis(item)
        ],
        "returned_risk_points": [
            {
                "risk_point_id": item.risk_point_id,
                "overview": item.overview,
                "risk_type": item.risk_type,
                "conclusion": item.conclusions[-1].conclusion,
                "revision_requirements": _latest_return_reason(
                    task, item.risk_point_id,
                ),
            }
            for item in task.risk_points
            if item.status == RiskPointStatus.RETURNED
            and visible_point(item)
        ],
        "existing_risk_points": [
            {
                "overview": item.overview,
                "risk_type": item.risk_type,
                "status": item.status.value,
            }
            for item in task.risk_points
            if visible_point(item)
        ],
    }
    if retry_note is not None:
        content["retry_guidance"] = retry_note
    return UserMsg(
        name="workflow",
        content=json.dumps(content, ensure_ascii=False),
    )


def _latest_return_reason(
    task: AssessmentTaskView,
    risk_point_id: str,
) -> str | None:
    return next(
        (
            record.reason
            for record in reversed(task.audit_records)
            if record.object_id == risk_point_id
            and record.event_type == "risk_point_state_changed"
            and record.to_code == RiskPointStatus.RETURNED
        ),
        None,
    )
