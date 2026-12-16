"""风险假设阶段的受控提交工具。"""

from __future__ import annotations

import json
import uuid
from typing import Any

from agentscope.message import TextBlock, ToolResultState
from agentscope.permission import (
    PermissionBehavior,
    PermissionContext,
    PermissionDecision,
)
from agentscope.tool import FunctionTool, ToolChunk

from xunjianagent.risk_catalog import is_primary_category
from xunjianagent.tools.context import current_context
from xunjianagent.workflow.types import HypothesisStatus


# ---- _AuthorizedSubmissionTool 子类 ----

class _AuthorizedHypothesisSubmissionTool(FunctionTool):
    """只允许风险假设主 Agent 使用的受控提交工具。"""

    async def check_permissions(
        self,
        tool_input: dict[str, Any],
        context: PermissionContext,
    ) -> PermissionDecision:
        del tool_input, context
        return PermissionDecision(
            behavior=PermissionBehavior.ALLOW,
            message="风险假设阶段主 Agent 具有风险假设提交权。",
        )


# ---- 核心提交逻辑 ----

def submit_risk_hypothesis(
    description: str,
    risk_type: str,
    reason: str,
) -> ToolChunk:
    """提交或覆盖一条一级计划项（泛化核查方向）。

    Args:
        description: 泛化核查方向描述（写"需核查 X 方向"，禁止结论性表述）。
        risk_type: 标签体系中的一级标签名。
        reason: 立项依据：说明宏观资料中观察到的公司特定触发迹象。
    """
    context = current_context()

    if not is_primary_category(risk_type):
        return _failure(
            "risk_type 必须是目录中的有效一级标签，不能使用二级标签或目录外文本",
        )

    known_hypotheses = getattr(context, "risk_hypotheses", None)
    if known_hypotheses is None:
        known_hypotheses = getattr(
            getattr(context, "task", None),
            "risk_hypotheses",
            (),
        )
    if known_hypotheses is None:
        known_hypotheses = ()
    existing = next(
        (
            item
            for item in known_hypotheses
            if getattr(item, "risk_type", None) == risk_type
        ),
        None,
    )
    requested_hypothesis_id = f'HYP-{uuid.uuid4().hex[:12].upper()}'

    # 构造 HypothesisSubmission 并提交
    from xunjianagent.workflow.types import HypothesisSubmission

    submission = HypothesisSubmission(
        hypothesis_id=requested_hypothesis_id,
        description=description,
        risk_type=risk_type,
        expected_status=HypothesisStatus.PENDING,
        reason=reason,
        actor=getattr(context, 'actor', 'live_risk_hypothesis_agent'),
    )

    try:
        persisted = context.submit(submission)
    except Exception as error:
        return _failure(f'{type(error).__name__}: {error}')

    effective_hypothesis_id = (
        getattr(existing, "hypothesis_id", None)
        or requested_hypothesis_id
    )
    action = "updated" if existing is not None else "created"
    persisted_hypotheses = getattr(persisted, "risk_hypotheses", None)
    if persisted_hypotheses is not None:
        matching = next(
            (
                item for item in persisted_hypotheses
                if item.risk_type == risk_type
            ),
            None,
        )
        if matching is not None:
            effective_hypothesis_id = matching.hypothesis_id
            action = (
                "updated"
                if matching.hypothesis_id != requested_hypothesis_id
                else "created"
            )
        # 同一会话后续提交应看到刚刚写入的权威状态。
        context.task = persisted
        context.risk_hypotheses = persisted_hypotheses

    # 记录已提交 ID（同一标签覆盖不制造第二个会话结果）
    submitted = getattr(context, 'submitted_hypothesis_ids', None)
    if submitted is not None and effective_hypothesis_id not in submitted:
        submitted.append(effective_hypothesis_id)

    # 4. 观察通知
    observe = getattr(context, 'observe', None)
    if observe is not None:
        observe(
            'submission',
            'submit_risk_hypothesis',
            (
                f'风险假设 {effective_hypothesis_id}'
                f'已{"覆盖旧假设" if action == "updated" else "创建"}：'
                f'{description[:80]}'
            ),
        )

    return ToolChunk(
        content=[TextBlock(text=json.dumps({
            'ok': True,
            'action': action,
            'hypothesis_id': effective_hypothesis_id,
            'description': description,
            'risk_type': risk_type,
            'message': (
                f'风险假设 {effective_hypothesis_id} '
                f'已{"覆盖旧假设" if action == "updated" else "创建"}'
                '（PENDING），等待后续处理。'
            ),
        }, ensure_ascii=False))],
        state=ToolResultState.SUCCESS,
    )


# ---- 工具实例 ----

submit_risk_hypothesis_tool = _AuthorizedHypothesisSubmissionTool(
    submit_risk_hypothesis,
    is_concurrency_safe=False,
)


def _failure(message: str) -> ToolChunk:
    """提交被打回时以 ERROR 状态返回（仿 risk_submission._failure）。"""
    return ToolChunk(
        content=[TextBlock(
            text=f'提交失败：{message}。请按提示修正后重试。',
        )],
        state=ToolResultState.ERROR,
    )


# ---- 阶段收口（仿 complete_risk_verification） ----

def complete_risk_hypothesis_phase() -> ToolChunk:
    """显式完成风险假设阶段并进入风险验证。

    规划完成后调用本工具收口；没有可立项方向时可以零条收口。
    单条提交不会推进阶段，本工具是阶段唯一出口。
    """
    context = current_context()

    from xunjianagent.workflow.types import RiskHypothesisPhaseCompletion

    try:
        persisted = context.submit(
            RiskHypothesisPhaseCompletion(
                actor=getattr(
                    context,
                    'actor',
                    'live_risk_hypothesis_agent',
                ),
            ),
        )
    except Exception as error:
        return _failure(f'{error}')

    context.phase_completion_submitted = True

    observe = getattr(context, 'observe', None)
    if observe is not None:
        observe(
            'submission',
            'complete_risk_hypothesis_phase',
            '风险假设阶段已收口，进入风险验证。',
        )

    return ToolChunk(
        content=[TextBlock(text=json.dumps({
            'ok': True,
            'message': (
                f'风险假设阶段已完成，进入 {persisted.workflow_phase.value}。'
            ),
        }, ensure_ascii=False))],
        state=ToolResultState.SUCCESS,
    )


complete_risk_hypothesis_phase_tool = _AuthorizedHypothesisSubmissionTool(
    complete_risk_hypothesis_phase,
    is_concurrency_safe=False,
)
