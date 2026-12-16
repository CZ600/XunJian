"""提交单项证据溯源复核结果的受控工具。"""

from typing import Any, Literal, NotRequired, TypedDict

from agentscope.message import TextBlock, ToolResultState
from agentscope.permission import (
    PermissionBehavior,
    PermissionContext,
    PermissionDecision,
)
from agentscope.tool import FunctionTool, ToolChunk

from xunjianagent.tools.case_sources import CaseRef, select_case_quote
from xunjianagent.tools.context import current_context
from xunjianagent.workflow import (
    FactClaimReviewDraft,
    FactClaimReviewResult,
    HistoricalCaseDraft,
    RiskPointReviewSubmission,
    RiskPointStatus,
    WorkflowStateError,
)


class CaseCitationToolInput(TypedDict):
    case_ref: CaseRef
    similarity_note: NotRequired[str | None]


class EvidenceReviewToolInput(TypedDict):
    reasoning_review: str
    revision_requirements: list[str]


class FactClaimReviewToolInput(TypedDict):
    claim_id: str
    result: Literal["supported", "contradicted", "insufficient"]
    explanation: NotRequired[str | None]


TargetRiskStatus = Literal["accepted", "returned"]


class _AuthorizedEvidenceSubmissionTool(FunctionTool):
    """只授予证据溯源阶段主 Agent 的业务提交工具。"""

    async def check_permissions(
        self,
        tool_input: dict[str, Any],
        context: PermissionContext,
    ) -> PermissionDecision:
        del tool_input, context
        return PermissionDecision(
            behavior=PermissionBehavior.ALLOW,
            message="证据溯源阶段主 Agent 具有单风险提交权。",
        )


def submit_evidence_tracing(
    risk_point_id: str,
    expected_status: Literal["provisionally_confirmed"],
    target_status: TargetRiskStatus,
    review: EvidenceReviewToolInput,
    fact_claim_reviews: list[FactClaimReviewToolInput],
    case_citations: list[CaseCitationToolInput],
) -> ToolChunk:
    """逐项提交一项风险的采信或打回复核结果。

    Args:
        risk_point_id: 当前执行中可复核的风险点编号。
        expected_status: 提交前状态，必须为 provisionally_confirmed。
        target_status: 目标状态，只能是 accepted 或 returned。
        review: 结构化复核，包含推理链复核和修订要求。
        fact_claim_reviews: 对当前版本事实主张的逐项复核。
        case_citations: 选中的历史案例引用；工具从已读取案例中保留完整原文，
            直接关联当前验证结论。
    """

    context = current_context()
    risk = next(
        (
            item for item in context.risk_points
            if item.risk_point_id == risk_point_id
        ),
        None,
    )
    if risk is None:
        raise WorkflowStateError("本次执行不可提交该风险点")
    expected = RiskPointStatus(expected_status)
    target = RiskPointStatus(target_status)
    if risk.status != expected:
        raise WorkflowStateError("提交声明的风险原状态与本次输入不一致")
    if not risk.conclusions:
        raise WorkflowStateError("证据溯源缺少当前验证结论")
    current_conclusion = risk.conclusions[-1]
    claim_ids = {claim.claim_id for claim in current_conclusion.claims}
    claim_reviews = tuple(
        FactClaimReviewDraft(
            claim_id=str(item["claim_id"]),
            result=FactClaimReviewResult(str(item["result"])),
            explanation=item.get("explanation"),
        )
        for item in fact_claim_reviews
    )
    review_claim_ids = [item.claim_id for item in claim_reviews]
    if len(review_claim_ids) != len(set(review_claim_ids)):
        raise WorkflowStateError("同一事实主张不能重复复核")
    if set(review_claim_ids) - claim_ids:
        raise WorkflowStateError("事实主张复核引用了当前结论不存在的主张")
    if target == RiskPointStatus.ACCEPTED and (
        set(review_claim_ids) != claim_ids
        or any(
            item.result != FactClaimReviewResult.SUPPORTED
            for item in claim_reviews
        )
    ):
        raise WorkflowStateError("采信必须完整复核全部事实主张且结果均为 supported")
    cases = tuple(
        _historical_case(item)
        for item in case_citations
    )
    case_ids = [item.source_id for item in cases]
    if len(case_ids) != len(set(case_ids)):
        raise WorkflowStateError("同一历史案例在当前验证结论中不能重复引用")
    if target == RiskPointStatus.ACCEPTED and not cases:
        raise WorkflowStateError("采信风险必须引用已读取的历史案例")
    reason = _review_reason(review, target=target)
    context.submit(
        RiskPointReviewSubmission(
            risk_point_id=risk_point_id,
            expected_status=expected,
            target_status=target,
            reason=reason,
            actor=context.actor,
            fact_claim_reviews=claim_reviews,
            historical_cases=cases,
        ),
    )
    context.submitted_risk_point_ids.append(risk_point_id)
    context.observe(
        "submission",
        risk_point_id,
        f"{expected.value} -> {target.value}：{reason}",
    )
    all_submitted = {
        item.risk_point_id for item in context.risk_points
    } <= set(context.submitted_risk_point_ids)
    suffix = (
        "；全部可见风险均已提交，请立即结束本次回复"
        if all_submitted
        else ""
    )
    return ToolChunk(
        content=[
            TextBlock(
                text=f"已提交 {risk_point_id}：{target.value}{suffix}",
            ),
        ],
        state=ToolResultState.SUCCESS,
    )


def _review_reason(
    review: EvidenceReviewToolInput,
    *,
    target: RiskPointStatus,
) -> str:
    reasoning_review = str(review["reasoning_review"]).strip()
    if not reasoning_review:
        raise WorkflowStateError("推理链复核不能为空")
    requirements = [
        str(item).strip()
        for item in review["revision_requirements"]
        if str(item).strip()
    ]
    if target == RiskPointStatus.RETURNED and not requirements:
        raise WorkflowStateError("打回复核必须给出下一轮修订要求")
    reason = f"推理链复核：{reasoning_review}"
    if target == RiskPointStatus.RETURNED:
        return f"{reason}；修订要求：{'；'.join(requirements)}"
    return reason


def _historical_case(
    item: CaseCitationToolInput,
) -> HistoricalCaseDraft:
    selection = select_case_quote(item["case_ref"])
    return HistoricalCaseDraft.from_selection(
        selection,
        similarity_note=item.get("similarity_note"),
    )


submit_evidence_tracing_tool = _AuthorizedEvidenceSubmissionTool(
    submit_evidence_tracing,
    is_concurrency_safe=False,
)
