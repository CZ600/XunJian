"""风险验证阶段的四个受控业务工具。"""

import json
from collections.abc import Mapping
from typing import Annotated, Any, Literal, TypedDict

from agentscope.message import TextBlock, ToolResultState
from agentscope.permission import (
    PermissionBehavior,
    PermissionContext,
    PermissionDecision,
)
from agentscope.tool import FunctionTool, ToolChunk
from pydantic import Field

from xunjianagent.risk_catalog import (
    entry_by_secondary_name,
    is_primary_category,
    primary_for_risk_type,
)
from xunjianagent.tools.company_sources import (
    CompanyItemNotFoundError,
    CompanySectionNotFoundError,
    select_company_item,
    select_company_quote,
)
from xunjianagent.tools.context import current_context
from xunjianagent.workflow import (
    EvidencePurpose,
    FactClaimDraft,
    RiskHypothesisCompletion,
    RiskHypothesisDiscard,
    RiskHypothesisSkip,
    HypothesisStatus,
    RiskPointStatus,
    RiskPointSubmission,
    SourceCitationDraft,
    VerificationConclusionDraft,
    WorkflowStateError,
)


class FactClaimToolInput(TypedDict):
    claim_id: str
    statement: str


class CompanyCitationToolInput(TypedDict):
    claim_id: str
    entry_ref: str
    item_no: Annotated[
        int,
        Field(
            ge=1,
            description="章节内从 1 开始的内容项短序号，只能选择 read_section_text 返回的项。",
        ),
    ]
    purpose: EvidencePurpose


class DatabaseCitationToolInput(TypedDict):
    claim_id: str
    source_id: str
    quote: Annotated[
        str,
        Field(
            description=(
                "必须复制数据库快照来源中的连续原文；不得概括、不得拼接、"
                "不得省略或改写。"
            ),
        ),
    ]
    purpose: EvidencePurpose


class SubmissionValidationError(TypedDict):
    """风险点提交校验错误的稳定结构。"""

    type: str
    path: str
    msg: str


class _AuthorizedSubmissionTool(FunctionTool):
    async def check_permissions(
        self,
        tool_input: dict[str, Any],
        context: PermissionContext,
    ) -> PermissionDecision:
        del tool_input, context
        return PermissionDecision(
            behavior=PermissionBehavior.ALLOW,
            message="风险验证阶段主 Agent 具有业务提交权。",
        )


def submit_risk_point(
    overview: str,
    conclusion: str,
    claims: list[FactClaimToolInput],
    company_citations: list[CompanyCitationToolInput],
    database_citations: list[DatabaseCitationToolInput] | None = None,
    hypothesis_id: str | None = None,
    risk_point_id: str | None = None,
    target_status: Literal["provisionally_confirmed", "discarded"] = (
        "provisionally_confirmed"
    ),
    risk_type: str | None = None,
) -> ToolChunk:
    """提交风险点或重新提交已打回风险点。

    三种模式互斥：仅传 hypothesis_id 从待验证假设形成风险点；仅传 risk_point_id
    重新提交已打回风险点；两者均不传时提交处理必处理对象时的伴随发现。新风险点
    只能为 provisionally_confirmed；已打回风险点可重新初步确认或丢弃。自主模式
    必须填写 risk_type。所有模式都必须提交概述、验证结论、事实主张和来源引用。
    """

    context = current_context()
    errors, claim_drafts, citations = _validate_submission(
        context=context,
        overview=overview,
        conclusion=conclusion,
        claims=claims,
        company_citations=company_citations,
        database_citations=database_citations,
        hypothesis_id=hypothesis_id,
        risk_point_id=risk_point_id,
        target_status=target_status,
        risk_type=risk_type,
    )
    if errors:
        return _validation_failure(errors)

    try:
        draft = VerificationConclusionDraft(
            overview=overview,
            conclusion=conclusion,
            claims=claim_drafts,
            citations=citations,
        )
        persisted = context.submit(
            RiskPointSubmission(
                hypothesis_id=hypothesis_id,
                risk_point_id=risk_point_id,
                target_status=RiskPointStatus(target_status),
                risk_type=risk_type,
                actor=context.actor,
                conclusion=draft,
            ),
        )
        context.task = persisted
        submitted = (
            risk_point_id
            or next(
                item.risk_point_id
                for item in reversed(persisted.risk_points)
                if item.conclusions[-1].overview == overview
            )
        )
        context.submitted_risk_point_ids.append(submitted)
        context.observe("submission", submitted, f"风险点已提交：{target_status}")
        return _success(f"已提交风险点：{target_status}")
    except (ValueError, KeyError, WorkflowStateError) as error:
        return _validation_failure([
            _error(
                "submission_rejected",
                "",
                str(error),
            ),
        ])


def complete_risk_hypothesis(hypothesis_id: str) -> ToolChunk:
    """完成已形成至少一个风险点的 pending 风险假设；无需填写说明。"""

    try:
        context = current_context()
        _ensure_hypothesis_in_scope(context, hypothesis_id)
        persisted = context.submit(
            RiskHypothesisCompletion(hypothesis_id, context.actor),
        )
        context.task = persisted
        context.completed_hypothesis_ids.append(hypothesis_id)
        return _success(f"风险假设 {hypothesis_id} 已处理完成")
    except (ValueError, KeyError, WorkflowStateError) as error:
        return _failure(str(error))


def discard_risk_hypothesis(
    hypothesis_id: str,
    discard_reason: str,
) -> ToolChunk:
    """丢弃尚未形成风险点的 pending 风险假设，只需填写丢弃原因。"""

    try:
        context = current_context()
        _ensure_hypothesis_in_scope(context, hypothesis_id)
        persisted = context.submit(
            RiskHypothesisDiscard(hypothesis_id, discard_reason, context.actor),
        )
        context.task = persisted
        context.completed_hypothesis_ids.append(hypothesis_id)
        return _success(f"风险假设 {hypothesis_id} 已丢弃")
    except (ValueError, KeyError, WorkflowStateError) as error:
        return _failure(str(error))


def skip_risk_hypothesis(
    hypothesis_id: str,
    skip_reason: str,
) -> ToolChunk:
    """未执行核查而直接关闭 pending 风险假设，必须填写跳过理由。

    跳过不表达该方向无风险；与丢弃（核查后未形成风险点）严格区分，
    适用于本轮无法覆盖、材料不足等场景。
    """

    try:
        context = current_context()
        _ensure_hypothesis_in_scope(context, hypothesis_id)
        persisted = context.submit(
            RiskHypothesisSkip(hypothesis_id, skip_reason, context.actor),
        )
        context.task = persisted
        context.completed_hypothesis_ids.append(hypothesis_id)
        return _success(f"风险假设 {hypothesis_id} 已跳过（须附理由）")
    except (ValueError, KeyError, WorkflowStateError) as error:
        return _failure(str(error))


def complete_risk_verification() -> ToolChunk:
    """在当前执行范围内没有待办时主动结束本次核查。"""

    try:
        context = current_context()
        complete_scope = getattr(
            context,
            "complete_risk_verification_scope",
            None,
        )
        if callable(complete_scope):
            scope = getattr(context, "risk_verification_scope", None)
            if scope is not None and not getattr(
                scope,
                "launch_had_required_work",
                True,
            ):
                return _failure(
                    "本次启动时没有待处理假设或已打回风险点，不能完成核查范围",
                )
            complete_scope()
            return _success("当前风险核查范围已完成")
        return _failure("未注入当前风险核查范围的完成接缝")
    except (ValueError, KeyError, WorkflowStateError) as error:
        return _failure(str(error))


def _ensure_hypothesis_in_scope(context: Any, hypothesis_id: str) -> None:
    scope = getattr(context, "risk_verification_scope", None)
    if scope is None:
        return
    allowed = getattr(scope, "hypothesis_ids", ())
    if hypothesis_id not in allowed:
        raise WorkflowStateError("本次执行不可处理该风险假设")


def _append_scope_hypothesis_error(
    errors: list[SubmissionValidationError],
    *,
    context: Any,
    hypothesis_id: str,
) -> None:
    scope = getattr(context, "risk_verification_scope", None)
    if scope is not None and hypothesis_id not in getattr(
        scope,
        "hypothesis_ids",
        (),
    ):
        errors.append(_error(
            "hypothesis_out_of_scope",
            "hypothesis_id",
            "本次执行不可处理该风险假设",
        ))


def _append_scope_risk_point_error(
    errors: list[SubmissionValidationError],
    *,
    context: Any,
    risk_point: Any,
    hypotheses: tuple[Any, ...],
    risk_type: str | None,
) -> None:
    scope = getattr(context, "risk_verification_scope", None)
    if scope is None:
        return
    allowed_points = getattr(scope, "returned_risk_point_ids", ())
    if risk_point.risk_point_id not in allowed_points:
        errors.append(_error(
            "risk_point_out_of_scope",
            "risk_point_id",
            "本次执行不可复核该风险点",
        ))
        return
    primary = _resolve_risk_point_primary(risk_point, hypotheses)
    allowed_categories = getattr(scope, "allowed_primary_categories", ())
    if primary not in allowed_categories:
        errors.append(_error(
            "risk_point_out_of_scope",
            "risk_point_id",
            "该风险点不属于本次执行允许的一级风险范围",
        ))
    if risk_type is not None and _non_empty_text(risk_type):
        requested_primary = primary_for_risk_type(risk_type)
        if requested_primary is None or requested_primary != primary:
            errors.append(_error(
                "invalid_risk_type_scope",
                "risk_type",
                "重新提交风险点的 risk_type 必须属于其原一级风险范围",
            ))


def _append_scope_companion_type_error(
    errors: list[SubmissionValidationError],
    *,
    context: Any,
    risk_type: str | None,
) -> None:
    scope = getattr(context, "risk_verification_scope", None)
    if scope is None or not _non_empty_text(risk_type):
        return
    assert isinstance(risk_type, str)
    entry = entry_by_secondary_name(risk_type.strip())
    if entry is None:
        errors.append(_error(
            "invalid_risk_type",
            "risk_type",
            "伴随发现的 risk_type 必须是目录中的有效二级标签",
        ))
        return
    primary = str(entry.get("primary_category", ""))
    if primary not in getattr(scope, "allowed_primary_categories", ()):
        errors.append(_error(
            "risk_type_out_of_scope",
            "risk_type",
            "伴随发现的 risk_type 不属于本次执行允许的一级风险范围",
        ))


def _resolve_risk_point_primary(
    risk_point: Any,
    hypotheses: tuple[Any, ...],
) -> str | None:
    """按关联假设优先、风险点标签其次解析返回风险点的一级归属。"""

    hypothesis_id = getattr(risk_point, "hypothesis_id", None)
    if hypothesis_id:
        hypothesis = next(
            (item for item in hypotheses if item.hypothesis_id == hypothesis_id),
            None,
        )
        if hypothesis is not None:
            primary = primary_for_risk_type(str(hypothesis.risk_type))
            if primary is not None:
                return primary
        # 已关联但类型无效时不能猜测归属；协调器会把它报告为坏数据。
        return None
    # 存量无假设关联的自由文本风险点按兼容规则归入其他重大风险。
    primary = primary_for_risk_type(str(getattr(risk_point, "risk_type", "")))
    return primary or "其他重大风险"


def _company_citation(item: CompanyCitationToolInput) -> SourceCitationDraft:
    selection = select_company_item(
        str(item["entry_ref"]),
        item["item_no"],
    )
    return SourceCitationDraft.from_selection(
        selection,
        claim_id=str(item["claim_id"]),
        purpose=EvidencePurpose(str(item["purpose"])),
    )


def _database_citation(item: DatabaseCitationToolInput) -> SourceCitationDraft:
    selection = select_company_quote(
        str(item["source_id"]),
        str(item["quote"]),
    )
    return SourceCitationDraft.from_selection(
        selection,
        claim_id=str(item["claim_id"]),
        purpose=EvidencePurpose(str(item["purpose"])),
    )


def _validate_submission(
    *,
    context: Any,
    overview: str,
    conclusion: str,
    claims: Any,
    company_citations: Any,
    database_citations: Any,
    hypothesis_id: str | None,
    risk_point_id: str | None,
    target_status: Any,
    risk_type: str | None,
) -> tuple[
    list[SubmissionValidationError],
    tuple[FactClaimDraft, ...],
    tuple[SourceCitationDraft, ...],
]:
    """在业务提交前完成一次无写入、确定顺序的完整校验。"""

    errors: list[SubmissionValidationError] = []
    task = getattr(context, "task", None)
    hypotheses = tuple(getattr(task, "risk_hypotheses", ()) or ())
    risk_points = tuple(getattr(task, "risk_points", ()) or ())
    mode_valid = True

    if hypothesis_id is not None and risk_point_id is not None:
        errors.append(_error(
            "mode_conflict",
            "hypothesis_id/risk_point_id",
            "hypothesis_id 与 risk_point_id 不能同时传入",
        ))
        mode_valid = False

    target: RiskPointStatus | None
    try:
        target = RiskPointStatus(target_status)
    except (TypeError, ValueError):
        target = None
        errors.append(_error(
            "invalid_target_status",
            "target_status",
            "风险验证只能提交 provisionally_confirmed 或 discarded",
        ))

    selected_hypothesis = None
    selected_risk_point = None
    if mode_valid and hypothesis_id is not None:
        selected_hypothesis = next(
            (item for item in hypotheses if item.hypothesis_id == hypothesis_id),
            None,
        )
        if selected_hypothesis is None:
            errors.append(_error(
                "hypothesis_not_accessible",
                "hypothesis_id",
                "本次执行不可处理该风险假设",
            ))
        elif selected_hypothesis.status != HypothesisStatus.PENDING:
            errors.append(_error(
                "hypothesis_not_pending",
                "hypothesis_id",
                "只能从 pending 风险假设形成风险点",
            ))
        else:
            _append_scope_hypothesis_error(
                errors,
                context=context,
                hypothesis_id=hypothesis_id,
            )
    elif mode_valid and risk_point_id is not None:
        selected_risk_point = next(
            (item for item in risk_points if item.risk_point_id == risk_point_id),
            None,
        )
        if selected_risk_point is None:
            errors.append(_error(
                "risk_point_not_accessible",
                "risk_point_id",
                "本次执行不可处理该风险点",
            ))
        elif selected_risk_point.status != RiskPointStatus.RETURNED:
            errors.append(_error(
                "risk_point_not_returned",
                "risk_point_id",
                "只能重新提交 returned 风险点",
            ))
        else:
            _append_scope_risk_point_error(
                errors,
                context=context,
                risk_point=selected_risk_point,
                hypotheses=hypotheses,
                risk_type=risk_type,
            )
    elif mode_valid:
        if not getattr(context, "launch_had_required_work", False):
            errors.append(_error(
                "required_work_missing",
                "",
                "本次启动时没有待处理假设或已打回风险点，不能自主提交风险点",
            ))
        if not _non_empty_text(risk_type):
            errors.append(_error(
                "risk_type_required",
                "risk_type",
                "自主提交风险点必须填写 risk_type",
            ))
        else:
            _append_scope_companion_type_error(
                errors,
                context=context,
                risk_type=risk_type,
            )

    if (
        mode_valid
        and risk_point_id is None
        and target == RiskPointStatus.DISCARDED
    ):
        errors.append(_error(
            "new_risk_point_status_invalid",
            "target_status",
            "新风险点只能提交为 provisionally_confirmed",
        ))

    # 新风险点的风险类型规则与持久化提交保持一致；返回风险点可沿用原类型。
    if (
        mode_valid
        and hypothesis_id is not None
        and selected_hypothesis is not None
        and selected_hypothesis.status == HypothesisStatus.PENDING
    ):
        type_error = _validate_hypothesis_risk_type(
            selected_hypothesis.risk_type,
            risk_type,
        )
        if type_error is not None:
            errors.append(type_error)
        scope = getattr(context, "risk_verification_scope", None)
        hypothesis_primary = primary_for_risk_type(
            str(selected_hypothesis.risk_type),
        )
        if scope is not None and hypothesis_primary not in getattr(
            scope,
            "allowed_primary_categories",
            (),
        ):
            errors.append(_error(
                "hypothesis_out_of_scope",
                "hypothesis_id",
                "本次执行不可处理该一级风险假设",
            ))

    if not _non_empty_text(overview):
        errors.append(_error(
            "overview_required",
            "overview",
            "风险点概述不能为空",
        ))
    if not _non_empty_text(conclusion):
        errors.append(_error(
            "conclusion_required",
            "conclusion",
            "验证结论不能为空",
        ))

    (
        claim_drafts,
        claim_ids,
        claim_paths,
        blocked_claim_ids,
        claims_matchable,
    ) = _validate_claims(claims, errors)
    (
        citations,
        citation_claim_ids,
        valid_by_claim,
        failed_citation_claim_ids,
        failed_support_claim_ids,
        coverage_unresolved,
    ) = _validate_citations(
        company_citations,
        database_citations,
        claim_ids,
        blocked_claim_ids,
        claims_matchable,
        errors,
        context=context,
    )

    # 没有任何可用引用时，引用自身的根因优先于派生错误；其他可用引用
    # 仍继续参与“至少一条支持引用”的校验。
    if claims_matchable and not coverage_unresolved:
        for claim_id in claim_ids:
            if claim_id in blocked_claim_ids:
                continue
            if claim_id not in citation_claim_ids:
                if claim_id in failed_citation_claim_ids:
                    continue
                errors.append(_error(
                    "claim_without_citation",
                    claim_paths[claim_id],
                    f"事实主张 {claim_id} 必须至少关联一条来源引用",
                ))
        if target == RiskPointStatus.PROVISIONALLY_CONFIRMED:
            for claim_id in claim_ids:
                if claim_id in blocked_claim_ids:
                    continue
                purposes = valid_by_claim.get(claim_id, ())
                if purposes and not any(
                    purpose == EvidencePurpose.SUPPORT for purpose in purposes
                ) and (
                    claim_id not in failed_support_claim_ids
                ):
                    errors.append(_error(
                        "claim_without_support",
                        claim_paths[claim_id],
                        f"风险点的事实主张 {claim_id} 必须至少有一条支持来源引用",
                    ))

    return errors, claim_drafts, citations


def _validate_claims(
    claims: Any,
    errors: list[SubmissionValidationError],
) -> tuple[
    tuple[FactClaimDraft, ...],
    list[str],
    dict[str, str],
    set[str],
    bool,
]:
    if not isinstance(claims, (list, tuple)) or not claims:
        errors.append(_error(
            "claims_required",
            "claims",
            "验证结论必须包含结论和事实主张",
        ))
        return (), [], {}, set(), False

    drafts: list[FactClaimDraft] = []
    claim_ids: list[str] = []
    claim_paths: dict[str, str] = {}
    blocked_claim_ids: set[str] = set()
    seen: set[str] = set()
    for index, item in enumerate(claims):
        path = f"claims[{index}]"
        if not isinstance(item, Mapping):
            errors.append(_error(
                "invalid_claim",
                path,
                "事实主张必须是包含 claim_id 和 statement 的对象",
            ))
            continue
        claim_id = item.get("claim_id")
        statement = item.get("statement")
        if not _non_empty_text(claim_id):
            errors.append(_error(
                "claim_id_required",
                f"{path}.claim_id",
                "事实主张编号不能为空",
            ))
        if not _non_empty_text(statement):
            errors.append(_error(
                "claim_statement_required",
                f"{path}.statement",
                "事实主张陈述不能为空",
            ))
        normalized_id = str(claim_id) if _non_empty_text(claim_id) else None
        if not _non_empty_text(claim_id) or not _non_empty_text(statement):
            if normalized_id is not None:
                blocked_claim_ids.add(normalized_id)
            continue
        assert normalized_id is not None
        if normalized_id in seen:
            blocked_claim_ids.add(normalized_id)
            errors.append(_error(
                "duplicate_claim_id",
                f"{path}.claim_id",
                "同一验证结论中的事实主张编号不能重复",
            ))
            continue
        seen.add(normalized_id)
        claim_ids.append(normalized_id)
        claim_paths[normalized_id] = f"{path}.claim_id"
        drafts.append(FactClaimDraft(normalized_id, str(statement)))
    return (
        tuple(drafts),
        claim_ids,
        claim_paths,
        blocked_claim_ids,
        bool(claim_ids),
    )


def _validate_citations(
    company_citations: Any,
    database_citations: Any,
    claim_ids: list[str],
    blocked_claim_ids: set[str],
    claims_matchable: bool,
    errors: list[SubmissionValidationError],
    *,
    context: Any,
) -> tuple[
    tuple[SourceCitationDraft, ...],
    set[str],
    dict[str, tuple[EvidencePurpose, ...]],
    set[str],
    set[str],
    bool,
]:
    """校验并合并公司内容项引用与数据库快照引用。"""

    citations: list[SourceCitationDraft] = []
    citation_claim_ids: set[str] = set()
    valid_by_claim: dict[str, list[EvidencePurpose]] = {}
    failed_citation_claim_ids: set[str] = set()
    failed_support_claim_ids: set[str] = set()
    coverage_unresolved = False
    claim_id_set = set(claim_ids)

    containers = (
        ("company_citations", company_citations, "company"),
        ("database_citations", database_citations, "database"),
    )
    for container_name, values, kind in containers:
        if values is None and kind == "database":
            values = []
        if not isinstance(values, (list, tuple)):
            coverage_unresolved = True
            errors.append(_error(
                "citations_invalid",
                container_name,
                f"{container_name} 必须是列表",
            ))
            continue
        for index, item in enumerate(values):
            path = f"{container_name}[{index}]"
            if not isinstance(item, Mapping):
                coverage_unresolved = True
                errors.append(_error(
                    "invalid_citation",
                    path,
                    "来源引用必须是结构化对象",
                ))
                continue

            claim_id = item.get("claim_id")
            if not _non_empty_text(claim_id):
                coverage_unresolved = True
                errors.append(_error(
                    "citation_claim_id_required",
                    f"{path}.claim_id",
                    "来源引用的 claim_id 不能为空",
                ))
                continue
            normalized_claim_id = str(claim_id)
            purpose_value = item.get("purpose")
            purpose_may_support = _purpose_may_support(purpose_value)
            if claims_matchable and normalized_claim_id not in claim_id_set:
                if normalized_claim_id not in blocked_claim_ids:
                    errors.append(_error(
                        "citation_claim_not_found",
                        f"{path}.claim_id",
                        f"来源引用关联了当前结论不存在的事实主张：{normalized_claim_id}",
                    ))

            try:
                purpose = EvidencePurpose(str(purpose_value))
            except (TypeError, ValueError):
                _mark_failed_citation(
                    normalized_claim_id,
                    claim_id_set,
                    purpose_may_support,
                    failed_citation_claim_ids,
                    failed_support_claim_ids,
                )
                errors.append(_error(
                    "invalid_citation_purpose",
                    f"{path}.purpose",
                    "来源引用 purpose 只能是 support、contradict 或 background",
                ))
                continue

            if kind == "company":
                # source_id + quote 是旧公司协议，明确拒绝，避免把旧格式
                # 当作新内容项选择器悄悄接受。
                if "source_id" in item:
                    _mark_failed_citation(
                        normalized_claim_id,
                        claim_id_set,
                        purpose_may_support,
                        failed_citation_claim_ids,
                        failed_support_claim_ids,
                    )
                    errors.append(_error(
                        "company_source_id_forbidden",
                        f"{path}.source_id",
                        "公司公告引用不再接受 source_id，请填写 entry_ref 和 item_no",
                    ))
                if "quote" in item:
                    _mark_failed_citation(
                        normalized_claim_id,
                        claim_id_set,
                        purpose_may_support,
                        failed_citation_claim_ids,
                        failed_support_claim_ids,
                    )
                    errors.append(_error(
                        "company_quote_forbidden",
                        f"{path}.quote",
                        "公司公告引用由系统生成 quote，不需要模型填写 quote",
                    ))
                entry_field = "entry_ref"
                entry_ref = item.get("entry_ref")
                legacy_entry_id = item.get("entry_id")
                selector_valid = True
                if "entry_id" in item and getattr(
                    context,
                    "company_entry_access",
                    None,
                ) is not None:
                    _mark_failed_citation(
                        normalized_claim_id,
                        claim_id_set,
                        purpose_may_support,
                        failed_citation_claim_ids,
                        failed_support_claim_ids,
                    )
                    errors.append(_error(
                        "company_entry_id_forbidden",
                        f"{path}.entry_id",
                        "公司公告引用必须填写当前执行范围返回的 entry_ref",
                    ))
                    entry_ref = None
                    selector_valid = False
                elif entry_ref is None and "entry_id" in item:
                    # 仅兼容没有公告句柄上下文的旧 Python 内部调用；
                    # AgentScope schema 不再暴露 entry_id。
                    entry_field = "entry_id"
                    entry_ref = legacy_entry_id
                item_no = item.get("item_no")
                if not _non_empty_text(entry_ref):
                    selector_valid = False
                    errors.append(_error(
                        (
                            "citation_entry_ref_required"
                            if entry_field == "entry_ref"
                            else "citation_entry_id_required"
                        ),
                        f"{path}.{entry_field}",
                        (
                            "公司公告引用的 entry_ref 不能为空"
                            if entry_field == "entry_ref"
                            else "公司公告引用的 entry_id 不能为空"
                        ),
                    ))
                if type(item_no) is not int or item_no < 1:
                    selector_valid = False
                    errors.append(_error(
                        "citation_item_no_invalid",
                        f"{path}.item_no",
                        "公司公告引用的 item_no 必须是从 1 开始的整数",
                    ))
                if "source_id" in item or "quote" in item:
                    selector_valid = False
                if not selector_valid:
                    _mark_failed_citation(
                        normalized_claim_id,
                        claim_id_set,
                        purpose_may_support,
                        failed_citation_claim_ids,
                        failed_support_claim_ids,
                    )
                    continue
                assert isinstance(entry_ref, str)
                assert type(item_no) is int
                try:
                    citation = _company_citation({
                        "claim_id": normalized_claim_id,
                        "entry_ref": str(entry_ref),
                        "item_no": item_no,
                        "purpose": purpose,
                    })
                except (KeyError, TypeError, ValueError, WorkflowStateError) as error:
                    _mark_failed_citation(
                        normalized_claim_id,
                        claim_id_set,
                        purpose_may_support,
                        failed_citation_claim_ids,
                        failed_support_claim_ids,
                    )
                    errors.append(_company_citation_error(
                        path,
                        error,
                        entry_field=entry_field,
                    ))
                    continue
            else:
                source_id = item.get("source_id")
                quote = item.get("quote")
                selector_valid = True
                if not _non_empty_text(source_id):
                    selector_valid = False
                    errors.append(_error(
                        "citation_source_id_required",
                        f"{path}.source_id",
                        "数据库来源引用的 source_id 不能为空",
                    ))
                elif not str(source_id).startswith("db:"):
                    selector_valid = False
                    errors.append(_error(
                        "database_source_id_invalid",
                        f"{path}.source_id",
                        "database_citations 只能引用 db: 开头的数据库快照来源",
                    ))
                if not isinstance(quote, str):
                    selector_valid = False
                    errors.append(_error(
                        "citation_quote_required",
                        f"{path}.quote",
                        "数据库来源引用的 quote 必须是文本",
                    ))
                if not selector_valid:
                    _mark_failed_citation(
                        normalized_claim_id,
                        claim_id_set,
                        purpose_may_support,
                        failed_citation_claim_ids,
                        failed_support_claim_ids,
                    )
                    continue
                assert isinstance(source_id, str)
                assert isinstance(quote, str)
                try:
                    citation = _database_citation({
                        "claim_id": normalized_claim_id,
                        "source_id": str(source_id),
                        "quote": quote,
                        "purpose": purpose,
                    })
                except (KeyError, TypeError, ValueError, WorkflowStateError) as error:
                    _mark_failed_citation(
                        normalized_claim_id,
                        claim_id_set,
                        purpose_may_support,
                        failed_citation_claim_ids,
                        failed_support_claim_ids,
                    )
                    errors.append(_citation_error(
                        path,
                        error,
                        source_id=str(source_id),
                        context=context,
                    ))
                    continue

            citations.append(citation)
            citation_claim_ids.add(normalized_claim_id)
            valid_by_claim.setdefault(normalized_claim_id, []).append(purpose)

    return (
        tuple(citations),
        citation_claim_ids,
        {key: tuple(value) for key, value in valid_by_claim.items()},
        failed_citation_claim_ids,
        failed_support_claim_ids,
        coverage_unresolved,
    )


def _mark_failed_citation(
    claim_id: str,
    claim_id_set: set[str],
    purpose_may_support: bool,
    failed_citation_claim_ids: set[str],
    failed_support_claim_ids: set[str],
) -> None:
    failed_citation_claim_ids.add(claim_id)
    if purpose_may_support and claim_id in claim_id_set:
        failed_support_claim_ids.add(claim_id)


def _company_citation_error(
    path: str,
    error: Exception,
    *,
    entry_field: str = "entry_ref",
) -> SubmissionValidationError:
    if isinstance(error, WorkflowStateError):
        return _error("source_not_read", f"{path}.{entry_field}", str(error))
    if isinstance(error, CompanySectionNotFoundError):
        return _error(
            "company_entry_not_found",
            f"{path}.{entry_field}",
            str(error),
        )
    if isinstance(error, CompanyItemNotFoundError):
        return _error("company_item_not_found", f"{path}.item_no", str(error))
    return _error("company_item_not_found", f"{path}.item_no", str(error))


def _purpose_may_support(value: Any) -> bool:
    """无效 purpose 仍可能在修正后成为支持引用。"""

    try:
        return EvidencePurpose(str(value)) == EvidencePurpose.SUPPORT
    except (TypeError, ValueError):
        return True


def _validate_hypothesis_risk_type(
    hypothesis_type: Any,
    requested_type: Any,
) -> SubmissionValidationError | None:
    hypothesis_primary = str(hypothesis_type).strip()
    requested = requested_type.strip() if isinstance(requested_type, str) else ""
    if not is_primary_category(hypothesis_primary):
        return None
    if hypothesis_primary == "其他重大风险" and requested in {
        "",
        hypothesis_primary,
    }:
        return None
    if not requested:
        return _error(
            "risk_type_required",
            "risk_type",
            f"一级风险假设“{hypothesis_primary}”形成风险点时必须填写其下二级 risk_type",
        )
    entry = entry_by_secondary_name(requested)
    if entry is None or entry.get("primary_category") != hypothesis_primary:
        return _error(
            "invalid_risk_type",
            "risk_type",
            f"风险点 risk_type 必须是一级标签“{hypothesis_primary}”下的有效二级标签",
        )
    return None


def _citation_error(
    path: str,
    error: Exception,
    *,
    source_id: str,
    context: Any,
) -> SubmissionValidationError:
    message = str(error)
    if isinstance(error, ValueError):
        error_type = "quote_not_contiguous"
        error_path = f"{path}.quote"
    elif source_id.startswith("db:") or _source_was_read(context, source_id):
        error_type = "source_not_found"
        error_path = f"{path}.source_id"
    elif isinstance(error, WorkflowStateError):
        error_type = "source_not_read"
        error_path = f"{path}.source_id"
    else:
        error_type = "citation_invalid"
        error_path = path
    return _error(error_type, error_path, message)


def _source_was_read(context: Any, source_id: str) -> bool:
    access = getattr(context, "risk_source_access", None)
    was_read = getattr(access, "was_read", None)
    if not callable(was_read):
        return False
    try:
        return bool(was_read(source_id))
    except Exception:
        return False


def _error(
    error_type: str,
    path: str,
    message: str,
) -> SubmissionValidationError:
    return {"type": error_type, "path": path, "msg": message}


def _non_empty_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _success(message: str) -> ToolChunk:
    return ToolChunk(
        content=[TextBlock(text=message)],
        state=ToolResultState.SUCCESS,
    )


def _failure(message: str) -> ToolChunk:
    return ToolChunk(
        content=[TextBlock(text=f"提交失败：{message}。请按提示修正后重试。")],
        state=ToolResultState.ERROR,
    )


def _validation_failure(
    errors: list[SubmissionValidationError],
) -> ToolChunk:
    first_message = errors[0]["msg"] if errors else "提交校验失败"
    payload = {
        "ok": False,
        "errors": errors,
        "message": f"提交失败：{first_message}。请按提示修正后重试。",
    }
    return ToolChunk(
        content=[TextBlock(text=json.dumps(payload, ensure_ascii=False))],
        state=ToolResultState.ERROR,
    )


submit_risk_point_tool = _AuthorizedSubmissionTool(
    submit_risk_point,
    is_concurrency_safe=False,
)
complete_risk_hypothesis_tool = _AuthorizedSubmissionTool(
    complete_risk_hypothesis,
    is_concurrency_safe=False,
)
discard_risk_hypothesis_tool = _AuthorizedSubmissionTool(
    discard_risk_hypothesis,
    is_concurrency_safe=False,
)
skip_risk_hypothesis_tool = _AuthorizedSubmissionTool(
    skip_risk_hypothesis,
    is_concurrency_safe=False,
)
complete_risk_verification_tool = _AuthorizedSubmissionTool(
    complete_risk_verification,
    is_concurrency_safe=False,
)
