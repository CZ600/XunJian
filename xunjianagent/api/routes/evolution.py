"""自进化审查台路由：经验模式浏览 + 进化提案审查流转。

对应 ``.scratch/self-evolution/issues/13``（spec 第三期）。只读写自进化独立库
（``settings.evolution_database``），不触碰研判主线状态库。提案状态机由
``EvolutionStore`` 承载，非法转移抛 ``ValueError``（全局 handler → 422）、
资源不存在抛 ``KeyError``（全局 handler → 404）。
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Annotated

from fastapi import APIRouter, Depends

from xunjianagent.api.dependencies import ApiSettingsDependency
from xunjianagent.api.schemas import (
    EvolutionOutcomeListResponse,
    EvolutionOverviewResponse,
    EvolutionPatternListResponse,
    EvolutionProposalListResponse,
    EvolutionRunKindStats,
    EvolutionTaskOutcomeItem,
    ExperiencePatternItem,
    ImprovementProposalItem,
    LessonApproveRequest,
    LessonItem,
    LessonListResponse,
    LessonLiveAllowedRequest,
    LessonRejectRequest,
    LessonRetireRequest,
    PipelineLastRunResponse,
    PipelineRunResponse,
    ProposalDetailResponse,
    ProposalEvidenceTaskSummary,
    ProposalReviewRequest,
)
from xunjianagent.api.settings import ApiSettings
from xunjianagent.evolution.pipeline import (
    TRIGGERED_BY_MANUAL,
    run_evolution_summary,
    summarize_report,
)
from xunjianagent.evolution.store import EvolutionStore

router = APIRouter(prefix="/evolution", tags=["evolution"])

# 证据链任务摘要上限：与聚合器的证据清单截断同量级。
_EVIDENCE_TASK_LIMIT = 50


def get_evolution_store(
    settings: ApiSettingsDependency,
) -> Iterator[EvolutionStore]:
    """按请求打开自进化独立库（本地 sqlite，连接代价低）。"""
    store = EvolutionStore(settings.evolution_database)
    try:
        yield store
    finally:
        store.close()


EvolutionStoreDependency = Annotated[
    EvolutionStore,
    Depends(get_evolution_store),
]


def _proposal_item(row: dict) -> ImprovementProposalItem:
    return ImprovementProposalItem(
        proposal_id=row["proposal_id"],
        proposal_type=row["proposal_type"],
        content=row["content"],
        evidence=row["evidence"],
        proposal_key=row["proposal_key"],
        status=row["status"],
        review_note=row["review_note"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _pattern_item(row: dict) -> ExperiencePatternItem:
    return ExperiencePatternItem(
        pattern_id=row["pattern_id"],
        pattern_key=row["pattern_key"],
        dimension=row["dimension"],
        stage=row["stage"],
        run_kind=row["run_kind"],
        occurrence_count=row["occurrence_count"],
        evidence_task_ids=list(row["evidence_task_ids"]),
        stats=row["stats"],
        created_at=row["created_at"],
    )


@router.get(
    "/overview",
    response_model=EvolutionOverviewResponse,
    summary="自进化看板概览",
)
def get_overview(
    store: EvolutionStoreDependency,
) -> EvolutionOverviewResponse:
    """按 run_kind 汇总结局/复盘记录，附模式与提案计数。"""
    raw_stats = store.stats_by_run_kind()
    stats = [
        EvolutionRunKindStats(run_kind=run_kind, **counts)
        for run_kind, counts in sorted(raw_stats.items())
    ]
    return EvolutionOverviewResponse(
        stats=stats,
        pattern_counts=store.pattern_counts(),
        proposal_counts=store.proposal_counts(),
    )


@router.get(
    "/outcomes",
    response_model=EvolutionOutcomeListResponse,
    summary="任务结局清单",
)
def list_outcomes(
    store: EvolutionStoreDependency,
    run_kind: str | None = None,
) -> EvolutionOutcomeListResponse:
    """列出任务结局核验记录，可按 run_kind 过滤。"""
    return EvolutionOutcomeListResponse(
        outcomes=[
            EvolutionTaskOutcomeItem(**row)
            for row in store.list_outcomes(run_kind=run_kind)
        ],
    )


@router.get(
    "/patterns",
    response_model=EvolutionPatternListResponse,
    summary="经验模式清单",
)
def list_patterns(
    store: EvolutionStoreDependency,
    dimension: str | None = None,
    run_kind: str | None = None,
) -> EvolutionPatternListResponse:
    """列出经验模式（tag×阶段×维度×方向），可按维度与 run_kind 过滤。"""
    return EvolutionPatternListResponse(
        patterns=[
            _pattern_item(row)
            for row in store.list_patterns(
                dimension=dimension,
                run_kind=run_kind,
            )
        ],
    )


@router.get(
    "/proposals",
    response_model=EvolutionProposalListResponse,
    summary="改进提案清单",
)
def list_proposals(
    store: EvolutionStoreDependency,
    status: str | None = None,
    proposal_type: str | None = None,
) -> EvolutionProposalListResponse:
    """列出改进提案，可按状态（draft/submitted/approved/rejected/applied）
    与类型（data/catalog/semantic）过滤。"""
    return EvolutionProposalListResponse(
        proposals=[
            _proposal_item(row)
            for row in store.list_proposals(
                status=status,
                proposal_type=proposal_type,
            )
        ],
    )


@router.get(
    "/proposals/{proposal_id}",
    response_model=ProposalDetailResponse,
    summary="提案详情与证据链",
)
def get_proposal_detail(
    proposal_id: int,
    store: EvolutionStoreDependency,
) -> ProposalDetailResponse:
    """返回提案 + 引用的经验模式 + 证据任务的结局/三维评分摘要。"""
    proposal = store.get_proposal(proposal_id)
    if proposal is None:
        raise KeyError(f"提案不存在：{proposal_id}")

    evidence = proposal["evidence"]
    pattern_key = evidence.get("pattern_key")
    patterns = (
        store.list_patterns(
            pattern_key=str(pattern_key),
            run_kind=evidence.get("run_kind"),
        )
        if pattern_key
        else []
    )

    evidence_tasks: list[ProposalEvidenceTaskSummary] = []
    for task_id in list(evidence.get("evidence_task_ids") or [])[
        :_EVIDENCE_TASK_LIMIT
    ]:
        outcome = store.get_outcome(str(task_id))
        postmortem = store.get_postmortem(str(task_id))
        if outcome is None and postmortem is None:
            evidence_tasks.append(ProposalEvidenceTaskSummary(task_id=str(task_id)))
            continue
        task_run_kind: str | None = None
        if outcome is not None:
            task_run_kind = outcome["run_kind"]
        elif postmortem is not None:
            task_run_kind = postmortem["run_kind"]
        evidence_tasks.append(
            ProposalEvidenceTaskSummary(
                task_id=str(task_id),
                run_kind=task_run_kind,
                company_code=outcome["company_code"] if outcome else None,
                benchmark_year=(
                    outcome["benchmark_year"] if outcome else None
                ),
                actual_inquired=(
                    outcome["actual_inquired"] if outcome else None
                ),
                window_check=outcome["window_check"] if outcome else None,
                calibration=(
                    postmortem["calibration"] if postmortem else None
                ),
                coverage=postmortem["coverage"] if postmortem else None,
                quality=postmortem["quality"] if postmortem else None,
            ),
        )

    return ProposalDetailResponse(
        proposal=_proposal_item(proposal),
        patterns=[_pattern_item(row) for row in patterns],
        evidence_tasks=evidence_tasks,
    )


@router.post(
    "/proposals/{proposal_id}/submit",
    response_model=ImprovementProposalItem,
    summary="提交提案进入审查队列",
)
def submit_proposal(
    proposal_id: int,
    store: EvolutionStoreDependency,
) -> ImprovementProposalItem:
    """draft → submitted。"""
    store.submit_proposal(proposal_id)
    proposal = store.get_proposal(proposal_id)
    if proposal is None:  # pragma: no cover - submit 已校验存在
        raise KeyError(f"提案不存在：{proposal_id}")
    return _proposal_item(proposal)


@router.post(
    "/proposals/{proposal_id}/review",
    response_model=ImprovementProposalItem,
    summary="审查提案（批准/驳回）",
)
def review_proposal(
    proposal_id: int,
    request: ProposalReviewRequest,
    store: EvolutionStoreDependency,
) -> ImprovementProposalItem:
    """submitted → approved/rejected，审查意见必填。"""
    store.review_proposal(
        proposal_id,
        approved=request.approved,
        note=request.note,
    )
    proposal = store.get_proposal(proposal_id)
    if proposal is None:  # pragma: no cover - review 已校验存在
        raise KeyError(f"提案不存在：{proposal_id}")
    return _proposal_item(proposal)


@router.post(
    "/pipeline/run",
    response_model=PipelineRunResponse,
    summary="立即运行总结管线（手动触发）",
)
def run_summary_pipeline(
    settings: ApiSettingsDependency,
) -> PipelineRunResponse:
    """同步执行 live 结局采集 → 经验聚合 → 提案生成（自动提交审查队列）。

    与每日自动调度共用同一入口；三步幂等，重复运行安全。
    """
    report = run_evolution_summary(
        evolution_database=settings.evolution_database,
        workflow_database=settings.state_database,
        triggered_by=TRIGGERED_BY_MANUAL,
    )
    return PipelineRunResponse(**summarize_report(report))


def _lesson_item(row: dict) -> LessonItem:
    return LessonItem(**row)


@router.get(
    "/lessons",
    response_model=LessonListResponse,
    summary="记忆条目清单",
)
def list_lessons(
    store: EvolutionStoreDependency,
    status: str | None = None,
) -> LessonListResponse:
    """列出记忆条目（lesson），可按状态（draft/active/rejected/retired）
    过滤；active 条目附 retire 候选标记。"""
    return LessonListResponse(
        lessons=[
            _lesson_item(row) for row in store.list_lessons(status=status)
        ],
    )


@router.post(
    "/lessons/{lesson_id}/approve",
    response_model=LessonItem,
    summary="批准记忆条目（draft → active）",
)
def approve_lesson(
    lesson_id: int,
    request: LessonApproveRequest,
    store: EvolutionStoreDependency,
) -> LessonItem:
    """draft → active；回测来源可在批准时顺带放行 live 注入。"""
    store.approve_lesson(
        lesson_id,
        note=request.note,
        live_allowed=request.live_allowed,
    )
    lesson = store.get_lesson(lesson_id)
    if lesson is None:  # pragma: no cover - approve 已校验存在
        raise KeyError(f"记忆条目不存在：{lesson_id}")
    return _lesson_item(lesson)


@router.post(
    "/lessons/{lesson_id}/reject",
    response_model=LessonItem,
    summary="驳回记忆条目草稿（draft → rejected）",
)
def reject_lesson(
    lesson_id: int,
    request: LessonRejectRequest,
    store: EvolutionStoreDependency,
) -> LessonItem:
    """draft → rejected，审查意见必填。"""
    store.reject_lesson(lesson_id, note=request.note)
    lesson = store.get_lesson(lesson_id)
    if lesson is None:  # pragma: no cover - reject 已校验存在
        raise KeyError(f"记忆条目不存在：{lesson_id}")
    return _lesson_item(lesson)


@router.post(
    "/lessons/{lesson_id}/retire",
    response_model=LessonItem,
    summary="退休记忆条目（active → retired）",
)
def retire_lesson(
    lesson_id: int,
    request: LessonRetireRequest,
    store: EvolutionStoreDependency,
) -> LessonItem:
    """active → retired：退出注入集，原因必填。"""
    store.retire_lesson(lesson_id, reason=request.reason)
    lesson = store.get_lesson(lesson_id)
    if lesson is None:  # pragma: no cover - retire 已校验存在
        raise KeyError(f"记忆条目不存在：{lesson_id}")
    return _lesson_item(lesson)


@router.post(
    "/lessons/{lesson_id}/live-allowed",
    response_model=LessonItem,
    summary="回测来源条目的 live 放行/收回",
)
def set_lesson_live_allowed(
    lesson_id: int,
    request: LessonLiveAllowedRequest,
    store: EvolutionStoreDependency,
) -> LessonItem:
    """仅 active 条目可改；放行后回测来源教训才注入真实任务。"""
    store.set_lesson_live_allowed(lesson_id, allowed=request.allowed)
    lesson = store.get_lesson(lesson_id)
    if lesson is None:  # pragma: no cover - set 已校验存在
        raise KeyError(f"记忆条目不存在：{lesson_id}")
    return _lesson_item(lesson)


@router.get(
    "/pipeline/last",
    response_model=PipelineLastRunResponse,
    summary="最近一次总结管线运行",
)
def get_last_pipeline_run(
    store: EvolutionStoreDependency,
) -> PipelineLastRunResponse:
    """最近一次（手动或每日）总结运行的摘要；从未运行过返回 null 字段。"""
    record = store.last_pipeline_run()
    if record is None:
        return PipelineLastRunResponse(
            run_id=None,
            status=None,
            triggered_by=None,
            started_at=None,
            finished_at=None,
            live_recorded=None,
            live_pending=None,
            patterns_total=None,
            proposals_created=None,
            lessons_created=None,
            error=None,
        )
    summary = summarize_report(record["report"])
    summary.pop("run_id", None)
    summary["run_id"] = record["run_id"]
    return PipelineLastRunResponse(**summary)
