"""风险验证阶段的路由、并发和汇合协调。"""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Event, Lock
from typing import Any

from xunjianagent.config import RuntimeConfig
from xunjianagent.middlewares import CallSequenceAllocator, RawAgentRecordSink
from xunjianagent.risk_catalog import (
    is_primary_category,
    primary_categories,
    primary_for_risk_type,
)
from xunjianagent.risk_verification.agent import (
    LiveRiskVerificationAgent,
)
from xunjianagent.risk_verification.types import (
    AgentRunEvent,
    LiveRiskVerificationSummary,
    MAIN_AGENT_NAME,
    RiskVerificationScope,
)
from xunjianagent.sources import TocIndexTool
from xunjianagent.workflow import (
    AssessmentTaskView,
    AgentStateRecovery,
    HypothesisStatus,
    QuantitativeAssessmentCommitter,
    RiskPointStatus,
    RiskVerificationCommand,
    RiskVerificationCommitter,
    RiskVerificationCompletion,
    TaskInterruptedError,
    WorkflowPhase,
    WorkflowStateError,
    run_with_agent_retries,
)


@dataclass(frozen=True, slots=True)
class RiskVerificationGroupDefinition:
    """固定风险验证组的稳定名称、一级标签和分类 Skill。"""

    key: str
    label: str
    primary_categories: tuple[str, ...]
    category_skill: Path | None

    @property
    def agent_name(self) -> str:
        return f"风险验证主 Agent（{self.label}）"


_SKILL_ROOT = Path(__file__).parents[1] / "skills"
RISK_VERIFICATION_GROUPS: tuple[RiskVerificationGroupDefinition, ...] = (
    RiskVerificationGroupDefinition(
        "financial_accounting",
        "财务与会计",
        ("财务风险", "会计合规风险"),
        _SKILL_ROOT / "financial-accounting-verification",
    ),
    RiskVerificationGroupDefinition(
        "governance_related",
        "治理与关联交易",
        ("公司治理风险", "关联交易风险"),
        _SKILL_ROOT / "governance-related-verification",
    ),
    RiskVerificationGroupDefinition(
        "business_capital",
        "经营与资本运作",
        ("经营风险", "资本运作风险"),
        _SKILL_ROOT / "business-capital-verification",
    ),
    RiskVerificationGroupDefinition(
        "disclosure_legal_market",
        "披露、法律与市场",
        ("信息披露风险", "合规与法律风险", "市场风险"),
        _SKILL_ROOT / "disclosure-legal-market-verification",
    ),
    RiskVerificationGroupDefinition(
        "fraud_delisting",
        "舞弊与退市",
        ("财务舞弊风险", "退市风险"),
        _SKILL_ROOT / "cross-evidence-verification",
    ),
    RiskVerificationGroupDefinition(
        "other_major",
        "其他重大风险",
        ("其他重大风险",),
        None,
    ),
)

ALL_CLASSIFICATION_SKILLS: tuple[Path, ...] = tuple(
    group.category_skill
    for group in RISK_VERIFICATION_GROUPS
    if group.category_skill is not None
)
_GROUP_BY_PRIMARY = {
    primary: group
    for group in RISK_VERIFICATION_GROUPS
    for primary in group.primary_categories
}
_COORDINATOR_ACTOR = "risk_verification_coordinator"


class RiskVerificationCoordinator:
    """实现风险验证 runner seam 的内部路由与汇合协调器。

    通用工作流只看到一个 runner；本类把不可变执行范围交给多个真实主 Agent，
    并在所有范围主动完成后提交唯一的全局阶段转换。
    """

    agent_state_key = MAIN_AGENT_NAME
    # 执行器遇到此 runner 时不再套一层全局 Agent 重试；每个分组在本类
    # 内维护自己的连续无进展计数与执行上限。
    handles_agent_retries = True

    def __init__(
        self,
        *,
        config: RuntimeConfig,
        toc_index_tool: TocIndexTool | None = None,
        preview_skill: Path | None = None,
        observe: Callable[[AgentRunEvent], None] | None = None,
        record_agent_conversation: RawAgentRecordSink | None = None,
        call_sequence: CallSequenceAllocator | None = None,
        agent_factory: Callable[..., Any] | None = None,
        worker_factory: Callable[[RiskVerificationScope], Any] | None = None,
        tracing_middleware_factory: Callable[..., Any] | None = None,
        lgbm_model_dir: Path | None = None,
        lgbm_feature_csv_path: Path | None = None,
        save_quantitative_assessment: QuantitativeAssessmentCommitter | None = None,
        load_task: Callable[[str], AssessmentTaskView] | None = None,
        prepare_recovery: (
            Callable[[str, str], AgentStateRecovery] | None
        ) = None,
    ) -> None:
        self._config = config
        self._toc_index_tool = toc_index_tool
        # 该参数仅为旧调用点保留；风险验证引用规则已融入系统提示词，
        # 不再挂载历史预览 Skill。
        del preview_skill
        self._observe_callback = observe
        self._record_agent_conversation = record_agent_conversation
        self._call_sequence = call_sequence or CallSequenceAllocator()
        self._agent_factory = agent_factory
        self._worker_factory = worker_factory
        self._tracing_middleware_factory = tracing_middleware_factory
        self._lgbm_model_dir = lgbm_model_dir
        self._lgbm_feature_csv_path = lgbm_feature_csv_path
        self._save_quantitative_assessment = save_quantitative_assessment
        self._load_task = load_task
        self._prepare_recovery = prepare_recovery
        self.last_summary: LiveRiskVerificationSummary | None = None
        self.last_summaries: tuple[LiveRiskVerificationSummary, ...] = ()

    def run(
        self,
        task: AssessmentTaskView,
        submit: RiskVerificationCommitter,
    ) -> None:
        self.last_summary = None
        self.last_summaries = ()
        self.last_summaries = self._run(task, submit, recovery=None)

    def run_with_recovery(
        self,
        task: AssessmentTaskView,
        submit: RiskVerificationCommitter,
        recovery: AgentStateRecovery,
    ) -> None:
        self.last_summary = None
        self.last_summaries = ()
        self.last_summaries = self._run(task, submit, recovery=recovery)

    def prefetch_quantitative_assessment(self, task: AssessmentTaskView) -> None:
        """为无待办的确定性推进路径提供与 Agent 相同的前置调用。"""

        self._prefetch_agent().prefetch_quantitative_assessment(task)

    def _run(
        self,
        task: AssessmentTaskView,
        submit: RiskVerificationCommitter,
        *,
        recovery: AgentStateRecovery | None,
    ) -> tuple[LiveRiskVerificationSummary, ...]:
        scopes = self._build_scopes(task)
        if not scopes:
            raise WorkflowStateError("风险验证没有可处理的风险")

        # 任务级量化评估只在协调器调用一次，避免每个分组重复落库。
        self.prefetch_quantitative_assessment(task)
        self._observe(
            "coordinator",
            "risk_verification_routed",
            f"风险验证已路由为 {len(scopes)} 个执行范围。",
            {
                "task_id": task.task_id,
                "parallel": self._config.risk_verification_parallel,
                "agent_names": [scope.name for scope in scopes],
            },
        )

        # SQLite 的业务提交按单项原子化；锁把“读取当前 revision + 单项提交”
        # 组合成一个受控 seam，避免并行 Agent 在乐观校验上互相撞车。
        submit_lock = Lock()
        latest_holder: dict[str, AssessmentTaskView] = {"task": task}

        def serialized_submit(command: RiskVerificationCommand) -> AssessmentTaskView:
            nonlocal latest_holder
            with submit_lock:
                persisted = submit(command)
                latest_holder["task"] = persisted
                return persisted

        def load_current() -> AssessmentTaskView:
            if self._load_task is not None:
                return self._load_task(task.task_id)
            with submit_lock:
                return latest_holder["task"]

        results: list[LiveRiskVerificationSummary | None] = [None] * len(scopes)
        errors: list[tuple[RiskVerificationScope, BaseException]] = []
        stop_event = Event()

        def execute_one(index: int, scope: RiskVerificationScope) -> None:
            last_summary: LiveRiskVerificationSummary | None = None

            def execute_once(
                current: AssessmentTaskView,
                execution: int,
            ) -> None:
                nonlocal last_summary
                projected = _project_task(current, scope)
                scoped_recovery = self._recovery_for(
                    current,
                    scope,
                    fallback=(
                        recovery
                        if len(scopes) == 1 and execution == 1
                        else None
                    ),
                )
                if (
                    scoped_recovery is not None
                    and scoped_recovery.status.value != "compatible"
                ):
                    self._observe(
                        "recovery",
                        "business_state_fallback",
                        (
                            f"{scope.name} 的 AgentState 快照不兼容，"
                            "按权威业务状态重建。"
                        ),
                        {"agent_state_key": scope.agent_state_key},
                    )
                worker = self._new_worker(scope, execution=execution)
                if scoped_recovery is None:
                    worker.run(projected, serialized_submit)
                else:
                    worker.run_with_recovery(
                        projected,
                        serialized_submit,
                        scoped_recovery,
                    )
                summary = worker.last_summary
                if summary is None:
                    if _scope_settled(load_current(), scope):
                        summary = _empty_summary(scope)
                    else:
                        raise WorkflowStateError(f"{scope.name} 未返回执行结果")
                last_summary = summary

            try:
                run_with_agent_retries(
                    agent_name=scope.name,
                    phase="risk_verification",
                    initial_task=task,
                    execute_once=execute_once,
                    load_task=load_current,
                    is_complete=lambda current: _scope_settled(current, scope),
                    progress=lambda before, after: _scope_progressed(
                        before,
                        after,
                        scope,
                    ),
                    observe=self._observe,
                    max_idle_attempts=self._config.agent_max_idle_attempts,
                    stop_event=stop_event if len(scopes) > 1 else None,
                )
                results[index] = last_summary or _empty_summary(scope)
            except BaseException as error:
                stop_event.set()
                raise

        if len(scopes) == 1:
            try:
                execute_one(0, scopes[0])
            except TaskInterruptedError:
                raise
            except Exception as error:
                errors.append((scopes[0], error))
        else:
            with ThreadPoolExecutor(max_workers=len(scopes)) as pool:
                futures: dict[Future[None], tuple[int, RiskVerificationScope]] = {
                    pool.submit(execute_one, index, scope): (index, scope)
                    for index, scope in enumerate(scopes)
                }
                for future in as_completed(futures):
                    _index, scope = futures[future]
                    try:
                        future.result()
                    except TaskInterruptedError:
                        raise
                    except Exception as error:
                        errors.append((scope, error))

        if errors:
            details = "; ".join(
                f"{scope.name}: {type(error).__name__}: {error}"
                for scope, error in errors
            )
            self._observe(
                "coordinator",
                "risk_verification_failed",
                f"风险验证执行范围失败：{details}",
            )
            raise WorkflowStateError(f"风险验证执行失败：{details}")

        summaries = tuple(result for result in results if result is not None)
        if len(summaries) != len(scopes):
            raise WorkflowStateError("风险验证协调器缺少分组执行结果")

        latest = load_current()
        if _has_required_work(latest):
            raise WorkflowStateError(
                "所有执行范围已主动完成，但权威业务状态仍有风险验证待办",
            )
        # 全局阶段转换只在屏障之后提交一次；Agent 本身只发出局部完成信号。
        serialized_submit(RiskVerificationCompletion(_COORDINATOR_ACTOR))
        self._observe(
            "coordinator",
            "risk_verification_completed",
            "所有风险验证执行范围已主动完成，风险验证阶段已统一收口。",
            {"task_id": task.task_id, "agent_count": len(scopes)},
        )
        self.last_summary = summaries[0] if len(summaries) == 1 else None
        return summaries

    def _new_worker(
        self,
        scope: RiskVerificationScope,
        *,
        execution: int = 1,
    ) -> Any:
        if self._worker_factory is not None:
            worker = self._worker_factory(scope)
            setter = getattr(worker, "set_execution_attempt", None)
            if callable(setter):
                setter(execution)
            return worker
        kwargs: dict[str, Any] = {
            "config": self._config,
            "toc_index_tool": self._toc_index_tool,
            "observe": self._observe_callback,
            "record_agent_conversation": self._record_agent_conversation,
            "call_sequence": self._call_sequence,
            "tracing_middleware_factory": self._tracing_middleware_factory,
            "lgbm_model_dir": self._lgbm_model_dir,
            "lgbm_feature_csv_path": self._lgbm_feature_csv_path,
            "save_quantitative_assessment": self._save_quantitative_assessment,
            "agent_name": scope.name,
            "agent_state_key": scope.agent_state_key,
            "scope": scope,
            "category_skill": scope.category_skill,
            "category_skills": scope.category_skills,
            "prefetch_quantitative": False,
            "execution_attempt": execution,
        }
        if self._agent_factory is not None:
            kwargs["agent_factory"] = self._agent_factory
        return LiveRiskVerificationAgent(**kwargs)

    def _prefetch_agent(self) -> LiveRiskVerificationAgent:
        # 该对象只复用确定性前置逻辑，不启动模型会话。
        return LiveRiskVerificationAgent(
            config=self._config,
            toc_index_tool=self._toc_index_tool,
            observe=self._observe_callback,
            record_agent_conversation=self._record_agent_conversation,
            call_sequence=self._call_sequence,
            tracing_middleware_factory=self._tracing_middleware_factory,
            lgbm_model_dir=self._lgbm_model_dir,
            lgbm_feature_csv_path=self._lgbm_feature_csv_path,
            save_quantitative_assessment=self._save_quantitative_assessment,
            prefetch_quantitative=False,
        )

    def _recovery_for(
        self,
        task: AssessmentTaskView,
        scope: RiskVerificationScope,
        *,
        fallback: AgentStateRecovery | None,
    ) -> AgentStateRecovery | None:
        if self._prepare_recovery is not None:
            return self._prepare_recovery(task.task_id, scope.agent_state_key)
        # 外层执行器只为协调器保留单 Agent 兼容键；并行分组没有对应的
        # 可安全复用快照时必须从权威业务状态重建，不能把主 Agent 快照
        # 误套到某一个分组上。
        if scope.agent_state_key == MAIN_AGENT_NAME:
            return fallback
        return None

    def _build_scopes(
        self,
        task: AssessmentTaskView,
    ) -> tuple[RiskVerificationScope, ...]:
        hypothesis_primary: dict[str, str] = {}
        pending_by_group: dict[str, set[str]] = {
            group.key: set() for group in RISK_VERIFICATION_GROUPS
        }
        returned_by_group: dict[str, set[str]] = {
            group.key: set() for group in RISK_VERIFICATION_GROUPS
        }

        for hypothesis in task.risk_hypotheses:
            raw_type = str(hypothesis.risk_type)
            normalized_type = raw_type.strip()
            if (
                hypothesis.status == HypothesisStatus.PENDING
                and not is_primary_category(raw_type)
            ):
                raise WorkflowStateError(
                    f"风险假设 {hypothesis.hypothesis_id} 的一级风险类型无效：{normalized_type!r}",
                )
            primary = primary_for_risk_type(normalized_type)
            if primary is None:
                continue
            hypothesis_primary[hypothesis.hypothesis_id] = primary
            if hypothesis.status == HypothesisStatus.PENDING:
                pending_by_group[_GROUP_BY_PRIMARY[primary].key].add(
                    hypothesis.hypothesis_id,
                )

        for point in task.risk_points:
            if point.status != RiskPointStatus.RETURNED:
                continue
            primary = _resolved_returned_primary(point, hypothesis_primary)
            group = _GROUP_BY_PRIMARY.get(primary)
            if group is None:
                raise WorkflowStateError(
                    f"已打回风险点 {point.risk_point_id} 无法解析一级风险类型",
                )
            returned_by_group[group.key].add(point.risk_point_id)

        active = [
            group
            for group in RISK_VERIFICATION_GROUPS
            if pending_by_group[group.key] or returned_by_group[group.key]
        ]
        if not self._config.risk_verification_parallel:
            all_hypotheses = frozenset().union(*pending_by_group.values())
            all_returned = frozenset().union(*returned_by_group.values())
            return (
                RiskVerificationScope(
                    name=MAIN_AGENT_NAME,
                    agent_state_key=MAIN_AGENT_NAME,
                    hypothesis_ids=frozenset(all_hypotheses),
                    returned_risk_point_ids=frozenset(all_returned),
                    allowed_primary_categories=frozenset(primary_categories()),
                    category_skills=ALL_CLASSIFICATION_SKILLS,
                    launch_had_required_work=True,
                ),
            ) if all_hypotheses or all_returned else ()

        scopes: list[RiskVerificationScope] = []
        for group in active:
            ids = pending_by_group[group.key] | returned_by_group[group.key]
            skill = group.category_skill
            scopes.append(
                RiskVerificationScope(
                    name=group.agent_name,
                    agent_state_key=group.agent_name,
                    hypothesis_ids=frozenset(pending_by_group[group.key]),
                    returned_risk_point_ids=frozenset(returned_by_group[group.key]),
                    allowed_primary_categories=frozenset(group.primary_categories),
                    category_skill=skill,
                    category_skills=(skill,) if skill is not None else (),
                    launch_had_required_work=bool(ids),
                ),
            )
        return tuple(scopes)

    def _observe(
        self,
        category: str,
        name: str,
        summary: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        if self._observe_callback is None:
            return
        try:
            self._observe_callback(AgentRunEvent(category, name, summary, details or {}))
        except Exception:
            return


def _scope_settled(
    task: AssessmentTaskView,
    scope: RiskVerificationScope,
) -> bool:
    """判断一个逻辑 Agent 的原始分配范围是否已全部收敛。"""

    if task.workflow_phase != WorkflowPhase.RISK_VERIFICATION:
        return True
    return not any(
        item.status == HypothesisStatus.PENDING
        and item.hypothesis_id in scope.hypothesis_ids
        for item in task.risk_hypotheses
    ) and not any(
        item.status == RiskPointStatus.RETURNED
        and item.risk_point_id in scope.returned_risk_point_ids
        for item in task.risk_points
    )


def _scope_signature(
    task: AssessmentTaskView,
    scope: RiskVerificationScope,
) -> tuple[tuple[Any, ...], ...]:
    """提取当前逻辑 Agent 可改变的业务状态，用于判定自身进展。"""

    hypotheses = tuple(
        (
            "hypothesis",
            item.hypothesis_id,
            getattr(item.status, "value", item.status),
            item.description,
            item.risk_type,
            item.reason,
            item.discard_reason,
        )
        for item in task.risk_hypotheses
        if item.hypothesis_id in scope.hypothesis_ids
    )
    hypothesis_ids = set(scope.hypothesis_ids)
    points = tuple(
        (
            "risk_point",
            item.risk_point_id,
            getattr(item.status, "value", item.status),
            item.hypothesis_id,
            item.risk_type,
            len(item.conclusions),
            tuple(item.conclusions),
        )
        for item in task.risk_points
        if (
            item.risk_point_id in scope.returned_risk_point_ids
            or item.hypothesis_id in hypothesis_ids
            or (
                item.hypothesis_id is None
                and (
                    primary_for_risk_type(str(item.risk_type))
                    or "其他重大风险"
                ) in scope.allowed_primary_categories
            )
        )
    )
    return tuple(sorted(hypotheses + points, key=repr))


def _scope_progressed(
    before: AssessmentTaskView,
    after: AssessmentTaskView,
    scope: RiskVerificationScope,
) -> bool:
    if before.workflow_phase != after.workflow_phase:
        return True
    return _scope_signature(before, scope) != _scope_signature(after, scope)


def _empty_summary(scope: RiskVerificationScope) -> LiveRiskVerificationSummary:
    return LiveRiskVerificationSummary(
        agent_name=scope.name,
        visible_hypothesis_ids=tuple(sorted(scope.hypothesis_ids)),
        visible_returned_risk_point_ids=tuple(
            sorted(scope.returned_risk_point_ids),
        ),
        submitted_risk_point_ids=(),
        response="",
        completion_requested=False,
    )


def _resolved_returned_primary(
    point: Any,
    hypothesis_primary: dict[str, str],
) -> str:
    if point.hypothesis_id:
        primary = hypothesis_primary.get(point.hypothesis_id)
        if primary is None:
            raise WorkflowStateError(
                f"已打回风险点 {point.risk_point_id} 关联的风险假设不存在有效一级类型",
            )
        return primary
    primary = primary_for_risk_type(str(point.risk_type))
    # 仅对存量的无假设关联自由文本风险点保留历史兼容回退。
    return primary or "其他重大风险"


def _project_task(
    task: AssessmentTaskView,
    scope: RiskVerificationScope,
) -> AssessmentTaskView:
    """构造模型可见的范围投影；受控工具仍使用同一 scope 门禁。"""

    # 保留当前范围待办假设，以及 returned 风险点关联的已处理假设。
    # 后者不会出现在消息的 pending_hypotheses 清单中，但提交复核时仍需
    # 通过它解析风险点所属的一级标签；否则证据溯源打回的已处理假设会
    # 因投影裁剪而被误判为跨组对象。
    returned_hypothesis_ids = {
        item.hypothesis_id
        for item in task.risk_points
        if (
            item.risk_point_id in scope.returned_risk_point_ids
            and item.hypothesis_id
        )
    }
    visible_hypothesis_ids = scope.hypothesis_ids | returned_hypothesis_ids
    hypotheses = tuple(
        item
        for item in task.risk_hypotheses
        if item.hypothesis_id in visible_hypothesis_ids
    )
    hypothesis_primary: dict[str, str] = {}
    for item in task.risk_hypotheses:
        primary = primary_for_risk_type(item.risk_type)
        if primary is not None:
            hypothesis_primary[item.hypothesis_id] = primary
    points = tuple(
        item
        for item in task.risk_points
        if (
            item.risk_point_id in scope.returned_risk_point_ids
            or item.hypothesis_id in scope.hypothesis_ids
            or _point_primary_for_scope(item, hypothesis_primary)
            in scope.allowed_primary_categories
        )
    )
    return replace(
        task,
        risk_hypotheses=hypotheses,
        risk_points=points,
    )


def _has_required_work(task: AssessmentTaskView) -> bool:
    return any(
        item.status == HypothesisStatus.PENDING
        for item in task.risk_hypotheses
    ) or any(
        item.status == RiskPointStatus.RETURNED
        for item in task.risk_points
    )


def _point_primary_for_scope(
    point: Any,
    hypothesis_primary: dict[str, str],
) -> str:
    """为同组查重投影解析风险点；存量自由文本按历史规则归入其他组。"""

    if point.hypothesis_id:
        primary = hypothesis_primary.get(point.hypothesis_id)
        if primary is not None:
            return primary
    return primary_for_risk_type(str(point.risk_type)) or "其他重大风险"
