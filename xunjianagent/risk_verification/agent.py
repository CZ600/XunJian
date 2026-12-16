"""通过真实 AgentScope 模型运行风险验证阶段主 Agent。"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from pathlib import Path
from time import perf_counter
from typing import Any, Literal

from agentscope.agent import Agent, ReActConfig
from agentscope.state import AgentState
from agentscope.tool import Toolkit

from xunjianagent.config import RuntimeConfig
from xunjianagent.agent_runtime import (
    AgentRunLifecycle,
    build_chat_model,
    build_safe_middlewares,
    drain_async_client_cleanup,
    emit_observation,
    message_text,
)
from xunjianagent.evolution.injection import (
    INJECTION_STAGE_VERIFICATION,
    build_injection,
)
from xunjianagent.middlewares import (
    CallSequenceAllocator,
    RawAgentRecordSink,
)
from xunjianagent.risk_verification.prompts import (
    SYSTEM_PROMPT,
    subagent_system_prompt,
    workflow_message,
)
from xunjianagent.risk_verification.tools import (
    READ_ONLY_TOOLS,
    SUBMISSION_TOOL_NAMES,
    build_tools,
)
from xunjianagent.risk_verification.types import (
    ACTOR,
    AgentRunEvent,
    LiveRiskVerificationSummary,
    MAIN_AGENT_NAME,
    RiskVerificationScope,
)
from xunjianagent.session_diagnostics import (
    observe_session_outcome,
    retry_guidance,
)
from xunjianagent.sources import TocIndexTool
from xunjianagent.tools.context import (
    CompanyEntryAccess,
    RiskSourceAccess,
    SourceLedgerAgentState,
    new_source_ledger_state,
    replay_read_ledger,
    tool_context,
)
from xunjianagent.tools.inquiry_prediction import (
    build_quantitative_assessment_view,
    run_quantitative_prediction,
)
from xunjianagent.tools.skill_loading import ReferenceIncludingSkillLoader
from xunjianagent.workflow import (
    AssessmentTaskView,
    AgentStateRecovery,
    HypothesisStatus,
    RiskPointStatus,
    RiskVerificationCommand,
    RiskVerificationCommitter,
    QuantitativeAssessmentCommitter,
    WorkflowStateError,
)


# 旧调用点仍可能传入 preview_skill；风险验证不再依赖该历史 Skill。
DEFAULT_PREVIEW_SKILL: Path | None = None
_CHECKPOINT_LABELS = {
    "business_submission": "业务提交",
    "agent_reply": "Agent 回复",
}
CheckpointSafePoint = Literal["business_submission", "agent_reply"]


class LiveRiskVerificationAgent:
    """一次执行可处理一个受控范围的真实风险验证主 Agent。"""

    agent_state_key = MAIN_AGENT_NAME

    def __init__(
        self,
        *,
        config: RuntimeConfig,
        toc_index_tool: TocIndexTool | None = None,
        preview_skill: Path | None = DEFAULT_PREVIEW_SKILL,
        observe: Callable[[AgentRunEvent], None] | None = None,
        record_agent_conversation: RawAgentRecordSink | None = None,
        call_sequence: CallSequenceAllocator | None = None,
        agent_factory: Callable[..., Any] = Agent,
        tracing_middleware_factory: Callable[..., Any] | None = None,
        lgbm_model_dir: Path | None = None,
        lgbm_feature_csv_path: Path | None = None,
        save_quantitative_assessment: QuantitativeAssessmentCommitter | None = None,
        agent_name: str = MAIN_AGENT_NAME,
        agent_state_key: str | None = None,
        scope: RiskVerificationScope | None = None,
        category_skill: Path | None = None,
        category_skills: tuple[Path, ...] = (),
        prefetch_quantitative: bool = True,
        execution_attempt: int = 1,
    ) -> None:
        self._config = config
        self._toc_index_tool = toc_index_tool
        del preview_skill
        self._observe_callback = observe
        self._record_agent_conversation = record_agent_conversation
        self._call_sequence = call_sequence or CallSequenceAllocator()
        self._agent_factory = agent_factory
        self._tracing_middleware_factory = tracing_middleware_factory
        self._lgbm_model_dir = lgbm_model_dir
        self._lgbm_feature_csv_path = lgbm_feature_csv_path
        self._save_quantitative_assessment = save_quantitative_assessment
        self.agent_state_key = agent_state_key or agent_name
        self._agent_name = agent_name
        self._scope = scope
        self._category_skill = (
            Path(category_skill)
            if category_skill is not None
            else None
        )
        self._category_skills = tuple(
            Path(path) for path in category_skills
        )
        self._prefetch_quantitative_enabled = prefetch_quantitative
        if execution_attempt < 1:
            raise ValueError("Agent 执行序号必须为正整数")
        self.last_summary: LiveRiskVerificationSummary | None = None
        self.agent_name = self._agent_name
        # 上一轮零提交会话的根因;同实例重跑时转化为 workflow_message
        # 中的针对性引导,成功提交后清空。跨进程恢复时自然缺失。
        self._last_zero_submission_cause: str | None = None
        # 每次重试都是新的 Agent 实例；协调器在构造实例时注入逻辑 Agent
        # 的执行序号，生命周期事件因此能连续标识同一 scope 的执行。
        self._run_attempt = execution_attempt - 1

    def set_execution_attempt(self, execution_attempt: int) -> None:
        """为协调器注入当前逻辑 Agent 的执行序号。"""

        if execution_attempt < 1:
            raise ValueError("Agent 执行序号必须为正整数")
        self._run_attempt = execution_attempt - 1

    def run(
        self,
        task: AssessmentTaskView,
        submit: RiskVerificationCommitter,
    ) -> None:
        """运行一次主 Agent；成功的单风险提交立即成为权威业务状态。"""

        self.last_summary = asyncio.run(self._run(task, submit))

    def run_with_recovery(
        self,
        task: AssessmentTaskView,
        submit: RiskVerificationCommitter,
        recovery: AgentStateRecovery,
    ) -> None:
        """恢复兼容快照；不可用时以权威业务状态重建本次现场。"""

        self.last_summary = asyncio.run(
            self._run(task, submit, recovery=recovery),
        )

    async def _run(
        self,
        task: AssessmentTaskView,
        submit: RiskVerificationCommitter,
        recovery: AgentStateRecovery | None = None,
    ) -> LiveRiskVerificationSummary:
        hypotheses = tuple(
            item for item in task.risk_hypotheses
            if item.status == HypothesisStatus.PENDING
        )
        returned_points = tuple(
            item for item in task.risk_points
            if item.status == RiskPointStatus.RETURNED
        )
        if self._scope is not None:
            hypotheses = tuple(
                item
                for item in hypotheses
                if item.hypothesis_id in self._scope.hypothesis_ids
            )
            returned_points = tuple(
                item
                for item in returned_points
                if item.risk_point_id in self._scope.returned_risk_point_ids
            )
        if not hypotheses and not returned_points:
            raise WorkflowStateError(f"{self._agent_name} 没有可处理的风险")

        # 前置确定性调用（编排②）：量化评估必达报告阶段，不依赖 Agent
        # 是否自主调用 predict 工具；工具保留供 Agent 随时复算（upsert 幂等）。
        if self._prefetch_quantitative_enabled:
            self._prefetch_quantitative_assessment(task)

        agent_state, company_entry_access = self._restore_agent_state(recovery)
        risk_source_access = replay_read_ledger(agent_state)
        if agent_state.read_source_ids:
            self._observe(
                "recovery",
                "read_ledger_replayed",
                f"已回放 {len(agent_state.read_source_ids)} 项已读公司内容项来源。",
            )
        agent_holder: dict[str, Any] = {}

        def submit_and_checkpoint(
            submission: RiskVerificationCommand,
        ) -> AssessmentTaskView:
            persisted = submit(submission)
            agent = agent_holder.get("agent")
            if agent is not None:
                self._save_agent_state(
                    recovery,
                    agent.state,
                    safe_point="business_submission",
                    read_ledger=risk_source_access,
                    entry_access=company_entry_access,
                )
            return persisted

        context_holder: dict[str, Any] = {}

        def complete_scope() -> None:
            context = context_holder["context"]
            self._assert_scope_settled(context.task)
            context.completion_requested = True
            self._observe(
                "submission",
                "complete_risk_verification",
                f"{self._agent_name} 已主动完成当前核查范围。",
            )

        with tool_context(
            task=task,
            risk_points=returned_points,
            toc_index=self._toc_index_tool,
            submit=submit_and_checkpoint,
            actor=ACTOR,
            agent_factory=self._agent_factory,
            model_factory=self._model,
            middlewares_factory=self._safe_middlewares,
            observe=self._observe,
            risk_source_access=risk_source_access,
            company_entry_access=company_entry_access,
            submitted_risk_point_ids=[],
            completed_hypothesis_ids=[],
            launch_had_required_work=True,
            subagent_tools=READ_ONLY_TOOLS,
            subagent_system_prompt=subagent_system_prompt,
            subagent_skill_paths=self._skill_paths(),
            main_agent_name=self._agent_name,
            save_quantitative_assessment=self._save_quantitative_assessment,
            risk_verification_scope=self._scope,
            complete_risk_verification_scope=complete_scope,
        ) as context:
            context_holder["context"] = context
            toolkit = Toolkit(
                tools=build_tools(self._lgbm_model_dir, self._lgbm_feature_csv_path),
                skills_or_loaders=[
                    ReferenceIncludingSkillLoader(path)
                    for path in self._skill_paths()
                ],
            )
            self._observe(
                "subagent",
                "create_subagent",
                "名称、角色、任务和模型由主 Agent 调用时决定；不授予提交权。",
            )
            for skill_path in self._skill_paths():
                self._observe(
                    "skill",
                    skill_path.name,
                    "已由 AgentScope Toolkit 发现，可通过 Skill 工具加载。",
                )
            self._observe(
                "agent",
                self._agent_name,
                f"本次有 {len(hypotheses)} 项待验证假设、"
                f"{len(returned_points)} 项已打回风险点。",
            )
            self._run_attempt += 1
            lifecycle = AgentRunLifecycle(
                self._agent_name,
                45,
                self._run_attempt,
                self._observe,
            )
            lifecycle.start()
            agent = None
            reply = None
            try:
                # 记忆注入（只读参考）：按当前任务已有风险点与假设的归一目录
                # 标签筛选相关教训；lessons.json 缺失时注入块为空串。
                from xunjianagent.risk_hypothesis.risk_prior import normalize_tag_name

                tag_keys = {
                    normalize_tag_name(item.risk_type or "")
                    for item in (*task.risk_points, *task.risk_hypotheses)
                }
                tag_keys.discard("")
                memory_injection = build_injection(
                    stage=INJECTION_STAGE_VERIFICATION,
                    tag_keys=tag_keys,
                )
                self._observe(
                    "memory",
                    "lessons_injected",
                    f"风险验证阶段注入记忆条目 {len(memory_injection.injected)} 条。",
                    {"lessons": [dict(item) for item in memory_injection.injected]},
                )
                agent = self._agent_factory(
                    name=self._agent_name,
                    system_prompt=SYSTEM_PROMPT + memory_injection.block,
                    model=self._model(),
                    toolkit=toolkit,
                    middlewares=self._safe_middlewares(),
                    state=agent_state,
                    # 工具箱含公司材料浏览/搜索/读取 + 预测工具 + Subagent + 提交，
                    # 单轮需"调预测→读原文→拆主张→逐项提交"覆盖多项风险；
                    # 30 轮在挂载预测工具后偶发不够用（轮次被工具调用挤占），
                    # 提高到 45 轮留出提交预算，避免单轮零提交导致阶段推进失败。
                    react_config=ReActConfig(max_iters=45),
                )
                agent_holder["agent"] = agent
                reply = await agent.reply(
                    workflow_message(
                        task,
                        scope=self._scope,
                        retry_note=retry_guidance(
                            self._last_zero_submission_cause,
                        ),
                    ),
                )
                had_submissions = bool(
                    context.submitted_risk_point_ids
                    or context.completed_hypothesis_ids,
                )
                zero_submission = observe_session_outcome(
                    reply,
                    agent.state,
                    had_submissions=had_submissions,
                    submission_tool_names=SUBMISSION_TOOL_NAMES,
                    agent_name=self._agent_name,
                    emit=self._observe,
                )
                self._last_zero_submission_cause = (
                    zero_submission.cause if zero_submission is not None else None
                )
                has_entry_handles = company_entry_access.has_entries
                # 零提交会话按诊断分流保存对话现场，避免纯空转污染重试；
                # 但已成功返回的内容项账本必须独立保留，保证重试无需重读。
                if had_submissions or risk_source_access.read_source_ids or has_entry_handles or (
                    zero_submission is not None
                    and zero_submission.should_persist_state
                ):
                    self._save_agent_state(
                        recovery,
                        agent.state,
                        safe_point="agent_reply",
                        read_ledger=risk_source_access,
                        entry_access=company_entry_access,
                    )
            except BaseException as error:
                # 读取账本独立于零提交诊断：即使本轮尚未成功提交，
                # 只要已经返回过内容项，就先把当前 AgentState 与账本
                # 一并固化，确保中断/异常后的同一执行范围无需重复读取。
                if agent is not None and (
                    risk_source_access.read_source_ids
                    or company_entry_access.has_entries
                ):
                    self._save_agent_state(
                        recovery,
                        agent.state,
                        safe_point="agent_reply",
                        read_ledger=risk_source_access,
                        entry_access=company_entry_access,
                    )
                lifecycle.finish(
                    agent=agent,
                    reply=reply,
                    submission_count=(
                        len(context.submitted_risk_point_ids)
                        + len(context.completed_hypothesis_ids)
                    ),
                    error=error,
                )
                raise
            else:
                lifecycle.finish(
                    agent=agent,
                    reply=reply,
                    submission_count=(
                        len(context.submitted_risk_point_ids)
                        + len(context.completed_hypothesis_ids)
                    ),
                )
        await drain_async_client_cleanup()

        summary = LiveRiskVerificationSummary(
            agent_name=self._agent_name,
            visible_hypothesis_ids=tuple(
                item.hypothesis_id for item in hypotheses
            ),
            visible_returned_risk_point_ids=tuple(
                item.risk_point_id for item in returned_points
            ),
            submitted_risk_point_ids=tuple(context.submitted_risk_point_ids),
            response=message_text(reply),
            completion_requested=bool(
                getattr(context, "completion_requested", False),
            ),
        )
        self._observe(
            "agent",
            self._agent_name,
            f"本次提交 {len(context.submitted_risk_point_ids)} 个风险点。",
        )
        return summary

    def _skill_paths(self) -> tuple[Path, ...]:
        paths: list[Path] = []
        for path in (self._category_skill, *self._category_skills):
            if path is not None and path not in paths:
                paths.append(path)
        return tuple(paths)

    def _assert_scope_settled(self, task: AssessmentTaskView) -> None:
        """完成工具的局部门禁：只检查当前主 Agent 负责的对象。"""

        scope = self._scope
        if scope is None:
            pending = any(
                item.status == HypothesisStatus.PENDING
                for item in task.risk_hypotheses
            )
            returned = any(
                item.status == RiskPointStatus.RETURNED
                for item in task.risk_points
            )
        else:
            pending = any(
                item.status == HypothesisStatus.PENDING
                and item.hypothesis_id in scope.hypothesis_ids
                for item in task.risk_hypotheses
            )
            returned = any(
                item.status == RiskPointStatus.RETURNED
                and item.risk_point_id in scope.returned_risk_point_ids
                for item in task.risk_points
            )
        if pending or returned:
            raise WorkflowStateError(
                "当前核查范围仍有 pending 风险假设或 returned 风险点，不能完成",
            )

    # ---- 量化评估前置调用（编排②） ----

    def prefetch_quantitative_assessment(
        self,
        task: AssessmentTaskView,
    ) -> None:
        """在无需启动风险验证 Agent 时执行同一量化评估前置。"""
        self._prefetch_quantitative_assessment(task)

    def _prefetch_quantitative_assessment(
        self,
        task: AssessmentTaskView,
    ) -> None:
        """前置确定性预测并落库任务级量化评估；失败单路降级不阻塞验证。

        报告阶段的定量一致性说明依赖量化评估必达；此前落库挂在 Agent
        自主调用 predict 工具上，Agent 不调用则报告只能声明"本轮未提供
        量化评估"。现改为阶段启动时按任务基准报告期确定性执行并直接
        落库，预测工具仍保留供 Agent 随时复算（upsert 幂等覆盖）。
        """
        started_at = perf_counter()
        if not self._lgbm_model_dir or not self._lgbm_feature_csv_path:
            self._observe(
                "lgbm",
                "quantitative_prefetch_skip",
                "LightGBM 路径未配置，跳过量化评估前置预测。",
                {"duration_seconds": perf_counter() - started_at},
            )
            return
        if self._save_quantitative_assessment is None:
            self._observe(
                "lgbm",
                "quantitative_prefetch_skip",
                "未接入量化评估保存接缝，跳过前置预测。",
            )
            return
        if task.benchmark_year is None:
            self._observe(
                "lgbm",
                "quantitative_prefetch_skip",
                "任务未固化基准报告期（披露年），无法对齐量化预测，已跳过。",
            )
            return
        report_type = task.benchmark_report_type or "年报"
        # 预测耗时长（加载模型 + 特征计算），先发"开始"观测事件，避免前端
        # 运行追踪在十几秒内毫无动静而误以为卡住；完成/失败由后续观测收尾。
        self._observe(
            "lgbm",
            "quantitative_prefetch_started",
            "LightGBM 正在计算问询概率，请稍候。",
            {
                "company_code": task.company_code,
                "report_type": report_type,
                "disclosure_year": task.benchmark_year,
            },
        )
        result = run_quantitative_prediction(
            task.company_code,
            model_dir=self._lgbm_model_dir,
            feature_csv_path=self._lgbm_feature_csv_path,
            report_type=report_type,
            disclosure_year=task.benchmark_year,
        )
        if not result.get("ok"):
            errors = result.get("errors", [])
            error_type = errors[0].get("type", "unknown") if errors else "unknown"
            message = errors[0].get("msg", "未知错误") if errors else "未知错误"
            name = (
                "quantitative_prefetch_no_data"
                if error_type == "company_not_found"
                else "quantitative_prefetch_fail"
            )
            self._observe(
                "lgbm",
                name,
                f"量化评估前置预测未产出：{message}",
                {
                    "error_type": error_type,
                    "duration_seconds": perf_counter() - started_at,
                },
            )
            return
        assessment = build_quantitative_assessment_view(report_type, result)
        if assessment is None:
            self._observe(
                "lgbm",
                "quantitative_prefetch_fail",
                "预测结果缺少 predictions，未落库量化评估。",
            )
            return
        try:
            self._save_quantitative_assessment(task.task_id, assessment)
        except Exception as error:
            self._observe(
                "lgbm",
                "quantitative_prefetch_save_failed",
                (
                    f"量化评估落库失败（{type(error).__name__}: {error}），"
                    "验证阶段继续。"
                ),
            )
            return
        top_names = [
            feature.cn_name
            for feature in assessment.top_features[:3]
        ]
        self._observe(
            "lgbm",
            "quantitative_prefetch_done",
            (
                f"量化评估已落库：问询概率 {assessment.probability:.4f}"
                f"（阈值 {assessment.threshold:.4f}，"
                f"预测 {assessment.prediction}），top-3: {top_names}。"
            ),
            {
                "company_code": task.company_code,
                "report_type": report_type,
                "probability": assessment.probability,
                "threshold": assessment.threshold,
                "prediction": assessment.prediction,
                "benchmark_date": assessment.benchmark_date,
                "duration_seconds": perf_counter() - started_at,
            },
        )

    def _restore_agent_state(
        self,
        recovery: AgentStateRecovery | None,
    ) -> tuple[SourceLedgerAgentState, CompanyEntryAccess]:
        if recovery is None or recovery.state_json is None:
            state = new_source_ledger_state()
            return state, CompanyEntryAccess.from_snapshot(
                state.company_entry_handle_registry,
            )
        try:
            raw_state = json.loads(recovery.state_json)
            if not isinstance(raw_state, dict) or (
                "company_entry_handle_registry" not in raw_state
            ):
                raise ValueError("AgentState 缺少公告条目句柄注册表")
            state = SourceLedgerAgentState.model_validate_json(
                recovery.state_json,
            )
            entry_access = CompanyEntryAccess.from_snapshot(
                state.company_entry_handle_registry,
            )
        except Exception as error:
            self._observe(
                "recovery",
                "business_state_fallback",
                (
                    "AgentState 快照无法读取"
                    f"（{type(error).__name__}），按权威业务状态重建。"
                ),
            )
            state = new_source_ledger_state()
            return state, CompanyEntryAccess.from_snapshot(
                state.company_entry_handle_registry,
            )
        self._observe(
            "recovery",
            "agent_state_restored",
            (
                f"已恢复业务修订号 {recovery.business_revision} "
                "对应的 Agent 对话和执行现场。"
            ),
        )
        return state, entry_access

    def _save_agent_state(
        self,
        recovery: AgentStateRecovery | None,
        state: AgentState,
        *,
        safe_point: CheckpointSafePoint,
        read_ledger: RiskSourceAccess | None = None,
        entry_access: CompanyEntryAccess | None = None,
    ) -> None:
        if recovery is None:
            return
        safe_point_label = _CHECKPOINT_LABELS[safe_point]
        try:
            state_data = state.model_dump()
            if read_ledger is not None:
                state_data[
                    "content_item_source_ledger_version"
                ] = 1
                state_data["read_source_ids"] = set(
                    read_ledger.read_source_ids,
                )
            if entry_access is not None:
                state_data["company_entry_handle_registry"] = (
                    entry_access.snapshot()
                )
            if read_ledger is not None or entry_access is not None:
                state = SourceLedgerAgentState.model_validate(state_data)
            state_json = state.model_dump_json()
            revision = recovery.save(
                state_json,
                safe_point,
            )
        except Exception as error:
            self._observe(
                "checkpoint",
                "agent_state_save_failed",
                (
                    f"{safe_point_label}后快照保存失败"
                    f"（{type(error).__name__}），业务状态不受影响。"
                ),
            )
            return
        self._observe(
            "checkpoint",
            "agent_state_saved",
            f"{safe_point_label}后已保存业务修订号 {revision} 的快照。",
        )

    def _model(self, model_name: str | None = None) -> Any:
        return build_chat_model(
            self._config,
            model_name=model_name,
        )

    def _safe_middlewares(self) -> list[Any]:
        return build_safe_middlewares(
            record_agent_conversation=self._record_agent_conversation,
            call_sequence=self._call_sequence,
            workflow_phase="risk_verification",
            observe=self._observe,
            tracing_middleware_factory=self._tracing_middleware_factory,
            tracing_failure_suffix="业务执行继续。",
        )

    def _observe(
        self,
        category: str,
        name: str,
        summary: str,
        details: dict[str, Any] | None = None,
    ) -> None:  # 用来向观测者传递实时状态，和程序本身的功能无关
        emit_observation(
            self._observe_callback,
            category,
            name,
            summary,
            details,
        )
