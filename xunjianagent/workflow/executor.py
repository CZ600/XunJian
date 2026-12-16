"""状态驱动的研判工作流。

本模块的公开入口是 :class:`AssessmentTaskExecutor`。阶段行为可以提出结构化
提交请求，但只有执行器中的受控提交才能校验并改变权威业务状态。
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from typing import Any, cast
from uuid import uuid4

from xunjianagent.logging_config import get_logger
from xunjianagent.runtime_observation import RuntimeObservation
from xunjianagent.workflow.script_report import ScriptReportGenerationAdapter
from xunjianagent.workflow.agent_retry import (
    MAX_AGENT_EXECUTIONS,
    AgentRetryExhausted,
    run_with_agent_retries,
)

_LOGGER = get_logger("workflow")

from xunjianagent.workflow.storage import SQLiteWorkflowStorage
from xunjianagent.workflow.types import (
    AssessmentTaskSummaryView,
    AssessmentTaskView,
    ComprehensiveJudgmentSubmission,
    EvidenceTracingRunner,
    ExecutionCondition,
    HypothesisSubmission,
    HypothesisSubmissionCommitter,
    HypothesisStatus,
    RecoverableRiskHypothesisRunner,
    RecoverableRiskVerificationRunner,
    ReportGenerationRunner,
    RiskHypothesisRunner,
    RiskHypothesisCommand,
    RiskHypothesisCompletion,
    RiskHypothesisDiscard,
    RiskHypothesisSkip,
    RiskHypothesisPhaseCompletion,
    RiskPointReviewSubmission,
    RiskPointStatus,
    RiskPointSubmission,
    RiskVerificationCommand,
    RiskVerificationCompletion,
    RiskVerificationRunner,
    RiskHypothesisInput,
    HypothesisSubmissionResult,
    WorkflowPhase,
    WorkflowStateError,
)


class AssessmentTaskExecutor:
    """创建、执行和读取研判任务的最高层接口。"""

    def __init__(
        self,
        *,
        state_database: Path,
        reports_directory: Path,
        risk_hypothesis_runner: (
            RiskHypothesisRunner
            | RecoverableRiskHypothesisRunner
            | None
        ) = None,
        risk_verification_runner: (
            RiskVerificationRunner
            | RecoverableRiskVerificationRunner
            | None
        ) = None,
        evidence_tracing_runner: EvidenceTracingRunner | None = None,
        report_generation_runner: ReportGenerationRunner | None = None,
        script_report_generation_runner: ScriptReportGenerationAdapter | None = None,
        observe: Callable[[RuntimeObservation], None] | None = None,
        check_cancelled: Callable[[], None] | None = None,
        benchmark_resolver: (
            Callable[[str, str], int | None] | None
        ) = None,
        quantitative_assessment_prefetch: (
            Callable[[AssessmentTaskView], None] | None
        ) = None,
        workflow_phase_callback: Callable[[WorkflowPhase], None] | None = None,
        agent_max_idle_attempts: int = 3,
    ) -> None:
        if agent_max_idle_attempts < 1:
            raise ValueError("Agent 连续无进展次数必须为正整数")
        self._reports_directory = Path(reports_directory)
        self._risk_hypothesis_runner = risk_hypothesis_runner
        self._risk_verification_runner = risk_verification_runner
        self._evidence_tracing_runner = evidence_tracing_runner
        self._report_generation_runner = report_generation_runner
        self._script_report_generation_runner = (
            script_report_generation_runner
            or ScriptReportGenerationAdapter()
        )
        self._observe_callback = observe
        self._check_cancelled_callback = check_cancelled
        self._storage = SQLiteWorkflowStorage(state_database)
        self._benchmark_resolver = benchmark_resolver
        self._quantitative_assessment_prefetch = quantitative_assessment_prefetch
        self._workflow_phase_callback = workflow_phase_callback
        self._agent_max_idle_attempts = agent_max_idle_attempts
        self._max_agent_executions = MAX_AGENT_EXECUTIONS
        self._stage_attempts: dict[tuple[str, str], int] = defaultdict(int)

    def create_task(
        self,
        *,
        company_code: str,
        company_name: str,
        risk_hypotheses: list[RiskHypothesisInput],
        benchmark_report_type: str = "年报",
        benchmark_year: int | None = None,
    ) -> AssessmentTaskView:
        # 允许空集合：风险假设阶段空起步
        if risk_hypotheses:
            hypothesis_ids = [item.hypothesis_id for item in risk_hypotheses]
            if len(hypothesis_ids) != len(set(hypothesis_ids)):
                raise ValueError("同一研判任务中的风险假设编号不能重复")
        # 基准报告期：调用方未指定披露年时，用文档库解析器固化默认值
        # （默认最新一期年报的披露年），保证语义研判与量化预测同一期。
        if benchmark_year is None and self._benchmark_resolver is not None:
            benchmark_year = self._benchmark_resolver(
                company_code,
                benchmark_report_type,
            )
        task = self._storage.create_task(
            company_code=company_code,
            company_name=company_name,
            risk_hypotheses=risk_hypotheses,
            benchmark_report_type=benchmark_report_type,
            benchmark_year=benchmark_year,
        )
        _LOGGER.info(
            "创建研判任务 task_id=%s company=%s risk_hypotheses=%d benchmark=%s/%s",
            task.task_id,
            company_code,
            len(risk_hypotheses),
            benchmark_report_type,
            benchmark_year,
        )
        return task

    def get_task(self, task_id: str) -> AssessmentTaskView:
        task = self._storage.get_task(task_id)
        # 存量任务惰性回填：未固化基准（如升级前创建的任务）时按文档库
        # 最新报告现场解析填充，不写库；无解析器则保持原值，由工具层显式报错。
        if task.benchmark_year is None and self._benchmark_resolver is not None:
            benchmark_year = self._benchmark_resolver(
                task.company_code,
                task.benchmark_report_type,
            )
            if benchmark_year is not None:
                task = replace(task, benchmark_year=benchmark_year)
        return task

    def list_tasks(
        self,
        *,
        archived: bool = False,
    ) -> tuple[AssessmentTaskView, ...]:
        """列出未归档或已归档的持久化研判任务，供服务层读取。"""

        return self._storage.list_tasks(archived=archived)

    def list_task_summaries(
        self,
        *,
        archived: bool = False,
    ) -> tuple[AssessmentTaskSummaryView, ...]:
        """列出未归档或已归档研判任务的极简概要，供列表页读取。"""

        return self._storage.list_task_summaries(archived=archived)

    def archive_task(
        self,
        task_id: str,
        *,
        reason: str = "用户从任务工作台归档任务。",
        actor: str = "api_user",
    ) -> AssessmentTaskView:
        """软归档任务，同时保留业务数据、审计和报告。"""

        return self._storage.archive_task(
            task_id,
            reason=reason,
            actor=actor,
        )

    def interrupt(
        self,
        task_id: str,
        *,
        reason: str,
        actor: str = "api_user",
    ) -> AssessmentTaskView:
        """记录合作式中断；已经提交的业务进度保持不变。"""

        self._storage.record_interruption(
            task_id,
            reason=reason,
            actor=actor,
        )
        return self.get_task(task_id)

    def run_next(self, task_id: str) -> AssessmentTaskView:
        try:
            return self._run_next(task_id)
        except Exception as error:
            try:
                phase = self.get_task(task_id).workflow_phase.value
            except Exception:
                phase = "unknown"
            self._observe_workflow_failure(task_id, phase, error)
            raise

    def _run_next(self, task_id: str) -> AssessmentTaskView:
        self._check_cancelled()
        task = self.get_task(task_id)
        if task.workflow_phase == WorkflowPhase.COMPLETED:
            return task
        if (
            task.workflow_phase == WorkflowPhase.RISK_HYPOTHESIS
            and self._risk_hypothesis_runner is None
        ):
            raise WorkflowStateError("研判任务执行缺少风险假设阶段行为")
        if (
            task.workflow_phase == WorkflowPhase.RISK_VERIFICATION
            and self._risk_verification_runner is None
            and self._has_required_risk_verification_work(task)
        ):
            raise WorkflowStateError("研判任务执行缺少风险验证阶段行为")
        if (
            task.workflow_phase == WorkflowPhase.EVIDENCE_TRACING
            and self._evidence_tracing_runner is None
        ):
            raise WorkflowStateError(
                "研判任务执行缺少 evidence_tracing 阶段行为",
            )
        if (
            task.workflow_phase == WorkflowPhase.REPORT_GENERATION
            and task.comprehensive_judgment is None
            and self._report_generation_runner is None
        ):
            raise WorkflowStateError(
                f"研判任务执行缺少 {task.workflow_phase.value} 阶段行为",
            )
        if task.execution_condition == ExecutionCondition.RUNNING:
            self._set_execution_condition(
                task_id,
                ExecutionCondition.RETRYABLE_FAILURE,
            )
            _LOGGER.warning(
                "任务 %s 检测到中断执行（修订号 %s），重试当前阶段。",
                task_id,
                task.revision,
            )
            self._observe(
                "retry",
                "interrupted_execution_retried",
                (
                    f"发现业务修订号 {task.revision} 的中断执行，"
                    "保留工作流阶段和已提交风险进度后重试。"
                ),
                details={
                    "task_id": task_id,
                    "phase": task.workflow_phase.value,
                    "revision": task.revision,
                    "reason": "interrupted_execution",
                },
            )
        elif task.execution_condition == ExecutionCondition.RETRYABLE_FAILURE:
            self._observe(
                "retry",
                "retryable_failure_retried",
                (
                    f"从 {task.workflow_phase.value} 阶段的可重试异常继续，"
                    f"当前业务修订号 {task.revision}。"
                ),
                details={
                    "task_id": task_id,
                    "phase": task.workflow_phase.value,
                    "revision": task.revision,
                    "reason": "retryable_failure",
                },
            )
        self._set_execution_condition(task_id, ExecutionCondition.RUNNING)
        entered_phase: WorkflowPhase
        stage_run_id: str | None = None
        stage_started_at: float | None = None
        phase_attempt: int | None = None
        try:
            self._check_cancelled()
            task = self.get_task(task_id)
            entered_phase = task.workflow_phase
            self._set_workflow_phase_context(entered_phase)
            stage_key = (task_id, entered_phase.value)
            self._stage_attempts[stage_key] += 1
            phase_attempt = self._stage_attempts[stage_key]
            stage_run_id = uuid4().hex
            stage_started_at = perf_counter()
            self._observe(
                "workflow",
                "workflow_stage_started",
                f"开始执行 {entered_phase.value} 阶段。",
                details={
                    "task_id": task_id,
                    "phase": entered_phase.value,
                    "stage_run_id": stage_run_id,
                    "phase_attempt": phase_attempt,
                    "revision": task.revision,
                },
            )
            if task.workflow_phase == WorkflowPhase.RISK_HYPOTHESIS:
                self._run_risk_hypothesis(task)
            elif task.workflow_phase == WorkflowPhase.RISK_VERIFICATION:
                self._run_risk_verification(task)
            elif task.workflow_phase == WorkflowPhase.EVIDENCE_TRACING:
                self._run_evidence_tracing(task)
            elif task.workflow_phase == WorkflowPhase.REPORT_GENERATION:
                self._generate_report(task)
            else:
                raise WorkflowStateError(
                    f"无法运行未知工作流阶段：{task.workflow_phase}",
                )
            self._check_cancelled()
            after_stage = self.get_task(task_id)
            if (
                after_stage.workflow_phase == entered_phase
                and after_stage.revision == task.revision
            ):
                self._observe(
                    "workflow",
                    "stage_zero_progress",
                    f"{entered_phase.value} 阶段执行返回但未产生业务进展。",
                    details={
                        "task_id": task_id,
                        "phase": entered_phase.value,
                        "revision": task.revision,
                    },
                )
                raise WorkflowStateError(
                    f"{entered_phase.value} 阶段执行返回但未产生业务进展",
                )
            self._set_execution_condition(
                task_id,
                ExecutionCondition.READY,
            )
            self._check_cancelled()
        except BaseException as error:
            if stage_run_id is not None and stage_started_at is not None:
                self._observe(
                    "workflow",
                    "workflow_stage_finished",
                    f"{task.workflow_phase.value} 阶段本次执行失败。",
                    details={
                        "task_id": task_id,
                        "phase": task.workflow_phase.value,
                        "stage_run_id": stage_run_id,
                        "phase_attempt": phase_attempt,
                        "status": "failed",
                        "duration_seconds": perf_counter() - stage_started_at,
                        "error_type": type(error).__name__,
                        "error_message": str(error),
                    },
                )
            if not isinstance(error, Exception):
                raise
            self._set_execution_condition(
                task_id,
                ExecutionCondition.RETRYABLE_FAILURE,
            )
            _LOGGER.warning(
                "任务 %s 在 %s 阶段失败，已标记为可重试。",
                task_id,
                task.workflow_phase.value,
                exc_info=True,
            )
            raise

        after = self.get_task(task_id)
        assert stage_run_id is not None
        assert stage_started_at is not None
        self._observe(
            "workflow",
            "workflow_stage_finished",
            f"{entered_phase.value} 阶段本次执行完成。",
            details={
                "task_id": task_id,
                "phase": entered_phase.value,
                "stage_run_id": stage_run_id,
                "phase_attempt": phase_attempt,
                "status": "completed",
                "duration_seconds": perf_counter() - stage_started_at,
                "revision_before": task.revision,
                "revision_after": after.revision,
                "next_phase": after.workflow_phase.value,
            },
        )
        if after.workflow_phase != entered_phase:
            _LOGGER.info(
                "任务 %s 阶段转换 %s -> %s",
                task_id,
                entered_phase.value,
                after.workflow_phase.value,
            )
        return after

    def _set_workflow_phase_context(self, phase: WorkflowPhase) -> None:
        """把权威工作流阶段显式传给运行指标采集链路。"""

        if self._workflow_phase_callback is None:
            return
        try:
            self._workflow_phase_callback(phase)
        except Exception:
            # 指标链路属于运行追踪旁路，不能反向影响业务执行。
            _LOGGER.warning(
                "运行指标阶段上下文注入失败（phase=%s）",
                phase.value,
                exc_info=True,
            )

    def _prepare_agent_recovery(
        self,
        task_id: str,
        agent_state_key: str,
    ) -> Any:
        """读取最新业务修订并按兼容性决定是否恢复 AgentState。"""

        recovery = self._storage.prepare_agent_state_recovery(
            task_id=task_id,
            agent_state_key=agent_state_key,
        )
        if recovery.status.value != "compatible":
            self._observe(
                "recovery",
                "business_state_fallback",
                (
                    f"业务修订号 {recovery.business_revision}，"
                    f"快照修订号 {recovery.checkpoint_revision}。"
                ),
                details={
                    "task_id": task_id,
                    "agent_state_key": agent_state_key,
                },
            )
            _LOGGER.info(
                "任务 %s AgentState 快照不兼容（业务 %s/快照 %s），"
                "回退到权威业务状态重建。",
                task_id,
                recovery.business_revision,
                recovery.checkpoint_revision,
            )
        return recovery

    def run_to_completion(self, task_id: str) -> AssessmentTaskView:
        return self._run_with_boundary(task_id, target_phase=None)

    def run_until_phase_exit(
        self,
        task_id: str,
        target_phase: WorkflowPhase,
    ) -> AssessmentTaskView:
        """运行目标阶段，并在任务首次离开该阶段时返回。"""

        current = self.get_task(task_id)
        if current.workflow_phase != target_phase:
            error = WorkflowStateError(
                "任务当前阶段与运行边界不一致："
                f"当前为 {current.workflow_phase.value}，"
                f"目标为 {target_phase.value}",
            )
            self._observe_workflow_failure(
                task_id,
                current.workflow_phase.value,
                error,
            )
            raise error
        return self._run_with_boundary(task_id, target_phase=target_phase)

    def _run_with_boundary(
        self,
        task_id: str,
        *,
        target_phase: WorkflowPhase | None,
    ) -> AssessmentTaskView:
        for _ in range(100):
            self._check_cancelled()
            before = self.get_task(task_id)
            if before.workflow_phase == WorkflowPhase.COMPLETED:
                return before
            after = self.run_next(task_id)
            if (
                target_phase is not None
                and after.workflow_phase != target_phase
            ):
                return after
            # 每个阶段主 Agent 已在本次阶段执行内完成自己的恢复；到达这里
            # 只允许阶段成功推进，不能再由工作流执行器暗中原地重跑。
            if (
                after.workflow_phase == before.workflow_phase
                and after.revision == before.revision
            ):
                error = WorkflowStateError(
                    f"{after.workflow_phase.value} 阶段执行返回但未产生业务进展",
                )
                self._observe_workflow_failure(
                    task_id,
                    after.workflow_phase.value,
                    error,
                )
                raise error
            continue
        current = self.get_task(task_id)
        error = WorkflowStateError("工作流超过最大执行步数")
        self._observe_workflow_failure(
            task_id,
            current.workflow_phase.value,
            error,
        )
        raise error

    def _run_risk_hypothesis(self, task: AssessmentTaskView) -> None:
        """运行风险假设阶段；未完成的主 Agent 在阶段内独立恢复。"""

        runner = self._risk_hypothesis_runner
        if runner is None:
            raise WorkflowStateError("风险假设阶段未配置 runner")

        run_with_agent_retries(
            agent_name=getattr(runner, "agent_name", "风险假设主 Agent"),
            phase=WorkflowPhase.RISK_HYPOTHESIS.value,
            initial_task=task,
            execute_once=lambda current, execution: (
                self._run_risk_hypothesis_once(current, runner, execution)
            ),
            load_task=lambda: self.get_task(task.task_id),
            is_complete=lambda current: (
                current.workflow_phase != WorkflowPhase.RISK_HYPOTHESIS
            ),
            observe=self._observe,
            max_idle_attempts=self._agent_max_idle_attempts,
            max_executions=self._max_agent_executions,
        )

    def _run_risk_hypothesis_once(
        self,
        task: AssessmentTaskView,
        runner: RiskHypothesisRunner | RecoverableRiskHypothesisRunner,
        execution: int,
    ) -> None:
        _set_agent_execution_attempt(runner, execution)
        if isinstance(runner, RecoverableRiskHypothesisRunner):
            recovery = self._prepare_agent_recovery(
                task.task_id,
                runner.agent_state_key,
            )
            runner.run_with_recovery(
                task,
                lambda command: self._commit_hypothesis_command(
                    task.task_id,
                    command,
                ),
                recovery,
            )
            return
        cast(RiskHypothesisRunner, runner).run(
            task,
            lambda command: self._commit_hypothesis_command(
                task.task_id,
                command,
            ),
        )

    def _commit_hypothesis_command(
        self,
        task_id: str,
        command: RiskHypothesisCommand,
    ) -> AssessmentTaskView:
        """受控分发风险假设阶段命令（单条提交 / 显式阶段收口）。

        单条假设提交不推进阶段；阶段唯一出口是 RiskHypothesisPhaseCompletion，
        零条假设也可以收口。
        """
        self._check_cancelled()
        task = self.get_task(task_id)
        if task.workflow_phase != WorkflowPhase.RISK_HYPOTHESIS:
            raise WorkflowStateError("当前不在风险假设阶段")
        submission_result: HypothesisSubmissionResult | None = None
        if isinstance(command, HypothesisSubmission):
            submission_result = self._storage.commit_hypothesis_submission(
                task=task,
                submission=command,
            )
            submitted = self.get_task(task_id)
            self._observe(
                "business",
                "risk_status_changed",
                (
                    (
                        f"风险假设 {submission_result.hypothesis_id} "
                        f"{'已覆盖旧假设' if submission_result.action.value == 'updated' else '已生成'}，"
                        f"状态为 {HypothesisStatus.PENDING}。"
                    )
                ),
                details={
                    "task_id": task_id,
                    "hypothesis_id": submission_result.hypothesis_id,
                    "action": submission_result.action.value,
                    "from": (
                        HypothesisStatus.PENDING.value
                        if submission_result.action.value == "updated"
                        else None
                    ),
                    "to": HypothesisStatus.PENDING.value,
                    "revision": submitted.revision,
                },
            )
        elif isinstance(command, RiskHypothesisPhaseCompletion):
            self._storage.advance_risk_hypothesis_phase(
                task=task,
                actor=command.actor,
            )
        else:
            raise TypeError(f"未知风险假设命令：{type(command).__name__}")
        updated = self.get_task(task_id)
        if updated.workflow_phase != task.workflow_phase:
            pending_count = sum(
                1 for item in updated.risk_hypotheses
                if item.status == HypothesisStatus.PENDING
            )
            self._observe(
                "business",
                "workflow_phase_changed",
                (
                    "风险假设阶段完成，工作流进入风险验证；"
                    f"当前共 {pending_count} 条待验证风险。"
                ),
                details={
                    "task_id": task_id,
                    "from": task.workflow_phase.value,
                    "to": updated.workflow_phase.value,
                    "revision": updated.revision,
                },
            )
        return updated

    def _run_risk_verification(self, task: AssessmentTaskView) -> None:
        if not self._has_required_risk_verification_work(task):
            if self._quantitative_assessment_prefetch is not None:
                self._quantitative_assessment_prefetch(task)
            self._storage.advance_risk_verification(
                task=task,
                actor="assessment_task_executor",
            )
            return
        runner = self._risk_verification_runner
        if runner is None:
            raise WorkflowStateError("风险验证阶段未配置 runner")

        # 协调器内部拥有多个逻辑 Agent，必须在其内部按分组维护独立
        # 的恢复计数；执行器只负责阶段边界和阶段级失败。
        if getattr(runner, "handles_agent_retries", False):
            self._run_risk_verification_once(task, runner, 1)
            return

        run_with_agent_retries(
            agent_name=getattr(runner, "agent_name", "风险验证主 Agent"),
            phase=WorkflowPhase.RISK_VERIFICATION.value,
            initial_task=task,
            execute_once=lambda current, execution: (
                self._run_risk_verification_once(current, runner, execution)
            ),
            load_task=lambda: self.get_task(task.task_id),
            is_complete=lambda current: (
                current.workflow_phase != WorkflowPhase.RISK_VERIFICATION
                or not self._has_required_risk_verification_work(current)
            ),
            observe=self._observe,
            max_idle_attempts=self._agent_max_idle_attempts,
            max_executions=self._max_agent_executions,
        )
        # 普通单 Agent runner 可能遗漏显式收口；权威业务范围已经收敛时，
        # 执行器完成阶段转换，收口工具仍由真实 Agent 正常保留。
        latest = self.get_task(task.task_id)
        if (
            latest.workflow_phase == WorkflowPhase.RISK_VERIFICATION
            and not self._has_required_risk_verification_work(latest)
        ):
            if self._quantitative_assessment_prefetch is not None:
                self._quantitative_assessment_prefetch(latest)
            self._storage.advance_risk_verification(
                task=latest,
                actor="assessment_task_executor",
            )

    def _run_risk_verification_once(
        self,
        task: AssessmentTaskView,
        runner: (
            RiskVerificationRunner
            | RecoverableRiskVerificationRunner
        ),
        execution: int,
    ) -> None:
        _set_agent_execution_attempt(runner, execution)
        if isinstance(runner, RecoverableRiskVerificationRunner):
            recovery = self._prepare_agent_recovery(
                task.task_id,
                runner.agent_state_key,
            )
            runner.run_with_recovery(
                task,
                lambda command: self._commit_risk_verification_command(
                    task.task_id,
                    command,
                ),
                recovery,
            )
            return
        cast(RiskVerificationRunner, runner).run(
            task,
            lambda command: self._commit_risk_verification_command(
                task.task_id,
                command,
            ),
        )

    def _commit_risk_verification_command(
        self,
        task_id: str,
        command: RiskVerificationCommand,
    ) -> AssessmentTaskView:
        self._check_cancelled()
        task = self.get_task(task_id)
        if task.workflow_phase != WorkflowPhase.RISK_VERIFICATION:
            raise WorkflowStateError("当前不在风险验证阶段")
        if isinstance(command, RiskPointSubmission):
            self._storage.commit_risk_point_submission(task=task, submission=command)
        elif isinstance(command, RiskHypothesisCompletion):
            self._storage.complete_risk_hypothesis(task=task, command=command)
        elif isinstance(command, RiskHypothesisDiscard):
            self._storage.discard_risk_hypothesis(task=task, command=command)
        elif isinstance(command, RiskHypothesisSkip):
            self._storage.skip_risk_hypothesis(task=task, command=command)
        elif isinstance(command, RiskVerificationCompletion):
            self._storage.advance_risk_verification(
                task=task,
                actor=command.actor,
            )
        else:
            raise TypeError(f"未知风险验证命令：{type(command).__name__}")
        updated = self.get_task(task_id)
        if updated.revision != task.revision:
            self._observe(
                "business",
                "risk_point_state_changed",
                f"风险验证业务状态已提交；业务修订号 {updated.revision}。",
                details={
                    "task_id": task_id,
                    "revision": updated.revision,
                    "command": type(command).__name__,
                },
            )
        if updated.workflow_phase != task.workflow_phase:
            self._observe(
                "business",
                "workflow_phase_changed",
                (
                    f"工作流阶段从 {task.workflow_phase.value} 变更为 "
                    f"{updated.workflow_phase.value}；业务修订号 {updated.revision}。"
                ),
                details={
                    "task_id": task_id,
                    "from": task.workflow_phase.value,
                    "to": updated.workflow_phase.value,
                    "revision": updated.revision,
                },
            )
        return updated

    @staticmethod
    def _has_required_risk_verification_work(task: AssessmentTaskView) -> bool:
        return any(
            item.status == HypothesisStatus.PENDING
            for item in task.risk_hypotheses
        ) or any(
            item.status == RiskPointStatus.RETURNED
            for item in task.risk_points
        )

    def _run_evidence_tracing(self, task: AssessmentTaskView) -> None:
        runner = self._evidence_tracing_runner
        if runner is None:
            raise WorkflowStateError("证据溯源阶段未配置 runner")
        run_with_agent_retries(
            agent_name=getattr(runner, "agent_name", "证据溯源主 Agent"),
            phase=WorkflowPhase.EVIDENCE_TRACING.value,
            initial_task=task,
            execute_once=lambda current, execution: (
                self._run_evidence_tracing_once(
                    current,
                    runner,
                    execution,
                    task.task_id,
                )
            ),
            load_task=lambda: self.get_task(task.task_id),
            is_complete=lambda current: (
                current.workflow_phase != WorkflowPhase.EVIDENCE_TRACING
            ),
            observe=self._observe,
            max_idle_attempts=self._agent_max_idle_attempts,
            max_executions=self._max_agent_executions,
        )

    def _run_evidence_tracing_once(
        self,
        task: AssessmentTaskView,
        runner: EvidenceTracingRunner,
        execution: int,
        task_id: str,
    ) -> None:
        _set_agent_execution_attempt(runner, execution)
        runner.run(
            task,
            lambda submission: self._commit_live_evidence_submission(
                task_id,
                submission,
            ),
        )

    def _commit_live_evidence_submission(
        self,
        task_id: str,
        submission: RiskPointReviewSubmission,
    ) -> AssessmentTaskView:
        self._check_cancelled()
        task = self.get_task(task_id)
        point = next(
            (
                item for item in task.risk_points
                if item.risk_point_id == submission.risk_point_id
            ),
            None,
        )
        if point is None:
            raise WorkflowStateError("本次执行不可提交该风险点")
        if submission.expected_conclusion_version is None:
            submission = replace(
                submission,
                expected_conclusion_version=len(point.conclusions),
            )
        projected_statuses = {
            submission.target_status
            if item.risk_point_id == submission.risk_point_id
            else item.status
            for item in task.risk_points
        }
        target_phase = None
        if submission.target_status == RiskPointStatus.RETURNED:
            target_phase = WorkflowPhase.RISK_VERIFICATION
        elif projected_statuses <= {
            RiskPointStatus.ACCEPTED,
            RiskPointStatus.DISCARDED,
        }:
            target_phase = WorkflowPhase.REPORT_GENERATION
        self._storage.commit_risk_point_review(
            task=task,
            submission=submission,
            target_phase=target_phase,
        )
        return self.get_task(task_id)

    def _generate_report(
        self,
        task: AssessmentTaskView,
    ) -> None:
        self._check_cancelled()
        if any(
            risk.status not in {
                RiskPointStatus.ACCEPTED,
                RiskPointStatus.DISCARDED,
            }
            for risk in task.risk_points
        ):
            raise WorkflowStateError("风险尚未全部收敛，不能生成报告")
        # 综合研判是恢复检查点：首次成功提交后不再运行 Agent，后续中断
        # 只需依据权威状态完成阶段收敛；HTML 在 Web 边界按需投影。
        if task.comprehensive_judgment is None:
            report_runner = self._report_generation_runner
            if report_runner is None:
                raise WorkflowStateError(
                    "研判任务执行缺少 report_generation 阶段行为",
                )
            run_with_agent_retries(
                agent_name=getattr(
                    report_runner,
                    "agent_name",
                    "报告生成 Agent",
                ),
                phase=WorkflowPhase.REPORT_GENERATION.value,
                initial_task=task,
                execute_once=lambda current, execution: (
                    self._run_report_generation_once(
                        current,
                        report_runner,
                        execution,
                    )
                ),
                load_task=lambda: self.get_task(task.task_id),
                is_complete=lambda current: (
                    current.comprehensive_judgment is not None
                ),
                observe=self._observe,
                max_idle_attempts=self._agent_max_idle_attempts,
                max_executions=self._max_agent_executions,
            )
            self._check_cancelled()
            task = self.get_task(task.task_id)
            if task.comprehensive_judgment is None:
                raise WorkflowStateError(
                    "报告生成 Agent 未通过受控工具提交综合研判结论",
                )
        # HTML 是权威业务状态的确定性投影，不在工作流完成阶段预生成或落盘。
        # Web 查看/下载边界会按需调用同一渲染器；这里仅提交阶段完成状态。
        self._storage.complete_report(
            task=task,
            actor="assessment_task_executor",
            reason="综合研判结论已提交，研判任务完成。",
        )
        completed = self.get_task(task.task_id)
        self._observe(
            "business",
            "report_completed",
            f"研判报告已就绪；业务修订号 {completed.revision}。",
            details={
                "task_id": task.task_id,
                "revision": completed.revision,
            },
        )
        if completed.workflow_phase != task.workflow_phase:
            self._observe(
                "business",
                "workflow_phase_changed",
                (
                    f"工作流阶段从 {task.workflow_phase.value} 变更为 "
                    f"{completed.workflow_phase.value}；"
                    f"业务修订号 {completed.revision}。"
                ),
                details={
                    "task_id": task.task_id,
                    "from": task.workflow_phase.value,
                    "to": completed.workflow_phase.value,
                    "revision": completed.revision,
                },
            )

    def _run_report_generation_once(
        self,
        task: AssessmentTaskView,
        runner: ReportGenerationRunner,
        execution: int,
    ) -> None:
        _set_agent_execution_attempt(runner, execution)
        runner.run(
            task,
            lambda submission: self._commit_comprehensive_judgment(
                task,
                submission,
            ),
        )

    def _commit_comprehensive_judgment(
        self,
        task: AssessmentTaskView,
        submission: ComprehensiveJudgmentSubmission,
    ) -> AssessmentTaskView:
        """执行报告 Agent 唯一获授权的任务级业务提交。"""

        self._storage.commit_comprehensive_judgment(
            task=task,
            submission=submission,
        )
        submitted = self.get_task(task.task_id)
        judgment = submitted.comprehensive_judgment
        assert judgment is not None
        self._observe(
            "business",
            "comprehensive_judgment_submitted",
            (
                "综合研判结论已提交：模型风险等级"
                f"{judgment.inquiry_likelihood.value}，"
                f"综合风险等级{judgment.overall_risk_level.value}。"
            ),
            details={
                "task_id": task.task_id,
                "inquiry_likelihood": judgment.inquiry_likelihood.value,
                "overall_risk_level": judgment.overall_risk_level.value,
                "revision": submitted.revision,
            },
        )
        return submitted

    def _set_execution_condition(
        self,
        task_id: str,
        condition: ExecutionCondition,
    ) -> None:
        previous = self.get_task(task_id).execution_condition
        self._storage.set_execution_condition(task_id, condition)
        if previous != condition:
            self._observe(
                "execution",
                "execution_condition_changed",
                f"执行状况从 {previous.value} 变更为 {condition.value}。",
                details={
                    "task_id": task_id,
                    "from": previous.value,
                    "to": condition.value,
                },
            )

    def _check_cancelled(self) -> None:
        if self._check_cancelled_callback is not None:
            self._check_cancelled_callback()

    def _observe_workflow_failure(
        self,
        task_id: str,
        phase: str,
        error: Exception,
    ) -> None:
        self._observe(
            "exception",
            "workflow_stage_failed",
            (
                f"{phase} 阶段执行失败："
                f"{type(error).__name__}：{error}"
            ),
            details={
                "task_id": task_id,
                "phase": phase,
                "error_type": type(error).__name__,
                "error_message": str(error),
            },
        )

    def _observe(
        self,
        category: str,
        name: str,
        summary: str,
        *,
        details: dict[str, object] | None = None,
    ) -> None:
        if self._observe_callback is None:
            return
        try:
            self._observe_callback(
                RuntimeObservation(category, name, summary, details or {}),
            )
        except Exception:
            # 开发观测不能改变业务执行结果。
            return


def _set_agent_execution_attempt(runner: Any, execution: int) -> None:
    """把当前阶段内的 Agent 执行序号传给支持生命周期追踪的 runner。"""

    setter = getattr(runner, "set_execution_attempt", None)
    if callable(setter):
        setter(execution)
