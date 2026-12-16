"""阶段主 Agent 的一次性执行与独立恢复控制。"""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Callable
from threading import Event
from typing import Any

from xunjianagent.config import ConfigurationError
from xunjianagent.workflow.types import (
    AssessmentTaskView,
    TaskInterruptedError,
    WorkflowStateError,
)


MAX_AGENT_EXECUTIONS = 100


class AgentExecutionError(RuntimeError):
    """一次 Agent 执行的可恢复运行时故障。"""


class AgentRetryStopped(WorkflowStateError):
    """并行阶段已有其他逻辑 Agent 失败，当前 Agent 不再启动新执行。"""


class AgentRetryExhausted(WorkflowStateError):
    """一次阶段执行内的逻辑 Agent 已耗尽恢复预算。"""

    def __init__(
        self,
        *,
        agent_name: str,
        phase: str,
        executions: int,
        idle_attempts: int,
        max_idle_attempts: int,
        max_executions: int,
        reason: str,
    ) -> None:
        self.agent_name = agent_name
        self.phase = phase
        self.executions = executions
        self.idle_attempts = idle_attempts
        self.max_idle_attempts = max_idle_attempts
        self.max_executions = max_executions
        self.reason = reason
        if idle_attempts >= max_idle_attempts:
            message = (
                f"{agent_name} 在 {phase} 阶段连续 {idle_attempts} 次执行"
                f"没有业务进展，已耗尽 Agent 恢复次数（上限 {max_idle_attempts}）"
            )
        else:
            message = (
                f"{agent_name} 在 {phase} 阶段达到单次阶段执行安全上限"
                f" {max_executions} 次"
            )
        super().__init__(message)


ProgressPredicate = Callable[
    [AssessmentTaskView, AssessmentTaskView],
    bool,
]
CompletionPredicate = Callable[[AssessmentTaskView], bool]
ExecuteOnce = Callable[[AssessmentTaskView, int], Any]
LoadTask = Callable[[], AssessmentTaskView]
Observe = Callable[..., None]


def run_with_agent_retries(
    *,
    agent_name: str,
    phase: str,
    initial_task: AssessmentTaskView,
    execute_once: ExecuteOnce,
    load_task: LoadTask,
    is_complete: CompletionPredicate,
    observe: Observe | None,
    max_idle_attempts: int,
    max_executions: int = MAX_AGENT_EXECUTIONS,
    progress: ProgressPredicate | None = None,
    stop_event: Event | None = None,
) -> AssessmentTaskView:
    """运行一个逻辑 Agent，并只在其自身没有收敛时立即重试。

    ``execute_once`` 每次只负责一个新的 Agent 执行实例；本函数不复用会话，
    只从 ``load_task`` 读取最新权威状态决定剩余工作、业务进展和停止条件。
    """

    if max_idle_attempts < 1:
        raise ValueError("Agent 连续无进展次数必须为正整数")
    if max_executions < 1:
        raise ValueError("Agent 单次阶段执行上限必须为正整数")

    current = initial_task
    idle_attempts = 0
    for execution in range(1, max_executions + 1):
        if is_complete(current):
            return current
        if stop_event is not None and stop_event.is_set():
            raise AgentRetryStopped(
                f"{agent_name} 未启动新的 Agent 执行：并行执行范围已停止",
            )

        try:
            execute_once(current, execution)
        except BaseException as error:
            if _is_control_exception(error):
                raise
            after = load_task()
            progressed = _progressed(
                current,
                after,
                progress,
            )
            current = after
            if is_complete(after):
                _emit(
                    observe,
                    "agent",
                    "agent_execution_settled_after_error",
                    (
                        f"{agent_name} 的一次执行发生 {type(error).__name__}，"
                        "但其负责的业务范围已收敛，继续阶段处理。"
                    ),
                    {
                        "agent_name": agent_name,
                        "phase": phase,
                        "execution": execution,
                        "progressed": progressed,
                        "error_type": type(error).__name__,
                    },
                )
                return after
            if not is_retryable_agent_error(error):
                raise
            idle_attempts = 0 if progressed else idle_attempts + 1
            reason = f"{type(error).__name__}: {error}"
            if _should_exhaust(
                execution=execution,
                idle_attempts=idle_attempts,
                max_idle_attempts=max_idle_attempts,
                max_executions=max_executions,
            ):
                _emit_exhausted(
                    observe=observe,
                    agent_name=agent_name,
                    phase=phase,
                    execution=execution,
                    idle_attempts=idle_attempts,
                    max_idle_attempts=max_idle_attempts,
                    max_executions=max_executions,
                    progressed=progressed,
                    reason=reason,
                )
                raise AgentRetryExhausted(
                    agent_name=agent_name,
                    phase=phase,
                    executions=execution,
                    idle_attempts=idle_attempts,
                    max_idle_attempts=max_idle_attempts,
                    max_executions=max_executions,
                    reason=reason,
                ) from error
            _emit_retry(
                observe=observe,
                agent_name=agent_name,
                phase=phase,
                execution=execution,
                idle_attempts=idle_attempts,
                max_idle_attempts=max_idle_attempts,
                max_executions=max_executions,
                progressed=progressed,
                reason=reason,
            )
            continue

        after = load_task()
        progressed = _progressed(
            current,
            after,
            progress,
        )
        current = after
        if is_complete(after):
            return after
        idle_attempts = 0 if progressed else idle_attempts + 1
        reason = "未返回完成状态"
        if _should_exhaust(
            execution=execution,
            idle_attempts=idle_attempts,
            max_idle_attempts=max_idle_attempts,
            max_executions=max_executions,
        ):
            _emit_exhausted(
                observe=observe,
                agent_name=agent_name,
                phase=phase,
                execution=execution,
                idle_attempts=idle_attempts,
                max_idle_attempts=max_idle_attempts,
                max_executions=max_executions,
                progressed=progressed,
                reason=reason,
            )
            raise AgentRetryExhausted(
                agent_name=agent_name,
                phase=phase,
                executions=execution,
                idle_attempts=idle_attempts,
                max_idle_attempts=max_idle_attempts,
                max_executions=max_executions,
                reason=reason,
            )
        _emit_retry(
            observe=observe,
            agent_name=agent_name,
            phase=phase,
            execution=execution,
            idle_attempts=idle_attempts,
            max_idle_attempts=max_idle_attempts,
            max_executions=max_executions,
            progressed=progressed,
            reason=reason,
        )

    # range() 必然在最后一次执行中返回或抛出；保留显式保护以防后续改动。
    raise AgentRetryExhausted(
        agent_name=agent_name,
        phase=phase,
        executions=max_executions,
        idle_attempts=idle_attempts,
        max_idle_attempts=max_idle_attempts,
        max_executions=max_executions,
        reason="达到安全上限",
    )


def is_retryable_agent_error(error: BaseException) -> bool:
    """判断异常是否属于一次 Agent 执行可恢复的运行时故障。"""

    if isinstance(
        error,
        (
            asyncio.CancelledError,
            KeyboardInterrupt,
            SystemExit,
            GeneratorExit,
            TaskInterruptedError,
        ),
    ):
        return False
    # 这些异常说明配置、路由、持久化、输入或程序不变量有问题，重复模型
    # 调用不会修复它们。
    if isinstance(
        error,
        (
            ConfigurationError,
            WorkflowStateError,
            sqlite3.Error,
            OSError,
            TypeError,
            ValueError,
            KeyError,
            AttributeError,
            AssertionError,
            ImportError,
            MemoryError,
            RecursionError,
            NameError,
            IndexError,
            ZeroDivisionError,
            OverflowError,
            NotImplementedError,
            StopIteration,
            StopAsyncIteration,
        ),
    ):
        return False
    # 仅把明确属于 Agent 执行生命周期的错误纳入恢复；普通的未知
    # 编程异常不能靠重复调用模型修复。RuntimeError 保留给现有 SDK
    # 会话/异步资源收尾路径，InvalidStateError 是本项目已知的同类运行时
    # 异常；业务提交失败应由工具层返回错误，不会以此路径掩盖持久化故障。
    return (
        isinstance(error, (AgentExecutionError, asyncio.InvalidStateError))
        or type(error) is RuntimeError
    )


def _is_control_exception(error: BaseException) -> bool:
    """取消/进程控制异常必须绕过状态读取和 Agent 恢复。"""

    return isinstance(
        error,
        (
            asyncio.CancelledError,
            KeyboardInterrupt,
            SystemExit,
            GeneratorExit,
            TaskInterruptedError,
        ),
    )


def default_task_progress(
    before: AssessmentTaskView,
    after: AssessmentTaskView,
) -> bool:
    """串行逻辑 Agent 的默认业务进展判定。

    修订号只是乐观并发校验版本，并不等价于业务发生了变化：例如风险
    假设 Agent 重复覆盖完全相同的 pending 内容时，存储层仍会追加审计并
    递增 revision，但这不应把连续空转计数清零。这里只比较权威业务字段；
    量化评估快照和审计记录是运行旁路/证据，不作为 Agent 处置进展。
    """

    return (
        before.workflow_phase != after.workflow_phase
        or before.risk_hypotheses != after.risk_hypotheses
        or before.risk_points != after.risk_points
        or before.comprehensive_judgment != after.comprehensive_judgment
    )


def _progressed(
    before: AssessmentTaskView,
    after: AssessmentTaskView,
    progress: ProgressPredicate | None,
) -> bool:
    return (progress or default_task_progress)(before, after)


def _should_exhaust(
    *,
    execution: int,
    idle_attempts: int,
    max_idle_attempts: int,
    max_executions: int,
) -> bool:
    return idle_attempts >= max_idle_attempts or execution >= max_executions


def _emit_retry(
    *,
    observe: Observe | None,
    agent_name: str,
    phase: str,
    execution: int,
    idle_attempts: int,
    max_idle_attempts: int,
    max_executions: int,
    progressed: bool,
    reason: str,
) -> None:
    _emit(
        observe,
        "retry",
        "agent_retry_scheduled",
        (
            f"{agent_name} 第 {execution} 次执行未收敛，"
            f"立即启动下一次执行（连续无进展 {idle_attempts}/"
            f"{max_idle_attempts}）。"
        ),
        {
            "agent_name": agent_name,
            "phase": phase,
            "execution": execution,
            "next_execution": execution + 1,
            "idle_attempts": idle_attempts,
            "max_idle_attempts": max_idle_attempts,
            "max_executions": max_executions,
            "progressed": progressed,
            "reason": reason,
        },
    )


def _emit_exhausted(
    *,
    observe: Observe | None,
    agent_name: str,
    phase: str,
    execution: int,
    idle_attempts: int,
    max_idle_attempts: int,
    max_executions: int,
    progressed: bool,
    reason: str,
) -> None:
    _emit(
        observe,
        "retry",
        "agent_retry_exhausted",
        (
            f"{agent_name} 在 {phase} 阶段恢复耗尽：已执行 {execution} 次，"
            f"连续无进展 {idle_attempts} 次。"
        ),
        {
            "agent_name": agent_name,
            "phase": phase,
            "execution": execution,
            "idle_attempts": idle_attempts,
            "max_idle_attempts": max_idle_attempts,
            "max_executions": max_executions,
            "progressed": progressed,
            "reason": reason,
        },
    )


def _emit(
    observe: Observe | None,
    category: str,
    name: str,
    summary: str,
    details: dict[str, Any],
) -> None:
    if observe is None:
        return
    try:
        observe(category, name, summary, details=details)
    except Exception:
        return
