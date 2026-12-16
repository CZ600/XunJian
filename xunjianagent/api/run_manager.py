"""进程内后台研判运行管理器。"""

from __future__ import annotations

import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from threading import Event, Lock
from typing import Literal, Protocol
from uuid import uuid4

from xunjianagent.api.events import TaskEventBroker
from xunjianagent.runtime_observation import RuntimeObservation
from xunjianagent.workflow import AssessmentTaskView, TaskInterruptedError


logger = logging.getLogger(__name__)

#: 暴露给前端/SSE 的错误消息最大长度。过长会冲刷事件流且通常只含堆栈噪声，
#: 真正可用于排查的异常类型与首段消息截断到这里足够定位问题。
_ERROR_MESSAGE_MAX_LENGTH = 500


def _summarize_error(error: BaseException) -> str:
    """把异常压缩成「类型 + 首段消息」的简短摘要，供前端/SSE 展示。

    完整 traceback 仍会经 ``logger.error(..., exc_info=True)`` 落到服务端
    日志；这里只取异常类型名和原始消息首段，避免把超长堆栈推给前端。
    """

    message = str(error).strip() or type(error).__name__
    # 取首行、去掉首尾空白后截断，避免多行堆栈污染事件流。
    first_line = message.splitlines()[0].strip()
    summary = f"{first_line}（{type(error).__name__}）"
    if len(summary) > _ERROR_MESSAGE_MAX_LENGTH:
        summary = summary[: _ERROR_MESSAGE_MAX_LENGTH - 1] + "…"
    return summary

RunState = Literal[
    "queued",
    "running",
    "interrupting",
    "interrupted",
    "succeeded",
    "failed",
]


class AssessmentRunner(Protocol):
    """可被后台管理器调度的工作流运行入口。"""

    def validate(self) -> None: ...

    def run(
        self,
        task_id: str,
        observe: Callable[[RuntimeObservation], None],
        check_cancelled: Callable[[], None],
    ) -> AssessmentTaskView: ...


@dataclass(frozen=True, slots=True)
class RunSnapshot:
    """提供给 API 的不可变运行快照。"""

    run_id: str
    task_id: str
    state: RunState
    requested_at: str
    started_at: str | None
    finished_at: str | None
    error_type: str | None
    error_message: str | None
    interruption_requested_at: str | None
    interruption_reason: str | None


@dataclass(slots=True)
class _MutableRun:
    run_id: str
    task_id: str
    state: RunState
    requested_at: str
    started_at: str | None = None
    finished_at: str | None = None
    error_type: str | None = None
    error_message: str | None = None
    interruption_requested_at: str | None = None
    interruption_reason: str | None = None
    cancellation: Event = field(default_factory=Event, repr=False)

    def snapshot(self) -> RunSnapshot:
        return RunSnapshot(
            run_id=self.run_id,
            task_id=self.task_id,
            state=self.state,
            requested_at=self.requested_at,
            started_at=self.started_at,
            finished_at=self.finished_at,
            error_type=self.error_type,
            error_message=self.error_message,
            interruption_requested_at=self.interruption_requested_at,
            interruption_reason=self.interruption_reason,
        )


class TaskAlreadyRunningError(RuntimeError):
    """同一任务已经存在排队中或运行中的执行。"""


class TaskNotRunningError(RuntimeError):
    """任务当前没有可中断的排队或运行实例。"""


class RunManager:
    """在当前 API 进程中按任务互斥执行工作流。"""

    def __init__(
        self,
        runner: AssessmentRunner,
        *,
        max_workers: int = 4,
        event_broker: TaskEventBroker | None = None,
    ) -> None:
        self._runner = runner
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="xunjian-run",
        )
        self._lock = Lock()
        self._latest_by_task: dict[str, _MutableRun] = {}
        self.events = event_broker or TaskEventBroker()
        self._closed = False

    def start(
        self,
        task_id: str,
        *,
        prepare: Callable[[], None] | None = None,
    ) -> RunSnapshot:
        """预检后原子校验业务状态、登记并异步启动一次任务执行。"""

        self._runner.validate()
        with self._lock:
            if self._closed:
                raise RuntimeError("后台运行管理器已经关闭")
            current = self._latest_by_task.get(task_id)
            if current is not None and current.state in {
                "queued",
                "running",
                "interrupting",
            }:
                raise TaskAlreadyRunningError(
                    f"研判任务已经在执行：{task_id}",
                )
            if prepare is not None:
                prepare()
            run = _MutableRun(
                run_id=f"RUN-{uuid4().hex.upper()}",
                task_id=task_id,
                state="queued",
                requested_at=_utc_now(),
            )
            self._latest_by_task[task_id] = run
            self.events.publish(
                task_id=task_id,
                run_id=run.run_id,
                event_type="run.queued",
                data={"state": "queued"},
            )
            self._executor.submit(self._execute, run)
            return run.snapshot()

    def archive(
        self,
        task_id: str,
        *,
        persist: Callable[[], AssessmentTaskView],
    ) -> AssessmentTaskView:
        """确认任务空闲并在同一临界区内完成软归档。"""

        with self._lock:
            run = self._latest_by_task.get(task_id)
            if run is not None and run.state in {
                "queued",
                "running",
                "interrupting",
            }:
                raise TaskAlreadyRunningError(
                    f"排队中或正在运行的研判任务不能归档：{task_id}",
                )
            return persist()

    def get(self, task_id: str) -> RunSnapshot | None:
        """读取指定任务最近一次进程内运行记录。"""

        with self._lock:
            run = self._latest_by_task.get(task_id)
            return run.snapshot() if run is not None else None

    def interrupt(
        self,
        task_id: str,
        *,
        reason: str,
        persist: Callable[[], None],
    ) -> RunSnapshot:
        """设置取消标志，并在释放运行锁前持久化中断审计。"""

        with self._lock:
            run = self._latest_by_task.get(task_id)
            if run is None or run.state not in {"queued", "running"}:
                raise TaskNotRunningError(
                    f"研判任务当前没有可中断的运行：{task_id}",
                )
            persist()
            run.cancellation.set()
            run.state = "interrupting"
            run.interruption_requested_at = _utc_now()
            run.interruption_reason = reason
            snapshot = run.snapshot()
            self.events.publish(
                task_id=task_id,
                run_id=run.run_id,
                event_type="run.interrupt_requested",
                data={
                    "state": "interrupting",
                    "reason": reason,
                },
            )
            return snapshot

    def shutdown(self, *, wait: bool = False) -> None:
        """停止接受新任务；已经开始的工作流不会被强杀。"""

        with self._lock:
            self._closed = True
        self._executor.shutdown(wait=wait, cancel_futures=False)

    def _execute(self, run: _MutableRun) -> None:
        with self._lock:
            cancelled_before_start = run.cancellation.is_set()
            if not cancelled_before_start:
                run.state = "running"
                run.started_at = _utc_now()
        if not cancelled_before_start:
            self.events.publish(
                task_id=run.task_id,
                run_id=run.run_id,
                event_type="run.started",
                data={"state": "running"},
            )
        try:
            self._raise_if_cancelled(run)
            self._runner.run(
                run.task_id,
                lambda observation: self._publish_observation(
                    run,
                    observation,
                ),
                lambda: self._raise_if_cancelled(run),
                publish_trace_event=(
                    lambda event_type, data: self.events.publish(
                        task_id=run.task_id,
                        run_id=run.run_id,
                        event_type=event_type,
                        data=data,
                    )
                ),
            )
            self._raise_if_cancelled(run)
        except TaskInterruptedError:
            with self._lock:
                run.state = "interrupted"
                run.finished_at = _utc_now()
            self.events.publish(
                task_id=run.task_id,
                run_id=run.run_id,
                event_type="run.interrupted",
                data={
                    "state": "interrupted",
                    "reason": run.interruption_reason,
                },
            )
        except Exception as error:
            # 真实 traceback 落服务端日志（exc_info），同时把「类型+首段消息」
            # 的摘要推给前端/SSE，便于用户自助定位，而非只看到通用文案。
            logger.error(
                (
                    "后台研判任务执行失败：task_id=%s run_id=%s "
                    "error_type=%s"
                ),
                run.task_id,
                run.run_id,
                type(error).__name__,
                exc_info=True,
            )
            error_summary = _summarize_error(error)
            with self._lock:
                run.state = "failed"
                run.finished_at = _utc_now()
                run.error_type = type(error).__name__
                run.error_message = error_summary
            self.events.publish(
                task_id=run.task_id,
                run_id=run.run_id,
                event_type="run.failed",
                data={
                    "state": "failed",
                    "error_type": type(error).__name__,
                    "error_message": error_summary,
                },
            )
        else:
            with self._lock:
                run.state = "succeeded"
                run.finished_at = _utc_now()
            self.events.publish(
                task_id=run.task_id,
                run_id=run.run_id,
                event_type="run.succeeded",
                data={"state": "succeeded"},
            )

    def _publish_observation(
        self,
        run: _MutableRun,
        observation: RuntimeObservation,
    ) -> None:
        event_type = {
            "risk_status_changed": "business.risk_changed",
            "risk_point_state_changed": "business.risk_changed",
            "workflow_phase_changed": "business.phase_changed",
            "report_completed": "business.report_completed",
            "workflow_stage_started": "workflow.stage_started",
            "workflow_stage_finished": "workflow.stage_finished",
            "agent_run_started": "agent.run_started",
            "agent_run_finished": "agent.run_finished",
            "execution_condition_changed": "execution.condition_changed",
            "workflow_stage_failed": "workflow.stage_failed",
            "idle_step_retried": "workflow.retry",
            "interrupted_execution_retried": "workflow.retry",
            "retryable_failure_retried": "workflow.retry",
            "agent_retry_scheduled": "agent.retry",
            "agent_retry_exhausted": "agent.retry_exhausted",
        }.get(observation.name, "runtime.observation")
        self.events.publish(
            task_id=run.task_id,
            run_id=run.run_id,
            event_type=event_type,
            data={
                "category": observation.category,
                "name": observation.name,
                "summary": observation.summary,
                "details": observation.details,
            },
        )

    @staticmethod
    def _raise_if_cancelled(run: _MutableRun) -> None:
        if run.cancellation.is_set():
            raise TaskInterruptedError(
                run.interruption_reason or "用户请求中断当前研判任务。",
            )


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()
