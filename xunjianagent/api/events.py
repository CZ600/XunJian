"""任务级实时事件与进程内回放缓冲。"""

from __future__ import annotations

import json
from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from threading import Condition
from typing import Any


TERMINAL_EVENT_TYPES = frozenset(
    {"run.succeeded", "run.failed", "run.interrupted"},
)


@dataclass(frozen=True, slots=True)
class TaskEvent:
    """对外稳定的任务事件信封。"""

    event_id: str
    task_id: str
    run_id: str
    sequence: int
    timestamp: str
    type: str
    data: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class TaskEventBroker:
    """线程安全的任务事件发布、等待和有界回放组件。

    Args:
        max_events_per_task: 进程内每任务保留的事件条数上限（回放兜底）。
        on_publish: 发布成功后的回调（如事件文件即时落盘）；回调异常被
            吞掉，不得影响发布与等待（ADR-0005）。
        sequence_initializer: 任务首次发布前的序号初始化器，返回该任务
            已持久化的最大序号；用于服务重启后新事件序号接续事件文件，
            使 Last-Event-ID 回放语义跨重启保持连续。
    """

    def __init__(
        self,
        *,
        max_events_per_task: int = 512,
        on_publish: Callable[[TaskEvent], None] | None = None,
        sequence_initializer: Callable[[str], int] | None = None,
    ) -> None:
        if max_events_per_task < 1:
            raise ValueError("每个任务至少需要保留一条事件")
        self._max_events_per_task = max_events_per_task
        self._on_publish = on_publish
        self._sequence_initializer = sequence_initializer
        self._condition = Condition()
        self._events: dict[str, deque[TaskEvent]] = defaultdict(
            lambda: deque(maxlen=self._max_events_per_task),
        )
        self._next_sequence: dict[str, int] = {}

    def publish(
        self,
        *,
        task_id: str,
        run_id: str,
        event_type: str,
        data: dict[str, Any] | None = None,
    ) -> TaskEvent:
        """发布事件并唤醒正在等待该任务更新的 SSE 连接。"""

        with self._condition:
            if task_id not in self._next_sequence:
                self._next_sequence[task_id] = self._initial_sequence(task_id)
            sequence = self._next_sequence[task_id]
            self._next_sequence[task_id] = sequence + 1
            event = TaskEvent(
                event_id=f"{task_id}:{sequence}",
                task_id=task_id,
                run_id=run_id,
                sequence=sequence,
                timestamp=datetime.now(UTC).isoformat(),
                type=event_type,
                data=dict(data or {}),
            )
            self._events[task_id].append(event)
            if self._on_publish is not None:
                try:
                    self._on_publish(event)
                except Exception:
                    # 持久化等后置处理失败不影响事件发布与业务（ADR-0005）。
                    pass
            self._condition.notify_all()
            return event

    def _initial_sequence(self, task_id: str) -> int:
        """任务首个事件的基础序号；默认从 1 开始。"""

        if self._sequence_initializer is None:
            return 1
        try:
            persisted = self._sequence_initializer(task_id)
        except Exception:
            return 1
        return max(int(persisted), 0) + 1

    def cursor_for(self, task_id: str, last_event_id: str | None) -> int:
        """把浏览器的 Last-Event-ID 转换为任务内序号。"""

        if not last_event_id:
            return 0
        prefix = f"{task_id}:"
        if not last_event_id.startswith(prefix):
            return 0
        try:
            sequence = int(last_event_id.removeprefix(prefix))
        except ValueError:
            return 0
        return max(sequence, 0)

    def wait_after(
        self,
        task_id: str,
        sequence: int,
        *,
        timeout: float,
    ) -> tuple[TaskEvent, ...]:
        """等待并返回序号之后的保留事件；超时返回空元组。"""

        with self._condition:
            events = self._events_after(task_id, sequence)
            if events:
                return events
            self._condition.wait_for(
                lambda: bool(self._events_after(task_id, sequence)),
                timeout=timeout,
            )
            return self._events_after(task_id, sequence)

    def _events_after(
        self,
        task_id: str,
        sequence: int,
    ) -> tuple[TaskEvent, ...]:
        return tuple(
            event
            for event in self._events.get(task_id, ())
            if event.sequence > sequence
        )


def encode_sse(event: TaskEvent) -> str:
    """编码单个符合浏览器 EventSource 约定的 SSE 帧。"""

    payload = json.dumps(
        event.as_dict(),
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return (
        f"id: {event.event_id}\n"
        f"event: {event.type}\n"
        f"data: {payload}\n\n"
    )
