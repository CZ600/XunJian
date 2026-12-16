"""任务级运行追踪事件文件的即时落盘与按序号回放。

每任务一个 ``<task_id>.jsonl``，每行一个 :class:`TaskEvent` 信封
（``as_dict()`` 的 JSON 序列化）。与 ``agent_conversation_log.py`` 的容错
约定一致：落盘失败必须静默，绝不能反向中断业务执行或事件发布（ADR-0005）。

用途（ADR-0019）：

- SSE 断线重连（``Last-Event-ID``）与服务重启后，从文件完整回放事件，
  摆脱 ``TaskEventBroker`` 每任务 512 条内存回放缓冲的限制。
- 事件文件只含摘要级内容（无完整输入输出），单行几百字节。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from xunjianagent.api.events import TaskEvent


class TraceEventFileNotFound(KeyError):
    """指定任务的运行追踪事件文件不存在（任务从未运行过或日志已清理）。"""


class TraceEventLogSink:
    """把已发布的任务事件即时追加到 ``<directory>/<task_id>.jsonl``。

    每个 ``__call__`` 写入一行 JSON 后立即 flush，保证崩溃现场可回放。
    任何 IO/序列化异常都被吞掉（运行追踪不影响业务）。
    """

    def __init__(self, task_id: str, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self._task_id = task_id
        self._path = directory / f"{task_id}.jsonl"

    def __call__(self, event: TaskEvent) -> None:
        if event.task_id != self._task_id:
            return
        try:
            line = json.dumps(event.as_dict(), ensure_ascii=False)
        except Exception:
            return
        try:
            with self._path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
                handle.flush()
        except Exception:
            return


def trace_event_path(task_id: str, directory: Path) -> Path:
    """返回任务运行追踪事件文件路径。"""

    return directory / f"{task_id}.jsonl"


def read_trace_events(
    task_id: str,
    directory: Path,
    *,
    after_sequence: int = 0,
) -> list[TaskEvent]:
    """读取序号大于 ``after_sequence`` 的全部持久化事件（按文件序）。

    Raises:
        TraceEventFileNotFound: 文件不存在时。
    """

    path = trace_event_path(task_id, directory)
    if not path.is_file():
        raise TraceEventFileNotFound(task_id)
    events: list[TaskEvent] = []
    with path.open(encoding="utf-8") as handle:
        for raw in handle:
            event = _parse_line(raw)
            if event is not None and event.sequence > after_sequence:
                events.append(event)
    return events


def read_last_event_of_types(
    task_id: str,
    directory: Path,
    event_types: frozenset[str],
) -> TaskEvent | None:
    """读取事件文件中最后一条类型命中 ``event_types`` 的事件。

    无文件、无可解析行或无匹配时返回 ``None``。事件按发布顺序追加，
    顺序扫描时后者覆盖前者即为最后一条。供 SSE 路由在重连断点已越过
    终止事件时补发终止信号使用。
    """

    path = trace_event_path(task_id, directory)
    if not path.is_file():
        return None
    latest: TaskEvent | None = None
    try:
        with path.open(encoding="utf-8") as handle:
            for raw in handle:
                event = _parse_line(raw)
                if event is not None and event.type in event_types:
                    latest = event
    except OSError:
        return latest
    return latest


def max_persisted_sequence(task_id: str, directory: Path) -> int:
    """读取事件文件中已持久化的最大序号；文件不存在或为空时返回 0。

    供事件代理重启后按任务续接序号，避免新事件序号与历史文件冲突。
    顺序扫描并记住最后一条可解析行的序号：尾部存在损坏行时仍能取到
    正确的最大序号（事件按发布顺序追加，序号单调递增）。
    """

    path = trace_event_path(task_id, directory)
    if not path.is_file():
        return 0
    latest = 0
    try:
        with path.open(encoding="utf-8") as handle:
            for raw in handle:
                event = _parse_line(raw)
                if event is not None:
                    latest = max(latest, event.sequence)
    except OSError:
        return latest
    return latest


def max_persisted_call_number(task_id: str, directory: Path) -> int:
    """读取已持久化调用开始事件中的最大任务级调用编号。"""

    path = trace_event_path(task_id, directory)
    if not path.is_file():
        return 0
    latest = 0
    try:
        with path.open(encoding="utf-8") as handle:
            for raw in handle:
                event = _parse_line(raw)
                if event is None or event.type != "trace.call_started":
                    continue
                call = event.data.get("call")
                if isinstance(call, int):
                    latest = max(latest, call)
    except OSError:
        return latest
    return latest


def _parse_line(raw: str) -> TaskEvent | None:
    """解析一行事件 JSON；格式异常时返回 None 并跳过（容错回放）。"""

    try:
        payload: dict[str, Any] = json.loads(raw)
    except json.JSONDecodeError:
        return None
    try:
        return TaskEvent(
            event_id=str(payload["event_id"]),
            task_id=str(payload["task_id"]),
            run_id=str(payload["run_id"]),
            sequence=int(payload["sequence"]),
            timestamp=str(payload["timestamp"]),
            type=str(payload["type"]),
            data=dict(payload.get("data") or {}),
        )
    except (KeyError, TypeError, ValueError):
        return None
