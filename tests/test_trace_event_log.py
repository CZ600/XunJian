"""运行追踪事件文件落盘与回放（trace_event_log）的单元测试。"""

from __future__ import annotations

from pathlib import Path

from xunjianagent.api.events import TaskEvent, TaskEventBroker
from xunjianagent.api.trace_event_log import (
    TraceEventFileNotFound,
    TraceEventLogSink,
    max_persisted_call_number,
    max_persisted_sequence,
    read_trace_events,
)


def test_max_persisted_call_number_uses_started_events(tmp_path: Path) -> None:
    task_id = "TASK-CALLS"
    sink = TraceEventLogSink(task_id, tmp_path)
    sink(
        _event(
            task_id,
            1,
            event_type="trace.call_started",
            data={"kind": "model", "call": 22},
        ),
    )
    sink(
        _event(
            task_id,
            2,
            event_type="runtime.observation",
            data={"call": 999},
        ),
    )
    sink(
        _event(
            task_id,
            3,
            event_type="trace.call_started",
            data={"kind": "tool", "call": 23},
        ),
    )

    assert max_persisted_call_number(task_id, tmp_path) == 23


def _event(
    task_id: str,
    sequence: int,
    *,
    event_type: str = "run.started",
    data: dict | None = None,
) -> TaskEvent:
    return TaskEvent(
        event_id=f"{task_id}:{sequence}",
        task_id=task_id,
        run_id="RUN-X",
        sequence=sequence,
        timestamp="2026-08-14T00:00:00+00:00",
        type=event_type,
        data=data if data is not None else {"state": "running"},
    )


def test_sink_appends_and_reads_back(tmp_path: Path) -> None:
    sink = TraceEventLogSink("TASK-1", tmp_path)
    sink(_event("TASK-1", 1))
    sink(_event("TASK-1", 2, event_type="trace.call_started"))
    # 其他任务的事件不写入本任务文件。
    sink(_event("TASK-2", 1))

    events = read_trace_events("TASK-1", tmp_path)
    assert [event.sequence for event in events] == [1, 2]
    assert events[1].type == "trace.call_started"
    assert events[1].data == {"state": "running"}


def test_read_after_sequence_filters_old_events(tmp_path: Path) -> None:
    sink = TraceEventLogSink("TASK-1", tmp_path)
    for sequence in range(1, 5):
        sink(_event("TASK-1", sequence))

    events = read_trace_events("TASK-1", tmp_path, after_sequence=2)
    assert [event.sequence for event in events] == [3, 4]


def test_missing_file_raises(tmp_path: Path) -> None:
    try:
        read_trace_events("TASK-404", tmp_path)
    except TraceEventFileNotFound:
        assert True
    else:
        raise AssertionError("应抛出 TraceEventFileNotFound")


def test_max_persisted_sequence(tmp_path: Path) -> None:
    assert max_persisted_sequence("TASK-1", tmp_path) == 0
    sink = TraceEventLogSink("TASK-1", tmp_path)
    for sequence in range(1, 4):
        sink(_event("TASK-1", sequence))
    assert max_persisted_sequence("TASK-1", tmp_path) == 3


def test_corrupted_lines_are_skipped(tmp_path: Path) -> None:
    path = tmp_path / "TASK-1.jsonl"
    path.write_text(
        "不是 JSON\n"
        + '{"event_id": "TASK-1:1", "task_id": "TASK-1", "run_id": "R", '
        '"sequence": 1, "timestamp": "t", "type": "run.started", "data": {}}\n'
        + '{"event_id": "bad"}\n',
        encoding="utf-8",
    )
    events = read_trace_events("TASK-1", tmp_path)
    assert [event.sequence for event in events] == [1]
    assert max_persisted_sequence("TASK-1", tmp_path) == 1


def test_broker_persists_and_resumes_sequence_across_restart(tmp_path: Path) -> None:
    """带持久化的 broker：发布即落盘；重启续接序号，回放跨重启连续。"""

    def make_broker() -> TaskEventBroker:
        return TaskEventBroker(
            on_publish=lambda event: TraceEventLogSink(
                event.task_id,
                tmp_path,
            )(event),
            sequence_initializer=lambda task_id: max_persisted_sequence(
                task_id,
                tmp_path,
            ),
        )

    broker = make_broker()
    broker.publish(
        task_id="TASK-1",
        run_id="RUN-1",
        event_type="run.started",
        data={"state": "running"},
    )
    broker.publish(
        task_id="TASK-1",
        run_id="RUN-1",
        event_type="trace.call_started",
        data={"kind": "tool", "call": 1},
    )

    # 模拟服务重启：新 broker 实例（内存清空），序号从文件续接。
    restarted = make_broker()
    event = restarted.publish(
        task_id="TASK-1",
        run_id="RUN-2",
        event_type="run.succeeded",
        data={"state": "succeeded"},
    )
    assert event.sequence == 3

    persisted = read_trace_events("TASK-1", tmp_path)
    assert [e.sequence for e in persisted] == [1, 2, 3]


def test_on_publish_failure_does_not_break_publish(tmp_path: Path) -> None:
    """on_publish 抛错被吞掉，事件仍进入内存缓冲（ADR-0005）。"""

    def broken_on_publish(_event: TaskEvent) -> None:
        raise OSError("磁盘故障")

    broker = TaskEventBroker(on_publish=broken_on_publish)
    event = broker.publish(
        task_id="TASK-1",
        run_id="RUN-1",
        event_type="run.started",
    )
    assert broker.wait_after("TASK-1", 0, timeout=0.01) == (event,)
    assert event.sequence == 1
