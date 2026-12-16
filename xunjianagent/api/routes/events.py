"""任务级 Server-Sent Events 路由。"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import APIRouter, Header, Request
from fastapi.responses import StreamingResponse

from xunjianagent.api.dependencies import (
    ApiSettingsDependency,
    RunManagerDependency,
    TaskExecutorDependency,
)
from xunjianagent.api.events import TERMINAL_EVENT_TYPES, encode_sse
from xunjianagent.api.trace_event_log import (
    TraceEventFileNotFound,
    read_last_event_of_types,
    read_trace_events,
)


router = APIRouter(prefix="/assessment-tasks", tags=["assessment-events"])


@router.get(
    "/{task_id}/events",
    response_class=StreamingResponse,
    summary="订阅任务级实时事件",
    responses={
        200: {
            "content": {"text/event-stream": {}},
            "description": "任务事件流；终态事件后连接结束。",
        },
    },
)
def stream_assessment_task_events(
    task_id: str,
    request: Request,
    executor: TaskExecutorDependency,
    run_manager: RunManagerDependency,
    settings: ApiSettingsDependency,
    last_event_id: Annotated[
        str | None,
        Header(alias="Last-Event-ID"),
    ] = None,
) -> StreamingResponse:
    """回放断点后的事件，并持续等待当前运行的后续事件。

    回放优先读每任务的运行追踪事件文件（ADR-0019），跨服务重启完整回放；
    文件缺失或读取异常时退回进程内缓冲。
    """

    executor.get_task(task_id)
    broker = run_manager.events
    cursor = broker.cursor_for(task_id, last_event_id)
    current_run = run_manager.get(task_id)
    current_run_id = (
        current_run.run_id if current_run is not None else None
    )

    async def event_stream() -> AsyncIterator[str]:
        nonlocal cursor
        yield "retry: 3000\n\n"
        # 当前无排队/运行中的执行（如服务重启后访问已完成任务）：文件
        # 回放 + 内存兜底送完积压后即结束连接；活跃执行则持续等待。
        active_run = current_run is not None and current_run.state in {
            "queued",
            "running",
            "interrupting",
        }
        # 本连接是否已送出终止事件：断点已越过终止事件的重连（回放为空）
        # 收不到终止信号，会导致客户端无限重连探测。
        sent_terminal = False
        # 首轮从事件文件回放断点之后的全部持久化事件；文件不存在（任务
        # 未运行过或无持久化）时静默跳过，由内存缓冲兜底。
        try:
            persisted = await asyncio.to_thread(
                read_trace_events,
                task_id,
                settings.trace_event_log_directory,
                after_sequence=cursor,
            )
        except (TraceEventFileNotFound, OSError):
            persisted = []
        for event in persisted:
            cursor = event.sequence
            yield encode_sse(event)
            if event.type in TERMINAL_EVENT_TYPES:
                if event.run_id == current_run_id:
                    return
                sent_terminal = True
        if not active_run and not sent_terminal:
            # 历史积压已送达但断点越过了终止事件（或文件缺失但内存有
            # 兜底）：补发最后一条终止事件作为流结束信号。重复的
            # event_id 由客户端去重，语义上只表达"任务已终态"。
            terminal = await asyncio.to_thread(
                read_last_event_of_types,
                task_id,
                settings.trace_event_log_directory,
                TERMINAL_EVENT_TYPES,
            )
            if terminal is not None:
                cursor = max(cursor, terminal.sequence)
                yield encode_sse(terminal)
        while True:
            if await request.is_disconnected():
                return
            events = await asyncio.to_thread(
                broker.wait_after,
                task_id,
                cursor,
                timeout=15.0 if active_run else 0.0,
            )
            if not events:
                if not active_run:
                    # 历史积压已全部送达（文件 + 内存兜底），连接使命完成。
                    return
                yield ": heartbeat\n\n"
                continue
            for event in events:
                cursor = event.sequence
                yield encode_sse(event)
                if (
                    event.type in TERMINAL_EVENT_TYPES
                    and event.run_id == current_run_id
                ):
                    return

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
