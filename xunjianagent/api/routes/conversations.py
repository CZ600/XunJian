"""历史记录浏览路由：对话明细 / LLM 指标 / 重试错误。

挂在 ``/api/assessment-tasks`` prefix 下，与 tasks.py 共享路径空间。
三类数据都按 ``task_id`` 索引，任务不存在时由全局 KeyError handler 返回 404。
"""

from typing import Literal

from fastapi import APIRouter, Query

from xunjianagent.api.conversation_reader import (
    DEFAULT_PAGE_SIZE,
    find_call_records,
    read_conversation_page,
)
from xunjianagent.api.dependencies import (
    ApiSettingsDependency,
    TaskExecutorDependency,
)
from xunjianagent.api.schemas import (
    ConversationCallDetailResponse,
    ConversationEventResponse,
    ConversationPageResponse,
    LlmMetricItem,
    LlmMetricsResponse,
    RetryItem,
    RunRetriesResponse,
)
from xunjianagent.workflow.storage import SQLiteWorkflowStorage

router = APIRouter(prefix="/assessment-tasks", tags=["history"])


@router.get(
    "/{task_id}/conversation",
    response_model=ConversationPageResponse,
    summary="分页读取任务对话明细",
)
def get_conversation(
    task_id: str,
    executor: TaskExecutorDependency,
    settings: ApiSettingsDependency,
    offset: int = 0,
    limit: int = DEFAULT_PAGE_SIZE,
    kind: str | None = None,
) -> ConversationPageResponse:
    """按行号分页读取 ``<task_id>.jsonl`` 对话事件。

    - ``offset`` / ``limit``：行号分页（0 基，默认每页 50 条）。
    - ``kind``：可选事件类型过滤（如 ``model_call.output``）。
    - 文件不存在时返回 404（任务未运行过或日志已清理）。
    """

    executor.get_task(task_id)  # 校验任务存在，不存在抛 KeyError → 404
    page = read_conversation_page(
        task_id,
        settings.agent_conversation_log_directory,
        offset=offset,
        limit=limit,
        kind=kind,
    )
    return ConversationPageResponse(
        task_id=page.task_id,
        total=page.total,
        offset=page.offset,
        limit=page.limit,
        has_more=page.has_more,
        events=[
            ConversationEventResponse(
                line=e.line,
                ts=e.ts,
                kind=e.kind,
                record=e.record,
            )
            for e in page.events
        ],
    )


@router.get(
    "/{task_id}/conversation/call",
    response_model=ConversationCallDetailResponse,
    summary="按调用编号读取单次调用明细",
)
def get_conversation_call(
    task_id: str,
    executor: TaskExecutorDependency,
    settings: ApiSettingsDependency,
    agent: str,
    call: int,
    kind: Literal["model", "tool"],
    occurrence: int = Query(ge=1),
    session: str | None = None,
) -> ConversationCallDetailResponse:
    """返回该次调用的全部对话记录（input/output/error）。

    - ``agent`` / ``call``：运行追踪摘要事件里的 Agent 名与调用编号。
    - ``kind``：区分独立计数的模型调用与工具调用。
    - ``occurrence``：区分 Agent 重建、计数器归零后的同编号调用。
    - ``session``：可选的 Agent 会话标识，用于区分同名 Agent。
    - 文件不存在时返回 404（任务未运行过或日志已清理）。
    """

    executor.get_task(task_id)  # 校验任务存在，不存在抛 KeyError → 404
    events = find_call_records(
        task_id,
        settings.agent_conversation_log_directory,
        agent_name=agent,
        call=call,
        session_id=session,
        call_kind=kind,
        occurrence=occurrence,
    )
    return ConversationCallDetailResponse(
        task_id=task_id,
        agent=agent,
        call=call,
        kind=kind,
        occurrence=occurrence,
        events=[
            ConversationEventResponse(
                line=e.line,
                ts=e.ts,
                kind=e.kind,
                record=e.record,
            )
            for e in events
        ],
    )


@router.get(
    "/{task_id}/metrics",
    response_model=LlmMetricsResponse,
    summary="读取任务 LLM 指标",
)
def get_llm_metrics(
    task_id: str,
    executor: TaskExecutorDependency,
    settings: ApiSettingsDependency,
) -> LlmMetricsResponse:
    """返回任务各 agent 的 token 消耗、调用次数和耗时。"""

    executor.get_task(task_id)
    storage = SQLiteWorkflowStorage(settings.state_database)
    metrics = storage.list_llm_metrics(task_id)
    return LlmMetricsResponse(
        task_id=task_id,
        metrics=[LlmMetricItem(**row) for row in metrics],
    )


@router.get(
    "/{task_id}/retries",
    response_model=RunRetriesResponse,
    summary="读取任务重试与错误记录",
)
def get_run_retries(
    task_id: str,
    executor: TaskExecutorDependency,
    settings: ApiSettingsDependency,
) -> RunRetriesResponse:
    """返回任务的阶段重试、API 错误和任务级失败记录。"""

    executor.get_task(task_id)
    storage = SQLiteWorkflowStorage(settings.state_database)
    retries = storage.list_run_retries(task_id)
    return RunRetriesResponse(
        task_id=task_id,
        retries=[RetryItem(**row) for row in retries],
    )
