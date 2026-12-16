"""询鉴 FastAPI 应用工厂。"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse

from xunjianagent.api.auth import AuthStore
from xunjianagent.api.dependencies import get_authenticated_user
from xunjianagent.api.events import TaskEventBroker
from xunjianagent.api.execution import (
    ExecutionUnavailableError,
    LiveAssessmentRunner,
)
from xunjianagent.api.reports import ReportAccessError
from xunjianagent.api.routes import (
    auth_router,
    conversation_router,
    event_router,
    evolution_router,
    health_router,
    report_router,
    skill_router,
    task_router,
)
from xunjianagent.api.run_manager import (
    RunManager,
    TaskAlreadyRunningError,
    TaskNotRunningError,
)
from xunjianagent.api.schemas import ErrorResponse
from xunjianagent.api.settings import ApiSettings
from xunjianagent.api.trace_event_log import (
    TraceEventLogSink,
    max_persisted_sequence,
)
from xunjianagent.evolution.scheduler import start_daily_summary_scheduler
from xunjianagent.workflow import AssessmentTaskExecutor, WorkflowStateError

logger = logging.getLogger(__name__)


def create_app(
    *,
    settings: ApiSettings | None = None,
    task_executor: AssessmentTaskExecutor | None = None,
    run_manager: RunManager | None = None,
) -> FastAPI:
    """创建可测试、可注入依赖的询鉴 API 应用。"""

    resolved_settings = settings or ApiSettings.from_env()
    # 认证存取器先于执行器初始化：内置账号幂等种子，已改密用户不受影响。
    auth_store = AuthStore(
        resolved_settings.auth_database,
        session_ttl_hours=resolved_settings.auth_session_ttl_hours,
    )
    auth_store.seed_initial_users(resolved_settings.auth_initial_password)
    resolved_executor = task_executor or AssessmentTaskExecutor(
        state_database=resolved_settings.state_database,
        reports_directory=resolved_settings.reports_directory,
    )
    if run_manager is None:
        # 事件代理带持久化：发布即落盘 + 重启后按任务续接序号，
        # 使 SSE 回放跨重启完整且 Last-Event-ID 语义连续（ADR-0019）。
        trace_log_dir = resolved_settings.trace_event_log_directory
        trace_sinks: dict[str, TraceEventLogSink] = {}

        def persist_event(event: Any) -> None:
            # broker 在锁内调用，此处 dict 读写无需再加锁。
            sink = trace_sinks.get(event.task_id)
            if sink is None:
                sink = TraceEventLogSink(event.task_id, trace_log_dir)
                trace_sinks[event.task_id] = sink
            sink(event)

        event_broker = TaskEventBroker(
            on_publish=persist_event,
            sequence_initializer=lambda task_id: max_persisted_sequence(
                task_id,
                trace_log_dir,
            ),
        )
        run_manager = RunManager(
            LiveAssessmentRunner(resolved_settings),
            event_broker=event_broker,
        )
    resolved_run_manager = run_manager

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        # 自进化每日总结调度（catch-up 语义；可在配置中关闭）。
        evolution_scheduler_stop = start_daily_summary_scheduler(
            evolution_database=resolved_settings.evolution_database,
            workflow_database=resolved_settings.state_database,
            enabled=resolved_settings.evolution_daily_summary,
        )
        try:
            yield
        finally:
            evolution_scheduler_stop.set()
            resolved_run_manager.shutdown(wait=False)

    app = FastAPI(
        title="询鉴 API",
        summary="上市公司监管问询前瞻研判服务",
        version="0.1.0",
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )
    app.state.api_settings = resolved_settings
    app.state.task_executor = resolved_executor
    app.state.run_manager = resolved_run_manager
    app.state.auth_store = auth_store

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(resolved_settings.cors_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["Content-Disposition"],
    )

    app.include_router(health_router, prefix="/api")
    app.include_router(auth_router, prefix="/api")
    # 登录控制：健康检查与认证本身开放，业务路由一律要求 Bearer 会话令牌。
    authenticated = [Depends(get_authenticated_user)]
    app.include_router(
        task_router,
        prefix="/api",
        dependencies=authenticated,
    )
    app.include_router(
        event_router,
        prefix="/api",
        dependencies=authenticated,
    )
    app.include_router(
        report_router,
        prefix="/api",
        dependencies=authenticated,
    )
    app.include_router(
        conversation_router,
        prefix="/api",
        dependencies=authenticated,
    )
    app.include_router(
        skill_router,
        prefix="/api",
        dependencies=authenticated,
    )
    app.include_router(
        evolution_router,
        prefix="/api",
        dependencies=authenticated,
    )

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        """根路径重定向到交互式接口文档。"""

        return RedirectResponse(url="/docs")

    @app.exception_handler(KeyError)
    async def handle_missing_resource(
        _request: Request,
        error: KeyError,
    ) -> JSONResponse:
        detail = error.args[0] if error.args else "请求的资源不存在"
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content=ErrorResponse(detail=str(detail)).model_dump(),
        )

    @app.exception_handler(WorkflowStateError)
    async def handle_workflow_conflict(
        _request: Request,
        error: WorkflowStateError,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_409_CONFLICT,
            content=ErrorResponse(detail=str(error)).model_dump(),
        )

    @app.exception_handler(ValueError)
    async def handle_invalid_operation(
        _request: Request,
        error: ValueError,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content=ErrorResponse(detail=str(error)).model_dump(),
        )

    @app.exception_handler(TaskAlreadyRunningError)
    async def handle_duplicate_run(
        _request: Request,
        error: TaskAlreadyRunningError,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_409_CONFLICT,
            content=ErrorResponse(detail=str(error)).model_dump(),
        )

    @app.exception_handler(TaskNotRunningError)
    async def handle_task_not_running(
        _request: Request,
        error: TaskNotRunningError,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_409_CONFLICT,
            content=ErrorResponse(detail=str(error)).model_dump(),
        )

    @app.exception_handler(ExecutionUnavailableError)
    async def handle_execution_unavailable(
        _request: Request,
        error: ExecutionUnavailableError,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=ErrorResponse(detail=str(error)).model_dump(),
        )

    @app.exception_handler(ReportAccessError)
    async def handle_report_access_error(
        _request: Request,
        _error: ReportAccessError,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=ErrorResponse(
                detail="研判报告当前不可用，请稍后重试或联系管理员",
            ).model_dump(),
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(
        request: Request,
        error: Exception,
    ) -> JSONResponse:
        """兜底处理未分类异常：记录 traceback 并返回带原因的 JSON。

        默认行为只回纯文本 ``Internal Server Error``，前端无法展示具体
        原因，事后也无从排查；此 handler 把异常类型与信息放进 ``detail``，
        traceback 仍由 uvicorn 记录（ServerErrorMiddleware 总是重新抛出）。
        """
        logger.exception(
            "未处理异常：%s %s",
            request.method,
            request.url.path,
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=ErrorResponse(
                detail=f"服务器内部错误：{type(error).__name__}: {error}",
            ).model_dump(),
        )

    return app
