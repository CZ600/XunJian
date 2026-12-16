"""FastAPI 依赖装配。"""

from __future__ import annotations

from typing import Annotated, cast

from fastapi import Depends, HTTPException, Request, status

from xunjianagent.api.auth import AuthStore, UserRecord
from xunjianagent.api.run_manager import RunManager
from xunjianagent.api.settings import ApiSettings
from xunjianagent.workflow import AssessmentTaskExecutor


def get_api_settings(request: Request) -> ApiSettings:
    """读取应用启动时固定的 API 配置。"""

    return cast(ApiSettings, request.app.state.api_settings)


def get_task_executor(request: Request) -> AssessmentTaskExecutor:
    """读取应用级研判任务执行器。"""

    return cast(AssessmentTaskExecutor, request.app.state.task_executor)


def get_run_manager(request: Request) -> RunManager:
    """读取应用级后台运行管理器。"""

    return cast(RunManager, request.app.state.run_manager)


def get_auth_store(request: Request) -> AuthStore:
    """读取应用级认证存取器。"""

    return cast(AuthStore, request.app.state.auth_store)


def get_authenticated_user(
    request: Request,
    store: Annotated[AuthStore, Depends(get_auth_store)],
) -> UserRecord:
    """校验 Bearer 会话令牌，返回当前登录用户。"""

    header = request.headers.get("Authorization", "")
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="缺少 Bearer 认证令牌",
            headers={"WWW-Authenticate": "Bearer"},
        )
    user = store.resolve_session(token.strip())
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="认证令牌无效或已过期，请重新登录",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


ApiSettingsDependency = Annotated[ApiSettings, Depends(get_api_settings)]
TaskExecutorDependency = Annotated[
    AssessmentTaskExecutor,
    Depends(get_task_executor),
]
RunManagerDependency = Annotated[RunManager, Depends(get_run_manager)]
AuthStoreDependency = Annotated[AuthStore, Depends(get_auth_store)]
CurrentUserDependency = Annotated[UserRecord, Depends(get_authenticated_user)]
