"""认证与用户管理路由。

登录接口开放，其余接口都要求 ``Authorization: Bearer <token>``。
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status

from xunjianagent.api.auth import (
    AuthenticationError,
    AuthStore,
    PasswordPolicyError,
)
from xunjianagent.api.dependencies import (
    AuthStoreDependency,
    CurrentUserDependency,
)
from xunjianagent.api.schemas import (
    AuthenticatedUserResponse,
    ChangePasswordRequest,
    LoginRequest,
    LoginResponse,
    UserListResponse,
)


router = APIRouter(prefix="/auth", tags=["auth"])


def _bearer_token(request: Request) -> str:
    """从 Authorization 头解析 Bearer 令牌。"""

    header = request.headers.get("Authorization", "")
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="缺少 Bearer 认证令牌",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return token.strip()


@router.post(
    "/login",
    response_model=LoginResponse,
    summary="用户名密码登录",
)
def login(
    body: LoginRequest,
    store: AuthStoreDependency,
) -> LoginResponse:
    """校验口令哈希并创建会话；失败时返回统一的 401 提示。"""

    try:
        session = store.authenticate(body.username, body.password)
    except AuthenticationError as error:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(error),
        ) from error
    return LoginResponse(
        token=session.token,
        username=session.username,
        expires_at=session.expires_at,
    )


@router.post(
    "/logout",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="注销当前会话",
)
def logout(
    request: Request,
    store: AuthStoreDependency,
) -> None:
    """删除当前令牌对应的会话记录。"""

    store.revoke_session(_bearer_token(request))


@router.get(
    "/me",
    response_model=AuthenticatedUserResponse,
    summary="读取当前登录用户",
)
def whoami(
    user: CurrentUserDependency,
) -> AuthenticatedUserResponse:
    """返回当前会话绑定的用户信息。"""

    return AuthenticatedUserResponse(
        username=user.username,
        created_at=user.created_at,
        updated_at=user.updated_at,
    )


@router.get(
    "/users",
    response_model=UserListResponse,
    summary="列出全部用户",
)
def list_users(
    store: AuthStoreDependency,
    _user: CurrentUserDependency,
) -> UserListResponse:
    """按用户名列出全部账户，不返回口令哈希。"""

    items = [
        AuthenticatedUserResponse(
            username=record.username,
            created_at=record.created_at,
            updated_at=record.updated_at,
        )
        for record in store.list_users()
    ]
    return UserListResponse(items=items, total=len(items))


@router.put(
    "/me/password",
    response_model=AuthenticatedUserResponse,
    summary="修改本人密码",
)
def change_password(
    body: ChangePasswordRequest,
    request: Request,
    user: CurrentUserDependency,
    store: AuthStoreDependency,
) -> AuthenticatedUserResponse:
    """校验旧密码后更新哈希，并注销本人其余会话，保留当前会话。"""

    try:
        store.change_password(
            user.username,
            old_password=body.old_password,
            new_password=body.new_password,
            keep_token=_bearer_token(request),
        )
    except AuthenticationError as error:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="原密码不正确",
        ) from error
    except PasswordPolicyError as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(error),
        ) from error
    record = next(
        (
            item
            for item in store.list_users()
            if item.username == user.username
        ),
        None,
    )
    if record is None:  # pragma: no cover - change_password 成功后用户必然存在
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="用户状态读取失败",
        )
    return AuthenticatedUserResponse(
        username=record.username,
        created_at=record.created_at,
        updated_at=record.updated_at,
    )
