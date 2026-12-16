"""服务健康检查路由。"""

from __future__ import annotations

import os

from fastapi import APIRouter

from xunjianagent.api.schemas import HealthResponse


router = APIRouter(tags=["system"])

_MODEL_VARIABLES = (
    "XUNJIAN_OPENAI_BASE_URL",
    "XUNJIAN_OPENAI_API_KEY",
    "XUNJIAN_MODEL_NAME",
)


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="检查询鉴 API 服务状态",
)
def health() -> HealthResponse:
    """返回进程存活状态，不主动连接模型服务。"""

    return HealthResponse(
        status="ok",
        service="xunjian-agent-api",
        version="0.1.0",
        model_configured=all(
            os.environ.get(variable, "").strip()
            for variable in _MODEL_VARIABLES
        ),
    )
