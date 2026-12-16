"""研判报告读取与下载路由。"""

from urllib.parse import quote

from fastapi import APIRouter, Response

from xunjianagent.api.dependencies import (
    ApiSettingsDependency,
    TaskExecutorDependency,
)
from xunjianagent.api.reports import download_report, read_report


router = APIRouter(prefix="/assessment-tasks", tags=["assessment-reports"])


@router.get(
    "/{task_id}/report",
    summary="读取研判报告",
    response_class=Response,
)
def get_assessment_report(
    task_id: str,
    executor: TaskExecutorDependency,
    settings: ApiSettingsDependency,
) -> Response:
    """返回按权威业务状态实时渲染或从有效缓存读取的 HTML。"""

    document = read_report(executor.get_task(task_id), settings)
    return Response(
        content=document.content_bytes,
        media_type="text/html",
        headers={
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": (
                "default-src 'none'; style-src 'unsafe-inline'; img-src data:"
            ),
        },
    )


@router.get(
    "/{task_id}/report/download",
    summary="下载研判报告",
    response_class=Response,
)
def download_assessment_report(
    task_id: str,
    executor: TaskExecutorDependency,
    settings: ApiSettingsDependency,
) -> Response:
    """下载与查看接口完全相同的 HTML，并尽力更新本地缓存。"""

    document = download_report(executor.get_task(task_id), settings)
    return Response(
        content=document.content_bytes,
        media_type="text/html",
        headers={
            "Content-Disposition": (
                f'attachment; filename="{document.filename}"; '
                f"filename*=UTF-8''{quote(document.filename)}"
            ),
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": "default-src 'none'",
        },
    )
