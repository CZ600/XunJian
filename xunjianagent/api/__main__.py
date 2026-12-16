"""使用 ``python -m xunjianagent.api`` 启动本地 API。"""

from __future__ import annotations

import uvicorn

from xunjianagent.api import ApiSettings


def main() -> None:
    """启动单进程开发服务器。"""

    settings = ApiSettings.from_env()
    uvicorn.run(
        "xunjianagent.api.app:create_app",
        factory=True,
        host=settings.host,
        port=settings.port,
        reload=False,
    )


if __name__ == "__main__":
    main()
