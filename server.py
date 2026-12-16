"""询鉴打包入口：启动内嵌 Web 服务（前端 + API + agent）。

本模块是 PyInstaller 打包的主入口脚本。它在单一可执行程序内同时提供：
- 后端 FastAPI/uvicorn 服务（含 agent 研判主线）；
- 前端 SPA 静态资源托管（front/dist）。

运行后默认访问 http://127.0.0.1:8000；若端口被占用，程序会逐个尝试后续
端口，最远到 9000。开发模式下也可直接运行 ``python server.py``，此时行为
等同于在项目根启动开发服务（前端需已构建）。
"""

from __future__ import annotations

import importlib
import os
import socket
import sys
import threading
import webbrowser
from pathlib import Path


MAX_STARTUP_PORT = 9000


def _is_frozen() -> bool:
    """是否运行在 PyInstaller 打包环境中。"""

    return getattr(sys, "frozen", False)


def resource_root() -> Path:
    """只读资源根：frozen 时为 ``sys._MEIPASS``，否则为项目根。"""

    if _is_frozen():
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass is not None:
            return Path(meipass)
    return Path(__file__).resolve().parent


def data_root() -> Path:
    """可写数据根：frozen 时为可执行文件所在目录，否则为项目根。"""

    if _is_frozen():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def _load_dotenv() -> None:
    """加载 ``.env`` 配置（仅设置尚未设置的变量）。

    frozen 模式读可执行文件同级目录的 ``.env``；源码模式读项目根的
    ``.env``，使 Linux 服务器上直接 ``python server.py`` 部署时同样从
    ``.env`` 注入运行参数。文件不存在则静默跳过。
    """

    env_path = data_root() / ".env"
    if not env_path.is_file():
        return
    # utf-8-sig 同时兼容普通 UTF-8 与 Windows 编辑器可能写入的 BOM。
    for line in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        if key and key not in os.environ:
            os.environ[key] = value


def _frontend_dir() -> Path:
    """前端构建产物目录：优先 ``web/``，缺失时回退 ``front/dist``。

    两种目录形态都可能出现：本地开发与便携版打包使用 ``web/`` 副本；
    仅包含源码仓库的部署环境（front 构建产物未被 git 跟踪）可用
    ``pnpm build`` 生成的 ``front/dist``。
    """

    root = resource_root()
    for candidate in (root / "web", root / "front" / "dist"):
        if (candidate / "index.html").is_file():
            return candidate
    return root / "web"


def _mount_frontend(app, web_dir: Path) -> None:
    """挂载前端 SPA 静态资源。

    - 根路径 ``/`` 返回 ``index.html``（覆盖应用工厂里的"重定向到 /docs"行为）；
    - 其余匹配不到的 GET 请求回退到 ``index.html``，支持前端 history 路由。

    已注册的 ``/api/*``、``/docs``、``/openapi.json`` 等路由优先匹配，
    本 catch-all 路由优先级最低，故不会拦截 API。
    """

    from fastapi.responses import FileResponse

    if not web_dir.is_dir():
        return

    index_file = web_dir / "index.html"

    # 移除应用工厂为根路径注册的"重定向到 /docs"路由，改由前端接管。
    app.router.routes = [
        route
        for route in app.router.routes
        if not _is_root_redirect(route)
    ]

    @app.get("/", include_in_schema=False)
    async def _root():
        if index_file.is_file():
            return FileResponse(index_file)
        return FileResponse(web_dir / "index.html")

    @app.get("/{full_path:path}", include_in_schema=False)
    async def _spa_fallback(full_path: str):
        # 命中具体静态文件则直接返回（assets/*.js、字体等）。
        target = web_dir / full_path
        if full_path and target.is_file():
            return FileResponse(target)
        # 其余路径（SPA 内部路由）回退到 index.html。
        if index_file.is_file():
            return FileResponse(index_file)
        # 前端缺失时让 FastAPI 走默认 404。
        return FileResponse(web_dir / full_path)


def _is_root_redirect(route) -> bool:
    """判断路由是否为应用工厂注册的 ``GET /`` → /docs 重定向。"""

    # 仅针对 GET 且路径恰为 "/" 的路由，避免误删其他路由。
    methods = getattr(route, "methods", None) or set()
    return "/" == getattr(route, "path", None) and "GET" in methods


def _inject_runtime_paths() -> None:
    """通过环境变量注入 frozen 模式下的路径（复用 ApiSettings 覆盖机制）。

    - 可写数据（状态库、认证库、进化库、报告与日志）落到 exe 同级的
      ``data/`` 子目录；
    - 体积较大的 MinerU 公司全文库保持外置，便于单独更新而无需重打 exe。
    仅在尚未显式设置时生效，允许用户用环境变量进一步覆盖。
    """

    package_data = data_root() / "data"
    os.environ.setdefault(
        "XUNJIAN_API_STATE_DATABASE",
        str(package_data / "workflow-state.sqlite3"),
    )
    os.environ.setdefault(
        "XUNJIAN_API_AUTH_DATABASE",
        str(package_data / "auth.sqlite3"),
    )
    os.environ.setdefault(
        "XUNJIAN_API_EVOLUTION_DATABASE",
        str(package_data / "evolution.sqlite3"),
    )
    os.environ.setdefault(
        "XUNJIAN_API_REPORTS_DIRECTORY",
        str(package_data / "reports"),
    )
    os.environ.setdefault(
        "XUNJIAN_AGENT_CONVERSATION_LOG_DIRECTORY",
        str(package_data / "logs" / "agent-conversations"),
    )
    os.environ.setdefault(
        "XUNJIAN_TRACE_EVENT_LOG_DIRECTORY",
        str(package_data / "logs" / "trace-events"),
    )
    packaged_company_db = (
        package_data / "company-info" / "mineru_testset_content.sqlite3"
    )
    configured_company_db = os.environ.get(
        "XUNJIAN_API_COMPANY_INFO_DB",
        "",
    ).strip()
    legacy_company_db = Path(
        "var/mineru_testset/mineru_testset_content.sqlite3"
    )
    # 2026-08-31 之前生成的便携版 .env.example 沿用了开发目录。用户把它
    # 复制为 .env 后会覆盖上面的便携版默认值，导致所有公司都显示资料缺失。
    # 仅在 frozen 且旧路径确实不存在时迁移；显式绝对路径和仍有效的旧目录保留。
    uses_missing_legacy_path = (
        _is_frozen()
        and bool(configured_company_db)
        and not Path(configured_company_db).is_absolute()
        and Path(configured_company_db) == legacy_company_db
        and not (data_root() / legacy_company_db).is_file()
    )
    if not configured_company_db or uses_missing_legacy_path:
        os.environ["XUNJIAN_API_COMPANY_INFO_DB"] = str(packaged_company_db)


def _open_browser_later(url: str) -> None:
    """稍后打开浏览器，避免浏览器早于监听端口就绪。"""

    timer = threading.Timer(1.0, webbrowser.open, args=(url,))
    timer.daemon = True
    timer.start()


def _bind_available_socket(
    host: str,
    start_port: int,
    end_port: int = MAX_STARTUP_PORT,
) -> tuple[socket.socket, int]:
    """绑定首个可用 TCP 端口，并保留 socket 以避免端口被再次抢占。"""

    if not 1 <= start_port <= end_port <= 65535:
        raise RuntimeError(
            f"启动端口范围无效：{start_port}-{end_port}，"
            "端口必须位于 1-65535 且起始端口不能大于结束端口。"
        )

    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    last_error: OSError | None = None
    for port in range(start_port, end_port + 1):
        listener = socket.socket(family=family, type=socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            listener.bind((host, port))
        except OSError as exc:
            last_error = exc
            listener.close()
            continue
        listener.set_inheritable(True)
        return listener, port

    detail = f"：{last_error}" if last_error is not None else ""
    raise RuntimeError(
        f"端口 {start_port}-{end_port} 均不可用，程序无法启动{detail}"
    )


def _browser_host(host: str) -> str:
    """把监听所有网卡的地址转换为本机浏览器可访问的地址。"""

    if host in {"0.0.0.0", "::", "[::]"}:
        return "127.0.0.1"
    return host


def _run_packaging_self_test() -> None:
    """验证 frozen 运行时能加载 LightGBM Python API、DLL 和实际模型。"""

    lightgbm = importlib.import_module("lightgbm")
    booster_type = getattr(lightgbm, "Booster", None)
    if booster_type is None:
        raise RuntimeError("打包后的 lightgbm 缺少 Booster")
    model_path = (
        resource_root()
        / "xunjianagent"
        / "LightGBM"
        / "models"
        / "model_annual.txt"
    )
    if not model_path.is_file():
        raise RuntimeError(f"打包后的 LightGBM 模型不存在：{model_path}")
    booster = booster_type(model_file=str(model_path))
    tree_count = booster.num_trees()
    if tree_count <= 0:
        raise RuntimeError("打包后的 LightGBM 模型未包含有效决策树")
    print(
        "PACKAGING_SELF_TEST_OK "
        f"lightgbm={getattr(lightgbm, '__version__', 'unknown')} "
        f"trees={tree_count}",
        flush=True,
    )
    _self_test_case_index()


def _self_test_case_index() -> None:
    """验证 frozen 运行时能加载 RAG 向量索引（sqlite-vec 扩展链路）。

    仅在索引文件存在时执行：精简便携版随包携带 ``var/case-index``，
    必须确认 ``sqlite_vec``（rag_cases 中为函数内导入，静态收集易漏）
    与其 vec0 扩展可用；不带索引的分发形态（如全量便携版）跳过本项。
    """

    index_db = data_root() / "var" / "case-index" / "case_index.sqlite3"
    if not index_db.is_file():
        return

    import sqlite3

    import sqlite_vec

    connection = sqlite3.connect(str(index_db))
    try:
        # 与 rag_cases 的加载约定一致：先授权扩展加载，用完即关。
        connection.enable_load_extension(True)
        sqlite_vec.load(connection)
        connection.enable_load_extension(False)
        row_count = connection.execute(
            "select count(*) from case_vec_rowids",
        ).fetchone()[0]
    finally:
        connection.close()
    if not row_count:
        raise RuntimeError("打包后的 RAG 向量索引为空")
    print(f"PACKAGING_SELF_TEST_CASE_INDEX_OK vectors={row_count}", flush=True)


def main() -> None:
    """启动内嵌 Web 服务。"""

    if sys.argv[1:] == ["--packaging-self-test"]:
        _run_packaging_self_test()
        return

    _load_dotenv()
    _inject_runtime_paths()

    # 直接 import（非字符串 import path），规避 PyInstaller 静态分析盲区。
    import uvicorn

    from xunjianagent.api.app import create_app
    from xunjianagent.api.settings import ApiSettings

    settings = ApiSettings.from_env()
    app = create_app(settings=settings)
    _mount_frontend(app, _frontend_dir())

    listener, selected_port = _bind_available_socket(
        settings.host,
        settings.port,
        max(settings.port, MAX_STARTUP_PORT),
    )

    config = uvicorn.Config(
        app,
        host=settings.host,
        port=selected_port,
        log_level="info",
    )
    server = uvicorn.Server(config)
    browser_url = f"http://{_browser_host(settings.host)}:{selected_port}"
    if selected_port != settings.port:
        print(
            f"端口 {settings.port} 已被占用，已自动改用 {selected_port}。",
            flush=True,
        )
    print(f"服务地址：{browser_url}", flush=True)
    # frozen 模式下自动打开浏览器，提供"双击即用"体验。
    if _is_frozen():
        _open_browser_later(browser_url)
    try:
        server.run(sockets=[listener])
    finally:
        listener.close()


if __name__ == "__main__":
    main()
