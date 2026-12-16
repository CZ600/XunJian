"""MCP server 进程内运行时的延迟装配。

与 ``api/app.py`` 应用工厂保持同构（settings → executor → 事件代理 →
RunManager），但不启动 FastAPI、认证与自进化调度器：认证只属于 HTTP
边界；自进化每日总结归 Web 服务进程所有，避免多进程重复总结。

重依赖（agentscope/torch 链）经 ``assemble_runtime`` 内的函数级导入延迟
加载；``LazyRuntime`` 再把它移入后台预热线程，使 MCP 握手（tools/list）
在进程启动后立即可用。
"""

from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from xunjianagent.api.settings import ApiSettings

if TYPE_CHECKING:
    from xunjianagent.api.run_manager import RunManager
    from xunjianagent.workflow import AssessmentTaskExecutor


logger = logging.getLogger(__name__)

#: 项目根目录（``xunjianagent/mcp_server/runtime.py`` 向上三级）。
_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_dotenv(dotenv_path: Path | None = None) -> None:
    """从项目根目录加载 ``.env`` 到环境变量（仅设置尚未设置的变量）。

    dsh 拉起 stdio 子进程时会清洗名字含 KEY/PASSWORD/SECRET/TOKEN 与
    ``DSH_*`` 的环境变量，模型密钥无法经宿主配置安全传入，因此 MCP server
    入口必须自行加载 ``.env``。行为与 ``user_cli._load_dotenv`` 一致；
    设置 ``XUNJIAN_SKIP_DOTENV=1`` 可跳过（供测试使用）。
    """

    if os.environ.get("XUNJIAN_SKIP_DOTENV"):
        return
    if dotenv_path is None:
        dotenv_path = _PROJECT_ROOT / ".env"
    if not dotenv_path.is_file():
        return
    for line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        if key and key not in os.environ:
            os.environ[key] = value


@dataclass(slots=True)
class McpRuntime:
    """MCP 工具共享的服务对象集合。"""

    settings: ApiSettings
    executor: AssessmentTaskExecutor
    run_manager: RunManager


def assemble_runtime(settings: ApiSettings | None = None) -> McpRuntime:
    """装配执行器与后台运行管理器（导入在此处才发生，约 10 秒级）。"""

    from xunjianagent.api.events import TaskEventBroker
    from xunjianagent.api.execution import LiveAssessmentRunner
    from xunjianagent.api.run_manager import RunManager
    from xunjianagent.api.trace_event_log import (
        TraceEventLogSink,
        max_persisted_sequence,
    )
    from xunjianagent.workflow import AssessmentTaskExecutor

    resolved = settings or ApiSettings.from_env()
    executor = AssessmentTaskExecutor(
        state_database=resolved.state_database,
        reports_directory=resolved.reports_directory,
    )
    # 事件代理带持久化：发布即落盘 + 按任务续接序号，与 api/app.py 一致
    #（ADR-0019），保证 SSE 落盘文件在 Web UI 侧仍可回放。
    trace_log_dir = resolved.trace_event_log_directory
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
        LiveAssessmentRunner(resolved),
        event_broker=event_broker,
    )
    return McpRuntime(
        settings=resolved,
        executor=executor,
        run_manager=run_manager,
    )


class LazyRuntime:
    """延迟装配句柄：重模块导入不阻塞 MCP 握手。

    dsh 启动时阻塞等待 MCP 连接就绪，工具注册必须即时完成；
    ``warm_up`` 在后台线程预装配运行时，``get`` 保证只在装配完成后返回
    （预热失败则首次调用时重试并把配置错误抛给会话模型）。
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._runtime: McpRuntime | None = None

    def warm_up(self) -> None:
        """在后台线程预装配运行时；失败只记日志，不阻塞进程启动。"""

        def _assemble() -> None:
            try:
                runtime = assemble_runtime()
            except Exception:
                logger.warning(
                    "MCP 运行时后台预热失败，将在首次工具调用时重试",
                    exc_info=True,
                )
                return
            with self._lock:
                if self._runtime is None:
                    self._runtime = runtime

        threading.Thread(
            target=_assemble,
            name="xunjian-mcp-warmup",
            daemon=True,
        ).start()

    def get(self) -> McpRuntime:
        """返回运行时；尚未就绪时在调用线程装配（可能耗时数秒）。"""

        with self._lock:
            if self._runtime is None:
                self._runtime = assemble_runtime()
            return self._runtime

    def shutdown(self) -> None:
        """进程退出时释放后台运行管理器的线程池（未装配则无事可做）。"""

        with self._lock:
            runtime, self._runtime = self._runtime, None
        if runtime is not None:
            runtime.run_manager.shutdown(wait=False)
