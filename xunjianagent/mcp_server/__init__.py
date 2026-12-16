"""询鉴 MCP server：把研判工作流以 MCP 工具形式暴露给 dsh 等 agent 宿主。

进程内组装（对齐 ``api/app.py`` 工厂）：``AssessmentTaskExecutor`` +
``RunManager``，工作流本体原样运行，不重写、不经 HTTP。重依赖
（agentscope/torch 链，约 10 秒级导入）在 ``assemble_runtime`` 内延迟导入，
并由 ``LazyRuntime`` 移到后台预热，保证 tools/list 握手不被阻塞。
"""

from xunjianagent.mcp_server.runtime import (
    LazyRuntime,
    McpRuntime,
    assemble_runtime,
    load_dotenv,
)
from xunjianagent.mcp_server.server import build_server, main

__all__ = [
    "LazyRuntime",
    "McpRuntime",
    "assemble_runtime",
    "build_server",
    "load_dotenv",
    "main",
]
