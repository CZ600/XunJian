"""MCP server 的 stdio 端到端测试：真实子进程 + JSON-RPC 握手与工具调用。

对齐 dsh `@dsh-mcp-client`（stdio）的实际接入路径：initialize →
notifications/initialized → tools/list → tools/call。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading

#: 单条响应的等待上限：子进程冷导入约 10 秒级，留足裕量。
_READ_TIMEOUT_SECONDS = 90.0

_TOOL_NAMES = {
    "create_assessment_task",
    "start_assessment_run",
    "get_assessment_status",
    "get_assessment_report",
    "list_assessment_tasks",
    "retry_assessment_task",
    "interrupt_assessment_task",
}


def _child_env(tmp_path) -> dict[str, str]:
    return {
        **os.environ,
        # 隔离开发机 .env 与真实数据目录；状态库落在临时目录。
        "XUNJIAN_SKIP_DOTENV": "1",
        "XUNJIAN_API_STATE_DATABASE": str(tmp_path / "workflow.sqlite3"),
        "XUNJIAN_API_REPORTS_DIRECTORY": str(tmp_path / "reports"),
        "XUNJIAN_API_EVOLUTION_DATABASE": str(tmp_path / "evolution.sqlite3"),
        "XUNJIAN_API_AUTH_DATABASE": str(tmp_path / "auth.sqlite3"),
        "XUNJIAN_AGENT_CONVERSATION_LOG_DIRECTORY": str(tmp_path / "conversations"),
        "XUNJIAN_TRACE_EVENT_LOG_DIRECTORY": str(tmp_path / "trace-events"),
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8",
    }


def _send(proc: subprocess.Popen, payload: dict) -> None:
    assert proc.stdin is not None
    proc.stdin.write((json.dumps(payload) + "\n").encode("utf-8"))
    proc.stdin.flush()


def _read_response(proc: subprocess.Popen) -> dict:
    reader: dict[str, str] = {}

    def _readline() -> None:
        assert proc.stdout is not None
        reader["line"] = proc.stdout.readline().decode("utf-8")

    thread = threading.Thread(target=_readline, daemon=True)
    thread.start()
    thread.join(timeout=_READ_TIMEOUT_SECONDS)
    if thread.is_alive() or not reader.get("line"):
        proc.kill()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        raise AssertionError(
            f"MCP server 未按期返回响应；stderr 末尾：\n{stderr[-2000:]}",
        )
    return json.loads(reader["line"])


def test_stdio_server_handshake_tool_list_and_call(tmp_path) -> None:
    proc = subprocess.Popen(
        [sys.executable, "-m", "xunjianagent.mcp_server"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=_child_env(tmp_path),
    )
    try:
        _send(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "pytest-stdio", "version": "0"},
                },
            },
        )
        init = _read_response(proc)
        assert init["result"]["serverInfo"]["name"] == "xunjian"
        # server instructions 会并入 dsh 系统提示，必须携带使用引导。
        assert "create_assessment_task" in init["result"]["instructions"]

        _send(proc, {"jsonrpc": "2.0", "method": "notifications/initialized"})

        _send(proc, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        listed = _read_response(proc)
        names = {tool["name"] for tool in listed["result"]["tools"]}
        assert names == _TOOL_NAMES

        _send(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "list_assessment_tasks",
                    "arguments": {},
                },
            },
        )
        call = _read_response(proc)
        assert call.get("error") is None
        payload = call["result"]
        structured = payload.get("structuredContent")
        if structured is None:
            structured = json.loads(payload["content"][0]["text"])
        assert structured["total"] == 0
        assert structured["items"] == []
    finally:
        if proc.stdin is not None:
            proc.stdin.close()
        proc.terminate()
        proc.wait(timeout=15)
