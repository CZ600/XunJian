"""API 路径下的 Agent 对话记录即时落盘。

与 ``dev/run_log.py`` 的开发观察日志互补：

- ``dev/run_log.py`` 面向 CLI，把对话累积在内存、运行结束后一次性写盘。
  一旦运行中途抛异常（如 ``WorkflowStateError``），累积的事件会全部丢失，
  无法用于排查失败任务。
- 本模块面向长期运行的 API 服务，采用 **JSONL 即时追加**：每条 model/tool
  事件到达即 ``append`` + ``flush``，崩溃前的事件都已落盘，可直接取证。

容错约定与 ``AgentConversationRecordingMiddleware`` 一致：落盘失败必须静默，
绝不能反向中断 Agent 业务执行。
"""

from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import Any
from collections.abc import Mapping

from xunjianagent.middlewares import RawAgentRecordSink


class JsonlConversationLogSink:
    """把每条 Agent 对话事件即时追加到 ``<directory>/<task_id>.jsonl``。

    每个 ``__call__`` 写入一行 JSON 后立即 flush，保证崩溃现场可取证。
    任何 IO/序列化异常都被吞掉（开发记录不影响业务）。
    """

    def __init__(self, task_id: str, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self._task_id = task_id
        self._path = directory / f"{task_id}.jsonl"

    def __call__(self, kind: str, value: Any) -> None:
        record = {
            "ts": datetime.now(UTC).isoformat(),
            "task_id": self._task_id,
            "kind": kind,
            "record": _to_json_value(value),
        }
        try:
            line = json.dumps(record, ensure_ascii=False)
        except Exception:
            # value 已尽力转为 JSON 安全值；此处兜底，确保不抛错。
            return
        try:
            with self._path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
                handle.flush()
        except Exception:
            return


def build_agent_conversation_sink(
    task_id: str | None,
    directory: Path | None,
) -> RawAgentRecordSink | None:
    """构造对话记录 sink；缺少必要输入时返回 None（保持原行为）。

    Args:
        task_id: 研判任务编号；为 None 时不落盘（如 validate 预热路径）。
        directory: 日志目录；为 None 时不落盘。
    """

    if not task_id or directory is None:
        return None
    return JsonlConversationLogSink(task_id, directory)


def _to_json_value(value: Any) -> Any:
    """把任意对象转为 JSON 安全值（与 dev/run_log.py 思路一致，独立实现）。"""

    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Enum):
        return _to_json_value(value.value)
    if isinstance(value, bytes):
        return {"encoding": "hex", "data": value.hex()}
    if callable(getattr(type(value), "model_dump", None)):
        # pydantic / AgentScope 状态对象
        return _to_json_value(value.model_dump(mode="json"))
    if is_dataclass(value) and not isinstance(value, type):
        return _to_json_value(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _to_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_to_json_value(item) for item in value]
    if isinstance(value, BaseException):
        return {
            "type": _qualified_type_name(value),
            "message": str(value),
            "arguments": _to_json_value(value.args),
        }
    if callable(getattr(type(value), "to_dict", None)):
        try:
            return _to_json_value(value.to_dict())
        except Exception:
            pass
    return {
        "type": _qualified_type_name(value),
        "representation": repr(value),
    }


def _qualified_type_name(value: Any) -> str:
    value_type = type(value)
    return f"{value_type.__module__}.{value_type.__qualname__}"
