"""开发 E2E 的即时、统一运行追踪。"""

from __future__ import annotations

import hashlib
import json
import sys
import traceback
from collections.abc import Callable, Mapping
from dataclasses import asdict, is_dataclass
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from threading import RLock
from typing import Any, TextIO

from xunjianagent.runtime_observation import RuntimeObservation


FORMAT_VERSION = "1.0"
_SENSITIVE_FIELDS = {
    "api_key",
    "authorization",
    "access_token",
    "refresh_token",
    "password",
    "secret",
    "cookie",
}
_SNAPSHOT_CATEGORIES = {"checkpoint", "recovery"}
_SNAPSHOT_NAMES = {
    "agent_state_saved",
    "agent_state_save_failed",
    "agent_state_restored",
    "business_state_fallback",
}


class DevelopmentRunRecorder:
    """把所有开发观测即时写进同一条线程安全 JSONL 事件流。"""

    def __init__(
        self,
        path: Path,
        *,
        run_id: str,
        selected_stage: str,
        secrets: tuple[str, ...] = (),
        warning_stream: TextIO | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.path = path
        self.run_id = run_id
        self.selected_stage = selected_stage
        self._secrets = secrets
        self._warning_stream = warning_stream or sys.stderr
        self._on_event = on_event
        self._lock = RLock()
        self._sequence = 0
        self._written_count = 0
        self._last_written_sequence = 0
        self._log_complete = True
        self._warned = False
        self._message_ids: dict[str, str] = {}
        self._next_message = 1
        self._agent_instances: dict[str, int] = {}
        path.parent.mkdir(parents=True, exist_ok=True)
        # 启动写入必须真实成功；这里的异常由 CLI 作为配置错误处理。
        self._handle = path.open("a", encoding="utf-8", newline="\n")
        self.record_event(
            "cli_started",
            {"events_path": str(path)},
            category="cli",
        )
        if not self._log_complete:
            self.close()
            raise OSError(f"无法写入首条开发运行事件：{path}")

    @property
    def event_count(self) -> int:
        return self._written_count

    @property
    def last_sequence(self) -> int:
        return self._last_written_sequence

    @property
    def log_complete(self) -> bool:
        return self._log_complete

    def close(self) -> None:
        try:
            self._handle.close()
        except OSError:
            self._mark_incomplete()

    def record_event(
        self,
        event_type: str,
        details: dict[str, Any],
        *,
        category: str = "operational",
        level: str = "info",
    ) -> None:
        event = {
            "format_version": FORMAT_VERSION,
            "sequence": 0,
            "timestamp": datetime.now(UTC).isoformat(),
            "run_id": self.run_id,
            "selected_stage": self.selected_stage,
            "category": category,
            "type": event_type,
            "level": level,
            "details": _sanitize(_to_json_value(details), self._secrets),
        }
        with self._lock:
            self._sequence += 1
            event["sequence"] = self._sequence
            if not self._write(event):
                return
            if self._on_event is not None:
                try:
                    self._on_event(event)
                except Exception:
                    # 终端显示属于观测能力，不能改变业务结果。
                    pass

    def record_exception(
        self,
        event_type: str,
        error: BaseException,
        *,
        category: str = "exception",
    ) -> None:
        self.record_event(
            event_type,
            {
                "error_type": type(error).__name__,
                "error_message": str(error),
                "traceback": "".join(
                    traceback.format_exception(type(error), error, error.__traceback__),
                ),
            },
            category=category,
            level="error",
        )

    def record_concise_observation(self, observation: RuntimeObservation) -> None:
        if (
            observation.category in _SNAPSHOT_CATEGORIES
            or observation.name in _SNAPSHOT_NAMES
        ):
            return
        self.record_event(
            observation.name,
            {
                "name": observation.name,
                "summary": observation.summary,
                **observation.details,
            },
            category=observation.category,
            level=("error" if observation.category == "exception" else "info"),
        )

    def record_agent_conversation(self, kind: str, value: Any) -> None:
        serialized = _to_json_value(value)
        if not isinstance(serialized, dict):
            self.record_event(f"agent.{kind}", {"data": serialized}, category="agent")
            return
        agent = self._agent_identity(serialized.get("agent"))
        call = serialized.get("call")
        duration = serialized.get("duration_seconds")
        status = serialized.get("status")
        workflow_phase = serialized.get("workflow_phase")
        data = serialized.get("value", serialized)

        if kind == "model_call.input" and isinstance(data, dict):
            messages = data.get("messages")
            message_ids = self._record_messages(agent, messages)
            data = {key: item for key, item in data.items() if key != "messages"}
            details: dict[str, Any] = {
                "agent": agent,
                "message_ids": message_ids,
                "data": data,
            }
        elif kind == "model_call.output" and isinstance(data, dict) and isinstance(
            data.get("content"),
            list,
        ):
            message_id = self._record_message(
                agent,
                {
                    "role": "assistant",
                    "name": agent.get("name"),
                    "content": data["content"],
                },
            )
            details = {
                "agent": agent,
                "message_id": message_id,
                "data": {key: item for key, item in data.items() if key != "content"},
            }
        else:
            details = {"agent": agent, "data": data}
        if call is not None:
            details["call"] = call
        if duration is not None:
            details["duration_seconds"] = duration
        if status is not None:
            details["status"] = status
        if workflow_phase is not None:
            details["workflow_phase"] = workflow_phase
        self.record_event(
            f"agent.{kind}",
            details,
            category=_conversation_category(kind),
            level=("error" if kind.endswith(".error") else "info"),
        )

    def _record_messages(self, agent: dict[str, Any], messages: Any) -> list[str]:
        if not isinstance(messages, list):
            return []
        ids: list[str] = []
        for message in messages:
            if _is_accumulating_assistant_message(message):
                continue
            ids.append(self._record_message(agent, message))
        return ids

    def _record_message(self, agent: dict[str, Any], message: Any) -> str:
        safe_message = _to_json_value(message)
        fingerprint = hashlib.sha256(
            json.dumps(
                _message_fingerprint_value(safe_message),
                ensure_ascii=False,
                sort_keys=True,
            ).encode("utf-8"),
        ).hexdigest()
        with self._lock:
            message_id = self._message_ids.get(fingerprint)
            if message_id is not None:
                return message_id
            message_id = f"MSG-{self._next_message:06d}"
            self._next_message += 1
            self._message_ids[fingerprint] = message_id
            self.record_event(
                "agent.message",
                {"message_id": message_id, "agent": agent, "message": safe_message},
                category="message",
            )
            return message_id

    def _agent_identity(self, value: Any) -> dict[str, Any]:
        raw = value if isinstance(value, dict) else {}
        session = str(raw.get("session_id") or raw.get("name") or "unknown-agent")
        instance = self._agent_instances.setdefault(session, len(self._agent_instances) + 1)
        return {"name": raw.get("name"), "instance": instance, "session_id": raw.get("session_id")}

    def _write(self, event: dict[str, Any]) -> bool:
        try:
            self._handle.write(json.dumps(event, ensure_ascii=False) + "\n")
            self._handle.flush()
            self._written_count += 1
            self._last_written_sequence = int(event["sequence"])
            return True
        except Exception:
            self._mark_incomplete()
            return False

    def _mark_incomplete(self) -> None:
        self._log_complete = False
        if self._warned:
            return
        self._warned = True
        print(
            f"警告：运行日志写入失败，日志可能不完整：{self.path}",
            file=self._warning_stream,
            flush=True,
        )


def _conversation_category(kind: str) -> str:
    if kind.startswith("model_call"):
        return "model"
    if kind.startswith("tool_call"):
        return "tool"
    return "agent"


def _message_fingerprint_value(value: Any) -> Any:
    if not isinstance(value, dict):
        return value
    return {
        key: value[key]
        for key in ("role", "name", "content")
        if key in value
    }


def _is_accumulating_assistant_message(value: Any) -> bool:
    """识别 AgentScope 在模型调用间持续追加工具过程的 assistant 消息。"""

    if not isinstance(value, dict) or value.get("role") != "assistant":
        return False
    content = value.get("content")
    if not value.get("id") or not isinstance(content, list) or not content:
        return False
    first_block = content[0]
    return (
        isinstance(first_block, dict)
        and first_block.get("type") == "hint"
        and "Runtime State" in str(first_block.get("source", ""))
    )


def _sanitize(value: Any, secrets: tuple[str, ...], field_name: str = "") -> Any:
    if field_name.casefold() in _SENSITIVE_FIELDS:
        return "[REDACTED]"
    if isinstance(value, str):
        result = value
        for secret in secrets:
            if secret:
                result = result.replace(secret, "[REDACTED]")
        return result
    if isinstance(value, list):
        return [_sanitize(item, secrets) for item in value]
    if isinstance(value, dict):
        return {
            str(key): _sanitize(item, secrets, str(key))
            for key, item in value.items()
        }
    return value


def sanitize_for_run(value: Any, secrets: tuple[str, ...]) -> Any:
    """供终端和摘要复用与 JSONL 相同的凭证脱敏规则。"""

    return _sanitize(_to_json_value(value), secrets)


def _to_json_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Enum):
        return _to_json_value(value.value)
    if isinstance(value, bytes):
        return {"encoding": "hex", "data": value.hex()}
    if callable(getattr(type(value), "model_dump", None)):
        return _to_json_value(value.model_dump(mode="json"))
    if is_dataclass(value) and not isinstance(value, type):
        return _to_json_value(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _to_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_to_json_value(item) for item in value]
    if isinstance(value, BaseException):
        return {
            "type": f"{type(value).__module__}.{type(value).__qualname__}",
            "message": str(value),
            "arguments": _to_json_value(value.args),
        }
    if callable(getattr(type(value), "to_dict", None)):
        try:
            return _to_json_value(value.to_dict())
        except Exception:
            pass
    return {
        "type": f"{type(value).__module__}.{type(value).__qualname__}",
        "representation": repr(value),
    }
