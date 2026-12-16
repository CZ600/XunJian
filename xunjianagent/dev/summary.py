"""开发 E2E 的结构化运行摘要。"""

from __future__ import annotations

import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
from typing import Any

from xunjianagent.dev.run_log import FORMAT_VERSION, sanitize_for_run
from xunjianagent.workflow import AssessmentTaskView


class DevelopmentRunSummary:
    """从统一事件流增量聚合统计，不保存聊天正文。"""

    def __init__(
        self,
        *,
        run_id: str,
        selected_stage: str,
        model_name: str | None,
        events_path: Path,
        secrets: tuple[str, ...],
    ) -> None:
        self.run_id = run_id
        self.selected_stage = selected_stage
        self.model_name = model_name
        self.events_path = events_path
        self.secrets = secrets
        self.case_source = "fixed_company"
        self.source_task_id: str | None = None
        self.started_at = datetime.now(UTC)
        self._started_monotonic = monotonic()
        self.agents: dict[str, dict[str, Any]] = {}
        self.tools: dict[str, dict[str, Any]] = {}
        self._tool_inputs: dict[tuple[int, int], tuple[str, str]] = {}
        self.last_successful_event_sequence = 0

    def consume(self, event: dict[str, Any]) -> None:
        details = event.get("details")
        if not isinstance(details, dict):
            return
        if event.get("level") != "error" and details.get("status") != "failure":
            self.last_successful_event_sequence = int(event.get("sequence") or 0)
        event_type = str(event.get("type", ""))
        agent: dict[str, Any] = (
            details["agent"] if isinstance(details.get("agent"), dict) else {}
        )
        agent_name = str(agent.get("name") or "<unknown>")
        if event_type == "agent.model_call.output":
            bucket = self._agent_bucket(agent_name)
            bucket["model_calls"] += 1
            usage = _find_usage(details.get("data"))
            bucket["input_tokens"] += _number(usage.get("input_tokens"))
            bucket["output_tokens"] += _number(usage.get("output_tokens"))
            bucket["model_seconds"] += _number(usage.get("time"))
        elif event_type == "agent.model_call.error":
            self._agent_bucket(agent_name)["model_calls"] += 1
        elif event_type == "agent.tool_call.input":
            tool = _tool_name(details.get("data"))
            key = (int(agent.get("instance") or 0), int(details.get("call") or 0))
            self._tool_inputs[key] = (tool, agent_name)
            self._agent_bucket(agent_name)["tool_calls"] += 1
            self._tool_bucket(tool)["call_count"] += 1
        elif event_type in {"agent.tool_call.output", "agent.tool_call.error"}:
            key = (int(agent.get("instance") or 0), int(details.get("call") or 0))
            tool, owner = self._tool_inputs.pop(key, ("unknown", agent_name))
            status = str(details.get("status") or "unknown")
            bucket = self._tool_bucket(tool)
            bucket[f"{status}_count" if status in {"success", "failure", "unknown"} else "unknown_count"] += 1
            duration = details.get("duration_seconds")
            if isinstance(duration, (int, float)):
                bucket["total_seconds"] += float(duration)
                bucket["max_seconds"] = max(bucket["max_seconds"], float(duration))
            if status == "failure" or event_type.endswith(".error"):
                self._agent_bucket(owner)["tool_errors"] += 1
                error_type = _error_type(details.get("data"))
                bucket["error_types"][error_type] += 1
                bucket["last_failure_sequence"] = event.get("sequence")
        elif event.get("category") == "retry":
            self._agent_bucket(str(details.get("agent_name") or "<executor>"))["retries"] += 1

    def write(
        self,
        path: Path,
        *,
        status: str,
        exit_code: int,
        recorder_event_count: int,
        recorder_last_sequence: int,
        log_complete: bool,
        initial_task: AssessmentTaskView | None,
        final_task: AssessmentTaskView | None,
        error: BaseException | None = None,
    ) -> Path:
        ended = datetime.now(UTC)
        payload: dict[str, Any] = {
            "format_version": FORMAT_VERSION,
            "run_id": self.run_id,
            "selected_stage": self.selected_stage,
            "status": status,
            "exit_code": exit_code,
            "started_at": self.started_at.isoformat(),
            "ended_at": ended.isoformat(),
            "duration_seconds": monotonic() - self._started_monotonic,
            "model_name": self.model_name,
            "case": {
                "source": self.case_source,
                "source_task_id": self.source_task_id,
                "isolated_task_id": _task_id(final_task or initial_task),
            },
            "initial_state": _task_state(initial_task),
            "final_state": _task_state(final_task),
            "risk_hypotheses": _hypothesis_details(final_task),
            "risk_points": _risk_point_details(final_task),
            "agents": self.agents,
            "agent_totals": _agent_totals(self.agents),
            "tools": {
                name: {**values, "error_types": dict(values["error_types"])}
                for name, values in self.tools.items()
            },
            "log": {
                "events_path": str(self.events_path),
                "event_count": recorder_event_count,
                "last_sequence": recorder_last_sequence,
                "complete": log_complete,
            },
        }
        if error is not None:
            payload["error"] = {
                "type": type(error).__name__,
                "message": str(error),
                "last_successful_event_sequence": self.last_successful_event_sequence,
            }
        sanitized = sanitize_for_run(payload, self.secrets)
        path.write_text(
            json.dumps(sanitized, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return path

    def _agent_bucket(self, name: str) -> dict[str, Any]:
        return self.agents.setdefault(
            name,
            {
                "model_calls": 0,
                "input_tokens": 0.0,
                "output_tokens": 0.0,
                "model_seconds": 0.0,
                "tool_calls": 0,
                "tool_errors": 0,
                "retries": 0,
            },
        )

    def _tool_bucket(self, name: str) -> dict[str, Any]:
        return self.tools.setdefault(
            name,
            {
                "call_count": 0,
                "success_count": 0,
                "failure_count": 0,
                "unknown_count": 0,
                "total_seconds": 0.0,
                "max_seconds": 0.0,
                "error_types": Counter(),
                "last_failure_sequence": None,
            },
        )


def _tool_name(data: Any) -> str:
    if not isinstance(data, dict):
        return "unknown"
    call = data.get("tool_call")
    return str(call.get("name") or "unknown") if isinstance(call, dict) else "unknown"


def _find_usage(data: Any) -> dict[str, Any]:
    return data.get("usage", {}) if isinstance(data, dict) and isinstance(data.get("usage"), dict) else {}


def _number(value: Any) -> float:
    try:
        return float(value or 0)
    except (TypeError, ValueError):
        return 0.0


def _error_type(data: Any) -> str:
    return _nested_error_type(data, depth=0)


def _nested_error_type(data: Any, *, depth: int) -> str:
    """从工具结果及其文本化 content 中提取稳定的结构化错误类型。"""

    if depth > 8:
        return "UnknownError"
    if isinstance(data, dict):
        direct = data.get("error_type")
        if not direct:
            candidate = data.get("type")
            if candidate not in {"text", "image", "audio", "resource", "tool_call"}:
                direct = candidate
        if isinstance(direct, str) and direct:
            return direct
        for key in (
            "errors",
            "error",
            "result",
            "output",
            "data",
            "content",
            "text",
        ):
            nested = _nested_error_type(data.get(key), depth=depth + 1)
            if nested != "UnknownError":
                return nested
        return "UnknownError"
    if isinstance(data, list):
        for item in data:
            nested = _nested_error_type(item, depth=depth + 1)
            if nested != "UnknownError":
                return nested
        return "UnknownError"
    if isinstance(data, str):
        try:
            parsed = json.loads(data)
        except (TypeError, ValueError):
            return "UnknownError"
        return _nested_error_type(parsed, depth=depth + 1)
    return "UnknownError"


def _task_state(task: AssessmentTaskView | None) -> dict[str, Any] | None:
    if task is None:
        return None
    hypothesis_counts = Counter(item.status.value for item in task.risk_hypotheses)
    point_counts = Counter(item.status.value for item in task.risk_points)
    return {
        "workflow_phase": task.workflow_phase.value,
        "execution_condition": str(task.execution_condition),
        "revision": task.revision,
        "hypothesis_status_counts": dict(hypothesis_counts),
        "risk_point_status_counts": dict(point_counts),
    }


def _hypothesis_details(task: AssessmentTaskView | None) -> list[dict[str, Any]]:
    if task is None:
        return []
    return [
        {
            "hypothesis_id": item.hypothesis_id,
            "final_status": item.status.value,
            "discard_reason": item.discard_reason,
        }
        for item in task.risk_hypotheses
    ]


def _risk_point_details(task: AssessmentTaskView | None) -> list[dict[str, Any]]:
    if task is None:
        return []
    return [
        {
            "risk_point_id": risk.risk_point_id,
            "final_status": risk.status.value,
            "conclusion_versions": len(risk.conclusions),
            "fact_claims": sum(len(conclusion.claims) for conclusion in risk.conclusions),
            "source_citations": sum(len(conclusion.citations) for conclusion in risk.conclusions),
            "fact_claim_reviews": sum(len(conclusion.fact_claim_reviews) for conclusion in risk.conclusions),
            "historical_cases": sum(len(conclusion.historical_cases) for conclusion in risk.conclusions),
        }
        for risk in task.risk_points
    ]


def _agent_totals(agents: dict[str, dict[str, Any]]) -> dict[str, float]:
    keys = ("model_calls", "input_tokens", "output_tokens", "model_seconds", "tool_calls", "tool_errors", "retries")
    return {key: sum(float(bucket[key]) for bucket in agents.values()) for key in keys}


def _task_id(task: AssessmentTaskView | None) -> str | None:
    return task.task_id if task is not None else None
