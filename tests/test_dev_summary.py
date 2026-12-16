from __future__ import annotations

import json
from pathlib import Path

from xunjianagent.dev.run_log import DevelopmentRunRecorder
from xunjianagent.dev.summary import DevelopmentRunSummary


def test_summary_aggregates_independent_tool_states_and_agent_metrics(
    tmp_path: Path,
) -> None:
    events_path = tmp_path / "events.jsonl"
    summary_path = tmp_path / "summary.json"
    summary = DevelopmentRunSummary(
        run_id="RUN-SUMMARY",
        selected_stage="risk-hypothesis",
        model_name="test-model",
        events_path=events_path,
        secrets=(),
    )
    recorder = DevelopmentRunRecorder(
        events_path,
        run_id="RUN-SUMMARY",
        selected_stage="risk-hypothesis",
        on_event=summary.consume,
    )
    agent = {"name": "风险假设主 Agent", "session_id": "session-1"}
    recorder.record_agent_conversation(
        "model_call.output",
        {
            "agent": agent,
            "value": {
                "content": [{"type": "text", "text": "回复"}],
                "usage": {"input_tokens": 12, "output_tokens": 7, "time": 1.5},
            },
        },
    )
    for call, status, data in (
        (1, "success", {"state": "success"}),
        (2, "failure", {"type": "ValidationError", "message": "参数错误"}),
        (3, "unknown", {"content": "无正式状态"}),
    ):
        recorder.record_agent_conversation(
            "tool_call.input",
            {
                "agent": agent,
                "call": call,
                "value": {"tool_call": {"name": "sample_tool", "input": "{}"}},
            },
        )
        recorder.record_agent_conversation(
            "tool_call.output",
            {
                "agent": agent,
                "call": call,
                "status": status,
                "duration_seconds": float(call),
                "value": data,
            },
        )

    summary.write(
        summary_path,
        status="completed",
        exit_code=0,
        recorder_event_count=recorder.event_count,
        recorder_last_sequence=recorder.last_sequence,
        log_complete=recorder.log_complete,
        initial_task=None,
        final_task=None,
    )

    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    agent_metrics = payload["agents"]["风险假设主 Agent"]
    assert agent_metrics["model_calls"] == 1
    assert agent_metrics["input_tokens"] == 12
    assert agent_metrics["output_tokens"] == 7
    assert agent_metrics["tool_calls"] == 3
    assert agent_metrics["tool_errors"] == 1
    tool = payload["tools"]["sample_tool"]
    assert tool["call_count"] == 3
    assert tool["success_count"] == 1
    assert tool["failure_count"] == 1
    assert tool["unknown_count"] == 1
    assert tool["total_seconds"] == 6.0
    assert tool["max_seconds"] == 3.0
    assert tool["error_types"] == {"ValidationError": 1}
    assert isinstance(tool["last_failure_sequence"], int)


def test_summary_extracts_nested_tool_result_error_type(tmp_path: Path) -> None:
    events_path = tmp_path / "events.jsonl"
    summary = DevelopmentRunSummary(
        run_id="RUN-NESTED-ERROR",
        selected_stage="risk-verification",
        model_name="test-model",
        events_path=events_path,
        secrets=(),
    )
    recorder = DevelopmentRunRecorder(
        events_path,
        run_id="RUN-NESTED-ERROR",
        selected_stage="risk-verification",
        on_event=summary.consume,
    )
    agent = {"name": "风险验证主 Agent", "session_id": "session-1"}
    recorder.record_agent_conversation(
        "tool_call.input",
        {
            "agent": agent,
            "call": 1,
            "value": {"tool_call": {"name": "read_section_text", "input": "{}"}},
        },
    )
    recorder.record_agent_conversation(
        "tool_call.output",
        {
            "agent": agent,
            "call": 1,
            "status": "failure",
            "value": {
                "state": "error",
                "content": [{
                    "type": "text",
                    "text": json.dumps({
                        "ok": False,
                        "errors": [{"type": "entry_ref_invalid"}],
                    }),
                }],
            },
        },
    )

    assert summary.tools["read_section_text"]["error_types"] == {
        "entry_ref_invalid": 1,
    }
