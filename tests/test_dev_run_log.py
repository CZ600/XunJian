from __future__ import annotations

import json
from io import StringIO
from pathlib import Path
from threading import Thread

from xunjianagent.dev.run_log import DevelopmentRunRecorder
from xunjianagent.runtime_observation import RuntimeObservation


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_run_log_is_flushed_as_one_ordered_jsonl_stream(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    recorder = DevelopmentRunRecorder(
        path,
        run_id="RUN-001",
        selected_stage="risk-hypothesis",
    )

    assert _read_jsonl(path)[0]["type"] == "cli_started"

    threads = [
        Thread(target=recorder.record_event, args=("test_event", {"index": index}))
        for index in range(20)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    events = _read_jsonl(path)
    assert [event["sequence"] for event in events] == list(range(1, 22))
    assert all(event["run_id"] == "RUN-001" for event in events)
    assert all(event["selected_stage"] == "risk-hypothesis" for event in events)


def test_run_log_excludes_every_agent_state_snapshot_event(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    recorder = DevelopmentRunRecorder(path, run_id="RUN-002", selected_stage="all")

    recorder.record_concise_observation(
        RuntimeObservation("checkpoint", "agent_state_saved", "已保存快照"),
    )
    recorder.record_concise_observation(
        RuntimeObservation("recovery", "agent_state_restored", "已恢复快照"),
    )

    serialized = path.read_text(encoding="utf-8")
    assert "agent_state" not in serialized
    assert "快照" not in serialized


def test_model_calls_reference_messages_without_repeating_history(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    recorder = DevelopmentRunRecorder(path, run_id="RUN-003", selected_stage="all")
    agent = {"name": "风险假设主 Agent", "session_id": "session-1"}
    messages = [
        {"role": "system", "content": [{"type": "text", "text": "系统提示"}]},
        {"role": "user", "content": [{"type": "text", "text": "检查公司"}]},
    ]

    for _ in range(2):
        recorder.record_agent_conversation(
            "model_call.input",
            {
                "agent": agent,
                "value": {
                    "messages": messages,
                    "current_model": {"model": "test-model"},
                },
            },
        )

    events = _read_jsonl(path)
    message_events = [event for event in events if event["type"] == "agent.message"]
    call_events = [event for event in events if event["type"] == "agent.model_call.input"]
    assert len(message_events) == 2
    assert len(call_events) == 2
    assert call_events[0]["details"]["message_ids"] == call_events[1]["details"]["message_ids"]
    assert "messages" not in call_events[0]["details"]["data"]


def test_model_response_content_is_stored_once_and_later_referenced(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    recorder = DevelopmentRunRecorder(path, run_id="RUN-RESPONSE", selected_stage="all")
    agent = {"name": "风险假设主 Agent", "session_id": "session-1"}
    response = {
        "content": [
            {"type": "thinking", "thinking": "接口实际返回的思考块"},
            {"type": "text", "text": "模型正文"},
        ],
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }
    recorder.record_agent_conversation(
        "model_call.output",
        {
            "agent": agent,
            "workflow_phase": "risk_hypothesis",
            "value": response,
        },
    )
    recorder.record_agent_conversation(
        "model_call.input",
        {
            "agent": agent,
            "workflow_phase": "risk_hypothesis",
            "value": {
                "messages": [
                    {"role": "assistant", "name": "风险假设主 Agent", "content": response["content"]},
                ],
            },
        },
    )

    events = _read_jsonl(path)
    messages = [event for event in events if event["type"] == "agent.message"]
    assert len(messages) == 1
    assert messages[0]["details"]["message"]["content"][0]["type"] == "thinking"
    output_event = next(event for event in events if event["type"] == "agent.model_call.output")
    input_event = next(event for event in events if event["type"] == "agent.model_call.input")
    assert output_event["details"]["message_id"] == input_event["details"]["message_ids"][0]
    assert output_event["details"]["workflow_phase"] == "risk_hypothesis"


def test_model_input_excludes_accumulating_assistant_message(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    recorder = DevelopmentRunRecorder(path, run_id="RUN-ACCUMULATED", selected_stage="all")
    agent = {"name": "证据溯源主 Agent", "session_id": "session-1"}
    accumulated = {
        "id": "agentscope-accumulated-message",
        "role": "assistant",
        "content": [
            {
                "type": "hint",
                "hint": "运行时提示",
                "source": '{"label": "System", "sublabel": "Runtime State"}',
            },
        ],
    }
    ordinary_assistant = {
        "id": "ordinary-assistant-message",
        "role": "assistant",
        "content": [{"type": "text", "text": "普通历史回复"}],
    }

    for content in (
        accumulated["content"],
        [
            *accumulated["content"],
            {"type": "tool_call", "id": "call-1", "name": "search", "input": "{}"},
            {"type": "tool_result", "id": "call-1", "output": "查询结果"},
        ],
    ):
        accumulated["content"] = content
        recorder.record_agent_conversation(
            "model_call.input",
            {
                "agent": agent,
                "value": {
                    "messages": [
                        {"role": "system", "content": [{"type": "text", "text": "规则"}]},
                        ordinary_assistant,
                        accumulated,
                    ],
                },
            },
        )

    events = _read_jsonl(path)
    message_events = [event for event in events if event["type"] == "agent.message"]
    call_events = [event for event in events if event["type"] == "agent.model_call.input"]

    assert len(message_events) == 2
    assert {
        event["details"]["message"]["role"] for event in message_events
    } == {"system", "assistant"}
    assert all(len(event["details"]["message_ids"]) == 2 for event in call_events)
    assert "agentscope-accumulated-message" not in path.read_text(encoding="utf-8")
    assert "查询结果" not in path.read_text(encoding="utf-8")
    assert "ordinary-assistant-message" in path.read_text(encoding="utf-8")


def test_log_redacts_credentials_but_preserves_token_metrics_and_business_text(
    tmp_path: Path,
) -> None:
    path = tmp_path / "events.jsonl"
    recorder = DevelopmentRunRecorder(
        path,
        run_id="RUN-004",
        selected_stage="all",
        secrets=("known-secret",),
    )
    recorder.record_event(
        "payload",
        {
            "api_key": "field-secret",
            "authorization": "Bearer known-secret",
            "input_tokens": 321,
            "company_text": "公司资料包含正常业务内容",
        },
    )

    raw = path.read_text(encoding="utf-8")
    assert "known-secret" not in raw
    assert "field-secret" not in raw
    event = _read_jsonl(path)[-1]
    assert event["details"]["input_tokens"] == 321
    assert event["details"]["company_text"] == "公司资料包含正常业务内容"


def test_runtime_log_write_failure_warns_once_and_marks_log_incomplete(
    tmp_path: Path,
) -> None:
    warning_stream = StringIO()
    recorder = DevelopmentRunRecorder(
        tmp_path / "events.jsonl",
        run_id="RUN-005",
        selected_stage="all",
        warning_stream=warning_stream,
    )
    recorder.close()

    recorder.record_event("first_lost_event", {})
    recorder.record_event("second_lost_event", {})

    assert recorder.log_complete is False
    assert warning_stream.getvalue().count("运行日志写入失败") == 1
