"""Agent 对话记录即时落盘 sink 的单元测试。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import pytest

from xunjianagent.api.agent_conversation_log import (
    JsonlConversationLogSink,
    build_agent_conversation_sink,
)
from xunjianagent.api.execution import LiveAssessmentRunner
from xunjianagent.api.events import TaskEvent
from xunjianagent.api.settings import ApiSettings
from xunjianagent.api.trace_event_log import TraceEventLogSink


def _read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


class _Color(Enum):
    RED = "red"


@dataclass
class _Holder:
    name: str
    count: int


def test_build_sink_returns_none_without_task_id(tmp_path: Path) -> None:
    assert build_agent_conversation_sink(None, tmp_path) is None
    assert build_agent_conversation_sink("TASK-1", None) is None
    assert build_agent_conversation_sink("", tmp_path) is None


def test_build_sink_returns_callable(tmp_path: Path) -> None:
    sink = build_agent_conversation_sink("TASK-1", tmp_path)
    assert sink is not None
    assert callable(sink)


def test_each_event_appended_immediately_and_flushed(tmp_path: Path) -> None:
    """每条事件即时落盘：写入后即便模拟崩溃，事件仍可读。"""
    sink = JsonlConversationLogSink("TASK-ABC", tmp_path)
    sink("model_call.input", {"agent": {"name": "main"}, "value": {"a": 1}})
    sink("tool_call.input", {"agent": {"name": "main"}, "call": 1})

    # 模拟运行中途崩溃：sink 对象尚未关闭，文件已有两行。
    events = _read_jsonl(tmp_path / "TASK-ABC.jsonl")
    assert len(events) == 2
    assert events[0]["kind"] == "model_call.input"
    assert events[0]["task_id"] == "TASK-ABC"
    assert events[1]["kind"] == "tool_call.input"
    assert events[1]["record"]["call"] == 1
    # 每条都带时间戳。
    assert all("ts" in e for e in events)


def test_creates_nested_directory(tmp_path: Path) -> None:
    target = tmp_path / "deep" / "nested" / "dir"
    sink = JsonlConversationLogSink("TASK-X", target)
    sink("model_call.input", {"value": 1})
    assert (target / "TASK-X.jsonl").is_file()


def test_serializes_complex_objects(tmp_path: Path) -> None:
    """dataclass / Enum / pydantic-like / 不可序列化对象都能安全转为 JSON。"""
    sink = JsonlConversationLogSink("TASK-S", tmp_path)

    class _FakeModel:
        def model_dump(self, mode: str = "python") -> dict:
            return {"dumped": mode}

    sink("dataclass", _Holder(name="x", count=2))
    sink("enum", _Color.RED)
    sink("model_like", _FakeModel())
    sink("bytes", b"abc")
    sink("set_obj", object())  # 走兜底 representation 分支

    events = _read_jsonl(tmp_path / "TASK-S.jsonl")
    assert events[0]["record"] == {"name": "x", "count": 2}
    assert events[1]["record"] == "red"
    assert events[2]["record"] == {"dumped": "json"}
    assert events[3]["record"] == {"encoding": "hex", "data": "616263"}
    assert "representation" in events[4]["record"]


def test_sink_never_raises_on_exception_value(tmp_path: Path) -> None:
    """记录异常对象本身不应抛错。"""
    sink = JsonlConversationLogSink("TASK-E", tmp_path)
    sink("model_call.error", ValueError("boom"))
    events = _read_jsonl(tmp_path / "TASK-E.jsonl")
    assert events[0]["record"]["type"].endswith("ValueError")
    assert events[0]["record"]["message"] == "boom"


def test_sink_swallows_io_errors(tmp_path: Path) -> None:
    """IO 失败必须静默，绝不反向中断 Agent 业务。"""
    sink = JsonlConversationLogSink("TASK-IO", tmp_path)
    # 把目标文件替换为只读目录外的非法路径，触发 open 失败。
    sink._path = tmp_path / "nonexistent_subdir_blocked"  # noqa: SLF001
    # 不抛异常即通过。
    sink("model_call.input", {"value": 1})


def test_multiple_events_preserve_order(tmp_path: Path) -> None:
    sink = JsonlConversationLogSink("TASK-O", tmp_path)
    for index in range(50):
        sink("tool_call.input", {"index": index})
    events = _read_jsonl(tmp_path / "TASK-O.jsonl")
    assert [e["record"]["index"] for e in events] == list(range(50))


def test_unicode_preserved(tmp_path: Path) -> None:
    """中文原文/提示词应原样保留（ensure_ascii=False）。"""
    sink = JsonlConversationLogSink("TASK-U", tmp_path)
    sink("model_call.output", {"text": "风险假设：商誉减值"})
    raw = (tmp_path / "TASK-U.jsonl").read_text(encoding="utf-8")
    assert "风险假设：商誉减值" in raw
    assert "\\u" not in raw.split('"text": "', 1)[1].split('"')[0]


def _settings_with_log_dir(tmp_path: Path) -> ApiSettings:
    return ApiSettings(
        host="127.0.0.1",
        port=8000,
        state_database=tmp_path / "workflow.sqlite3",
        reports_directory=tmp_path / "reports",
        cors_origins=("http://localhost:5173",),
        agent_conversation_log_directory=tmp_path / "agent-logs",
        trace_event_log_directory=tmp_path / "trace-events",
    )


def test_build_executor_wires_sink_to_all_agents(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """带 task_id 调 _build_executor 时，全部 5 个 Agent 都应收到非空 sink。"""
    monkeypatch.setenv("XUNJIAN_OPENAI_BASE_URL", "https://model.example/v1")
    monkeypatch.setenv("XUNJIAN_OPENAI_API_KEY", "test-only-secret")
    monkeypatch.setenv("XUNJIAN_MODEL_NAME", "test-model")

    captured: dict[str, dict[str, object]] = {}

    def make_fake(key: str) -> type:
        class _Fake:
            def __init__(self, **kwargs: object) -> None:
                captured[key] = kwargs

        return _Fake

    class _FakeTocIndexTool:
        @classmethod
        def from_json(cls, path: Path) -> object:  # noqa: ARG003
            return object()

        @classmethod
        def from_paths(  # noqa: ARG003
            cls,
            paths: list[Path],
            *,
            docx_base_dir: Path | None = None,  # noqa: ARG003
        ) -> object:
            return object()

    class _FakeCaseLibraryTool:
        def __init__(self, path: Path) -> None:  # noqa: ARG002
            pass

    monkeypatch.setattr("xunjianagent.sources.TocIndexTool", _FakeTocIndexTool)
    monkeypatch.setattr("xunjianagent.sources.CaseLibraryTool", _FakeCaseLibraryTool)
    monkeypatch.setattr(
        "xunjianagent.risk_hypothesis.LiveRiskHypothesisAgent",
        make_fake("hypothesis"),
    )
    monkeypatch.setattr(
        "xunjianagent.risk_verification.LiveRiskVerificationAgent",
        make_fake("verification"),
    )
    monkeypatch.setattr(
        "xunjianagent.evidence_tracing.LiveEvidenceTracingAgent",
        make_fake("evidence"),
    )
    monkeypatch.setattr(
        "xunjianagent.report_generation.LiveReportGenerationAgent",
        make_fake("report"),
    )

    settings = _settings_with_log_dir(tmp_path)
    TraceEventLogSink("TASK-WIRED", settings.trace_event_log_directory)(
        TaskEvent(
            event_id="TASK-WIRED:1",
            task_id="TASK-WIRED",
            run_id="RUN-OLD",
            sequence=1,
            timestamp="2026-08-25T00:00:00+00:00",
            type="trace.call_started",
            data={"kind": "tool", "call": 41},
        ),
    )
    LiveAssessmentRunner(settings)._build_executor(
        toc_index_tool=object(),
        task_id="TASK-WIRED",
    )

    # 合并后全部 4 个 Agent 都收到同一个非空 sink。
    assert set(captured) == {
        "hypothesis",
        "verification",
        "evidence",
        "report",
    }
    sinks = {
        key: captured[key]["record_agent_conversation"]
        for key in captured
    }
    assert all(callable(s) for s in sinks.values())
    # 同一 task_id 的 sink 实例共享落盘目标文件。
    assert all(sinks.values())  # 非空
    sequences = [captured[key]["call_sequence"] for key in captured]
    assert all(sequence is sequences[0] for sequence in sequences)
    assert sequences[0].next_call() == 42


def test_build_executor_without_task_id_passes_no_sink(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """validate 预热路径（task_id=None）不应构造 sink，保持原行为。"""
    monkeypatch.setenv("XUNJIAN_OPENAI_BASE_URL", "https://model.example/v1")
    monkeypatch.setenv("XUNJIAN_OPENAI_API_KEY", "test-only-secret")
    monkeypatch.setenv("XUNJIAN_MODEL_NAME", "test-model")

    captured: dict[str, dict[str, object]] = {}

    def make_fake(key: str) -> type:
        class _Fake:
            def __init__(self, **kwargs: object) -> None:
                captured[key] = kwargs

        return _Fake

    monkeypatch.setattr(
        "xunjianagent.risk_hypothesis.LiveRiskHypothesisAgent",
        make_fake("hypothesis"),
    )
    monkeypatch.setattr(
        "xunjianagent.risk_verification.LiveRiskVerificationAgent",
        make_fake("verification"),
    )

    # 不传 task_id（模拟 validate() 预热路径）。
    LiveAssessmentRunner(_settings_with_log_dir(tmp_path))._build_executor()

    # 不落盘目录被创建（sink 未构造则不会 mkdir）。
    assert not (tmp_path / "agent-logs").exists()
    for key in captured:
        assert captured[key]["record_agent_conversation"] is None
