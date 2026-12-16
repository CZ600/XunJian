"""历史记录读取（conversation_reader + storage 查询）的单元测试。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from xunjianagent.api.conversation_reader import (
    ConversationFileNotFound,
    find_call_records,
    read_conversation_page,
)
from xunjianagent.workflow.storage import SQLiteWorkflowStorage


# ---------------------------------------------------------------- #
# conversation_reader：JSONL 分页读取
# ---------------------------------------------------------------- #


def _write_jsonl(path: Path, events: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for event in events:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")


def _make_events(n: int) -> list[dict[str, Any]]:
    return [
        {
            "ts": f"2026-01-01T00:00:{i:02d}Z",
            "task_id": "TASK-T",
            "kind": "model_call.output" if i % 2 == 0 else "tool_call.input",
            "record": {"agent": {"name": f"Agent{i}"}},
        }
        for i in range(n)
    ]


def test_conversation_first_page(tmp_path: Path) -> None:
    """首页返回指定条数，has_more 正确。"""

    _write_jsonl(tmp_path / "TASK-T.jsonl", _make_events(120))
    page = read_conversation_page("TASK-T", tmp_path, offset=0, limit=50)

    assert page.total == 120
    assert len(page.events) == 50
    assert page.has_more is True
    assert page.events[0].line == 0
    assert page.events[49].line == 49


def test_conversation_last_page(tmp_path: Path) -> None:
    """末页不足 limit 条时 has_more 为 False。"""

    _write_jsonl(tmp_path / "TASK-T.jsonl", _make_events(120))
    page = read_conversation_page("TASK-T", tmp_path, offset=100, limit=50)

    assert page.total == 120
    assert len(page.events) == 20
    assert page.has_more is False


def test_conversation_kind_filter(tmp_path: Path) -> None:
    """kind 过滤只返回匹配事件。"""

    _write_jsonl(tmp_path / "TASK-T.jsonl", _make_events(20))
    page = read_conversation_page(
        "TASK-T", tmp_path, offset=0, limit=50, kind="model_call.output",
    )

    assert all(e.kind == "model_call.output" for e in page.events)
    assert len(page.events) == 10  # 偶数行


def test_conversation_file_not_found(tmp_path: Path) -> None:
    """文件不存在时抛 ConversationFileNotFound（继承 KeyError → 404）。"""

    try:
        read_conversation_page("TASK-NOPE", tmp_path)
    except ConversationFileNotFound:
        return
    raise AssertionError("应抛 ConversationFileNotFound")


def test_conversation_limit_clamped(tmp_path: Path) -> None:
    """limit 超过上限被截断到 MAX_PAGE_SIZE。"""

    _write_jsonl(tmp_path / "TASK-T.jsonl", _make_events(300))
    page = read_conversation_page("TASK-T", tmp_path, offset=0, limit=99999)
    from xunjianagent.api.conversation_reader import MAX_PAGE_SIZE

    assert page.limit == MAX_PAGE_SIZE


def test_conversation_skips_invalid_lines(tmp_path: Path) -> None:
    """格式异常的行被跳过，不中断读取。"""

    path = tmp_path / "TASK-T.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(_make_events(1)[0]) + "\n")
        handle.write("这不是JSON\n")
        handle.write(json.dumps(_make_events(2)[1]) + "\n")
    page = read_conversation_page("TASK-T", tmp_path)
    assert page.total == 3
    assert len(page.events) == 2  # 跳过坏行


# ---------------------------------------------------------------- #
# storage：list_llm_metrics / list_run_retries
# ---------------------------------------------------------------- #


def _create_task(storage: SQLiteWorkflowStorage) -> str:
    created = storage.create_task(
        company_code="000038.SZ",
        company_name="测试公司",
        risk_hypotheses=[],
    )
    return created.task_id


def test_list_llm_metrics_returns_rows(tmp_path: Path) -> None:
    """写入后能读回，字段完整。"""

    storage = SQLiteWorkflowStorage(tmp_path / "wf.sqlite3")
    task_id = _create_task(storage)
    storage.save_llm_metrics(
        task_id=task_id,
        env_label="env/test",
        agent_metrics={
            "风险假设 Agent": {"model_calls": 3, "input_tokens": 100},
        },
        wall_clock_seconds=42.0,
    )

    rows = storage.list_llm_metrics(task_id)
    assert len(rows) == 1
    assert rows[0]["agent_name"] == "风险假设 Agent"
    assert rows[0]["model_calls"] == 3
    assert rows[0]["input_tokens"] == 100
    assert rows[0]["env_label"] == "env/test"
    assert rows[0]["wall_clock_seconds"] == 42.0


def test_list_llm_metrics_empty(tmp_path: Path) -> None:
    """无记录时返回空列表，不抛错。"""

    storage = SQLiteWorkflowStorage(tmp_path / "wf.sqlite3")
    task_id = _create_task(storage)
    assert storage.list_llm_metrics(task_id) == []


def test_list_run_retries_returns_rows(tmp_path: Path) -> None:
    """写入后能读回。"""

    storage = SQLiteWorkflowStorage(tmp_path / "wf.sqlite3")
    task_id = _create_task(storage)
    storage.save_run_retries(
        task_id=task_id,
        env_label="env/test",
        retry_records=[
            {"agent_name": "Agent", "reason_type": "model_call_error",
             "occurrence": 2, "last_detail": "TimeoutError"},
        ],
    )

    rows = storage.list_run_retries(task_id)
    assert len(rows) == 1
    assert rows[0]["reason_type"] == "model_call_error"
    assert rows[0]["occurrence"] == 2
    assert rows[0]["last_detail"] == "TimeoutError"


def test_list_run_retries_empty(tmp_path: Path) -> None:
    """无记录时返回空列表。"""

    storage = SQLiteWorkflowStorage(tmp_path / "wf.sqlite3")
    task_id = _create_task(storage)
    assert storage.list_run_retries(task_id) == []


# ---------------------------------------------------------------- #
# find_call_records：按调用编号定位单次调用明细
# ---------------------------------------------------------------- #


def _make_call_events() -> list[dict[str, Any]]:
    return [
        {
            "ts": "2026-01-01T00:00:00Z",
            "task_id": "TASK-T",
            "kind": "model_call.input",
            "record": {
                "agent": {"name": "主 Agent", "session_id": "s-1"},
                "value": {},
                "call": 1,
            },
        },
        {
            "ts": "2026-01-01T00:00:01Z",
            "task_id": "TASK-T",
            "kind": "model_call.output",
            "record": {
                "agent": {"name": "主 Agent", "session_id": "s-1"},
                "value": {},
                "call": 1,
                "duration_seconds": 2.0,
                "status": "success",
            },
        },
        {
            "ts": "2026-01-01T00:00:02Z",
            "task_id": "TASK-T",
            "kind": "tool_call.input",
            "record": {
                # 同名但不同 session 的 subagent，编号也是 1。
                "agent": {"name": "主 Agent", "session_id": "s-2"},
                "value": {"tool_call": {"name": "browse_toc"}},
                "call": 1,
            },
        },
        {
            "ts": "2026-01-01T00:00:03Z",
            "task_id": "TASK-T",
            "kind": "tool_call.input",
            "record": {
                "agent": {"name": "主 Agent", "session_id": "s-1"},
                "value": {"tool_call": {"name": "search_files"}},
                "call": 2,
            },
        },
    ]


def test_find_call_records_matches_by_agent_and_call(tmp_path: Path) -> None:
    _write_jsonl(tmp_path / "TASK-T.jsonl", _make_call_events())

    events = find_call_records("TASK-T", tmp_path, agent_name="主 Agent", call=1)

    assert [e.kind for e in events] == ["model_call.input", "model_call.output", "tool_call.input"]


def test_find_call_records_session_disambiguates_same_name(tmp_path: Path) -> None:
    _write_jsonl(tmp_path / "TASK-T.jsonl", _make_call_events())

    events = find_call_records(
        "TASK-T",
        tmp_path,
        agent_name="主 Agent",
        call=1,
        session_id="s-2",
    )

    assert [e.kind for e in events] == ["tool_call.input"]


def test_find_call_records_empty_when_no_match(tmp_path: Path) -> None:
    _write_jsonl(tmp_path / "TASK-T.jsonl", _make_call_events())

    events = find_call_records("TASK-T", tmp_path, agent_name="别的 Agent", call=1)

    assert events == []


def test_find_call_records_separates_model_and_tool_with_same_number(
    tmp_path: Path,
) -> None:
    events = [
        {
            "kind": kind,
            "record": {
                "agent": {"name": "主 Agent", "session_id": "s-1"},
                "value": {},
                "call": 23,
            },
        }
        for kind in (
            "model_call.input",
            "model_call.output",
            "tool_call.input",
            "tool_call.output",
        )
    ]
    _write_jsonl(tmp_path / "TASK-T.jsonl", events)

    matched = find_call_records(
        "TASK-T",
        tmp_path,
        agent_name="主 Agent",
        session_id="s-1",
        call=23,
        call_kind="tool",
        occurrence=1,
    )

    assert [event.kind for event in matched] == [
        "tool_call.input",
        "tool_call.output",
    ]


def test_find_call_records_selects_repeated_call_occurrence(tmp_path: Path) -> None:
    events = [
        {
            "kind": kind,
            "record": {
                "agent": {"name": "主 Agent", "session_id": "s-1"},
                "value": {"marker": marker},
                "call": 23,
            },
        }
        for marker, kind in (
            ("first-input", "model_call.input"),
            ("first-output", "model_call.output"),
            ("second-input", "model_call.input"),
            ("second-output", "model_call.output"),
        )
    ]
    _write_jsonl(tmp_path / "TASK-T.jsonl", events)

    matched = find_call_records(
        "TASK-T",
        tmp_path,
        agent_name="主 Agent",
        session_id="s-1",
        call=23,
        call_kind="model",
        occurrence=2,
    )

    assert [event.record["value"]["marker"] for event in matched] == [
        "second-input",
        "second-output",
    ]
