from __future__ import annotations

from io import StringIO

from xunjianagent.dev.terminal import DevelopmentTerminal


def _event(
    event_type: str,
    details: dict[str, object],
    *,
    category: str,
    sequence: int | None = None,
) -> dict[str, object]:
    event: dict[str, object] = {
        "type": event_type,
        "details": details,
        "category": category,
    }
    if sequence is not None:
        event["sequence"] = sequence
    return event


def test_noninteractive_terminal_shows_only_confirmed_development_signals() -> None:
    output = StringIO()
    terminal = DevelopmentTerminal(output=output, interactive=False)
    agent = {"name": "风险假设主 Agent", "instance": 1}

    terminal.handle_event(
        _event(
            "workflow_stage_started",
            {"phase": "risk_hypothesis", "phase_attempt": 1},
            category="workflow",
        ),
    )
    terminal.handle_event(
        _event(
            "agent_run_started",
            {
                "agent_name": "风险假设主 Agent",
                "agent_run_id": "agent-run-1",
                "run_attempt": 1,
                "react_max_iters": 50,
            },
            category="agent_lifecycle",
        ),
    )
    terminal.handle_event(
        _event(
            "agent.model_call.input",
            {"agent": agent, "data": {"prompt": "不得显示"}},
            category="model",
        ),
    )
    terminal.handle_event(
        _event(
            "agent.model_call.output",
            {"agent": agent, "data": {"content": "模型回复不得显示"}},
            category="model",
        ),
    )
    terminal.handle_event(
        _event(
            "agent.tool_call.input",
            {
                "agent": agent,
                "call": 1,
                "data": {"tool_call": {"name": "read_section_text", "input": "{}"}},
            },
            category="tool",
        ),
    )
    terminal.handle_event(
        _event(
            "agent.tool_call.output",
            {
                "agent": agent,
                "call": 1,
                "status": "success",
                "duration_seconds": 1.234,
                "data": {"content": [{"type": "text", "text": "完整工具结果不得显示"}]},
            },
            category="tool",
        ),
    )
    terminal.handle_event(
        _event(
            "workflow_phase_changed",
            {"from": "risk_hypothesis", "to": "risk_verification"},
            category="business",
        ),
    )
    # 正式系统可能在首次业务提交时先变更阶段，但当前 Agent 仍继续提交。
    terminal.handle_event(
        _event(
            "agent.model_call.input",
            {"agent": agent, "data": {}},
            category="model",
        ),
    )
    terminal.handle_event(
        _event(
            "agent_run_finished",
            {
                "agent_name": "风险假设主 Agent",
                "agent_run_id": "agent-run-1",
                "run_attempt": 1,
                "react_iters_used": 7,
                "react_max_iters": 50,
                "finished_reason": "completed",
                "submission_count": 2,
                "duration_seconds": 12.345,
            },
            category="agent_lifecycle",
        ),
    )
    terminal.flush_transition()

    text = output.getvalue()
    assert "[阶段执行 #1 开始] 风险假设" in text
    assert "[Agent 执行 #1 开始] 风险假设主 Agent  ReAct 预算 50" in text
    assert "[工具成功]" not in text
    assert (
        "[Agent 执行 #1 结束] 风险假设主 Agent  ReAct 7/50  "
        "退出 正常完成  提交 2  12.35s"
    ) in text
    assert "[阶段转换] 风险假设 → 风险验证" in text
    assert text.count("[Agent 执行 #1 开始] 风险假设主 Agent") == 1
    assert "模型回复不得显示" not in text
    assert "完整工具结果不得显示" not in text
    assert "\x1b[" not in text
    assert "⠋" not in text


def test_terminal_formats_tool_failure_unknown_skill_and_subagent() -> None:
    output = StringIO()
    terminal = DevelopmentTerminal(output=output, interactive=False)
    main = {"name": "风险验证主 Agent", "instance": 1}
    child = {"name": "财务异常核验", "instance": 2}

    terminal.handle_event(
        _event(
            "agent.tool_call.input",
            {"agent": main, "call": 1, "data": {"tool_call": {"name": "create_subagent", "input": '{"name":"财务异常核验"}'}}},
            category="tool",
        ),
    )
    terminal.handle_event(
        _event(
            "财务异常核验",
            {"name": "财务异常核验", "summary": "开始受托分析。"},
            category="subagent",
        ),
    )
    terminal.handle_event(
        _event(
            "agent.model_call.input",
            {"agent": child, "data": {}},
            category="model",
        ),
    )
    terminal.handle_event(
        _event(
            "agent.tool_call.input",
            {"agent": child, "call": 2, "data": {"tool_call": {"name": "select_quote", "input": "{}"}}},
            category="tool",
        ),
    )
    terminal.handle_event(
        _event(
            "agent.tool_call.error",
            {
                "agent": child,
                "call": 2,
                "status": "failure",
                "duration_seconds": 0.03,
                "data": {"message": "错" * 140},
            },
            category="tool",
            sequence=123,
        ),
    )
    terminal.handle_event(
        _event(
            "agent.tool_call.error",
            {
                "agent": main,
                "call": 1,
                "status": "failure",
                "duration_seconds": 0.5,
                "data": {"message": "子 Agent 模型请求超时"},
            },
            category="tool",
            sequence=124,
        ),
    )
    terminal.handle_event(
        _event(
            "agent.tool_call.input",
            {"agent": main, "call": 3, "data": {"tool_call": {"name": "Skill", "input": '{"name":"风险假设来源引用预览"}'}}},
            category="tool",
        ),
    )
    terminal.handle_event(
        _event(
            "agent.tool_call.output",
            {"agent": main, "call": 3, "status": "success", "duration_seconds": 0.2, "data": {"state": "success"}},
            category="tool",
        ),
    )
    terminal.handle_event(
        _event(
            "agent.tool_call.output",
            {"agent": main, "call": 4, "status": "unknown", "duration_seconds": 0.1, "data": {}},
            category="tool",
        ),
    )
    terminal.finish_agents(failed=False)

    text = output.getvalue()
    assert "create_subagent" not in text
    assert "[Subagent 开始] 财务异常核验" in text
    assert "[工具失败 #123] 财务异常核验 / select_quote  0.03s" in text
    assert "[工具失败 #124] create_subagent  0.50s" not in text
    failure_line = next(
        line for line in text.splitlines() if line.startswith("[工具失败 #123]")
    )
    assert len(failure_line.rsplit("  ", 1)[-1]) == 100
    assert "[Skill] 已加载 风险假设来源引用预览" in text
    assert "[工具完成，状态未知] unknown" in text
    assert "[Subagent 失败] 财务异常核验" in text
    assert "[Subagent 结束] 财务异常核验" not in text


def test_terminal_prints_every_repeated_stage_and_agent_run() -> None:
    output = StringIO()
    terminal = DevelopmentTerminal(output=output, interactive=False)
    for attempt in (1, 2, 3):
        terminal.handle_event(
            _event(
                "workflow_stage_started",
                {"phase": "risk_verification", "phase_attempt": attempt},
                category="workflow",
            ),
        )
        terminal.handle_event(
            _event(
                "agent_run_started",
                {
                    "agent_name": "风险验证主 Agent",
                    "agent_run_id": f"run-{attempt}",
                    "run_attempt": attempt,
                    "react_max_iters": 45,
                },
                category="agent_lifecycle",
            ),
        )
        terminal.handle_event(
            _event(
                "agent_run_finished",
                {
                    "agent_name": "风险验证主 Agent",
                    "agent_run_id": f"run-{attempt}",
                    "run_attempt": attempt,
                    "react_iters_used": 45 if attempt < 3 else 9,
                    "react_max_iters": 45,
                    "finished_reason": (
                        "exceed_max_iters" if attempt < 3 else "completed"
                    ),
                    "submission_count": attempt,
                    "duration_seconds": float(attempt),
                },
                category="agent_lifecycle",
            ),
        )

    text = output.getvalue()
    assert text.count("[阶段执行 #") == 3
    assert sum(
        line.startswith("[阶段执行 #") and "开始] 风险验证" in line
        for line in text.splitlines()
    ) == 3
    assert text.count("[Agent 执行 #") == 6
    assert "退出 轮次耗尽" in text


def test_terminal_finishes_subagent_from_explicit_runtime_observation() -> None:
    output = StringIO()
    terminal = DevelopmentTerminal(output=output, interactive=False)

    terminal.handle_event(
        _event(
            "财务异常核验",
            {"name": "财务异常核验", "summary": "开始受托分析。"},
            category="subagent",
        ),
    )
    terminal.handle_event(
        _event(
            "财务异常核验",
            {"name": "财务异常核验", "summary": "已返回分析结果。"},
            category="subagent",
        ),
    )

    text = output.getvalue()
    assert text.count("[Subagent 开始] 财务异常核验") == 1
    assert text.count("[Subagent 结束] 财务异常核验") == 1
