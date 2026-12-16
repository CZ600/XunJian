from types import SimpleNamespace

from xunjianagent.agent_runtime import AgentRunLifecycle


def test_agent_run_lifecycle_clamps_agentscope_exhausted_iteration_counter() -> None:
    events: list[tuple[str, str, str, dict[str, object]]] = []
    lifecycle = AgentRunLifecycle(
        "测试 Agent",
        45,
        1,
        lambda category, name, summary, details: events.append(
            (category, name, summary, details),
        ),
    )

    lifecycle.start()
    lifecycle.finish(
        agent=SimpleNamespace(
            state=SimpleNamespace(
                reply_context=SimpleNamespace(cur_iter=46),
            ),
        ),
        finished_reason="exceed_max_iters",
    )

    assert events[-1][3]["react_iters_used"] == 45
    assert events[-1][3]["react_max_iters"] == 45
