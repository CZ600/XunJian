"""LLM 测评指标采集（collector / TeeSink / TeeObserve / storage）的单元测试。

覆盖：
- ``LlmMetricsCollector`` 对 ``model_call.output`` 事件的 token 累加。
- ``LlmMetricsCollector`` 对 ``model_call.error`` / observe retry 的重试/错误计数。
- ``TeeSink`` / ``TeeObserve`` 单路故障不影响其他路。
- ``SQLiteWorkflowStorage.save_llm_metrics`` / ``save_run_retries`` 的写入语义。
- ``derive_env_label`` 的域名派生规则。
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from xunjianagent.metrics import (
    LlmMetricsCollector,
    TeeObserve,
    TeeSink,
    derive_env_label,
)
from xunjianagent.runtime_observation import RuntimeObservation
from xunjianagent.workflow.storage import SQLiteWorkflowStorage


# ---------------------------------------------------------------- #
# 测试辅助
# ---------------------------------------------------------------- #


def _model_output_event(
    agent_name: str,
    *,
    input_tokens: int = 100,
    output_tokens: int = 20,
    cache_creation: int = 0,
    cache_read: int = 0,
    model_seconds: float = 1.5,
    workflow_phase: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """构造一条与中间件 _emit 输出一致的 model_call.output 事件。"""

    event = {
        "agent": {"name": agent_name, "session_id": "sess-1"},
        "value": {
            "content": [],
            "usage": {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cache_creation_input_tokens": cache_creation,
                "cache_input_tokens": cache_read,
                "time": model_seconds,
            },
        },
    }
    if workflow_phase is not None:
        event["workflow_phase"] = workflow_phase
    return (
        "model_call.output",
        event,
    )


# ---------------------------------------------------------------- #
# LlmMetricsCollector
# ---------------------------------------------------------------- #


def test_collector_accumulates_model_call_output() -> None:
    """两次 model_call.output 应累加 token、调用次数和模型耗时。"""

    collector = LlmMetricsCollector(env_label="test-env")
    collector(*_model_output_event("风险假设 Agent", input_tokens=100, output_tokens=20))
    collector(
        *_model_output_event(
            "风险假设 Agent",
            input_tokens=50,
            output_tokens=10,
            cache_read=30,
            model_seconds=2.0,
        ),
    )

    snapshot = collector.snapshot()
    bucket = snapshot["风险假设 Agent"]
    assert bucket["model_calls"] == 2
    assert bucket["input_tokens"] == 150
    assert bucket["output_tokens"] == 30
    assert bucket["cache_read_tokens"] == 30
    assert bucket["cache_creation_tokens"] == 0
    assert bucket["model_seconds"] == 3.5


def test_collector_buckets_by_agent_name() -> None:
    """不同 agent 的事件分别入桶，互不混淆。"""

    collector = LlmMetricsCollector(env_label="test-env")
    collector(*_model_output_event("风险假设 Agent", input_tokens=100))
    collector(*_model_output_event("风险验证 Agent", input_tokens=200))

    snapshot = collector.snapshot()
    assert snapshot["风险假设 Agent"]["input_tokens"] == 100
    assert snapshot["风险验证 Agent"]["input_tokens"] == 200


def test_collector_ignores_non_output_events() -> None:
    """tool_call / model_call.input 等事件不应被计入模型指标。"""

    collector = LlmMetricsCollector(env_label="test-env")
    collector("model_call.input", {"agent": {"name": "风险假设 Agent"}})
    collector("tool_call.output", {"agent": {"name": "风险假设 Agent"}})
    assert collector.snapshot() == {}


def test_collector_uses_explicit_record_phase_for_primary_agent() -> None:
    """记录中带有显式阶段时，指标不依赖主 Agent 显示名称。"""

    collector = LlmMetricsCollector(env_label="test-env")
    collector(
        *_model_output_event(
            "风险验证主 Agent",
            workflow_phase="risk_verification",
        ),
    )

    assert collector.workflow_phases == {"风险验证主 Agent": "risk_verification"}


def test_collector_handles_missing_usage() -> None:
    """模型返回未带 usage 时只计调用次数，token 记 0，不抛错。"""

    collector = LlmMetricsCollector(env_label="test-env")
    collector(
        "model_call.output",
        {"agent": {"name": "Agent"}, "value": {"content": []}},
    )
    bucket = collector.snapshot()["Agent"]
    assert bucket["model_calls"] == 1
    assert bucket["input_tokens"] == 0


def test_collector_snapshot_is_independent_copy() -> None:
    """snapshot 返回浅拷贝，外部修改不影响内部累积状态。"""

    collector = LlmMetricsCollector(env_label="test-env")
    collector(*_model_output_event("Agent", input_tokens=10))
    snapshot = collector.snapshot()
    snapshot["Agent"]["input_tokens"] = 99999
    assert collector.snapshot()["Agent"]["input_tokens"] == 10


# ---------------------------------------------------------------- #
# TeeSink
# ---------------------------------------------------------------- #


def test_tee_sink_broadcasts_to_all_downstreams() -> None:
    """一次 __call__ 应被所有下游收到。"""

    calls: list[tuple[str, Any]] = []
    collector = LlmMetricsCollector(env_label="test-env")
    tee = TeeSink([lambda k, v: calls.append((k, v)), collector])
    tee(*_model_output_event("Agent", input_tokens=42))

    assert calls[0][0] == "model_call.output"
    assert collector.snapshot()["Agent"]["input_tokens"] == 42


def test_tee_sink_isolates_downstream_failure() -> None:
    """一个下游抛错，其他下游仍应正常收到后续事件。"""

    received: list[str] = []

    def broken_sink(kind: str, value: Any) -> None:
        raise RuntimeError("下游故障")

    collector = LlmMetricsCollector(env_label="test-env")
    tee = TeeSink([broken_sink, lambda k, v: received.append(k), collector])
    # 不应抛错。
    tee(*_model_output_event("Agent", input_tokens=1))
    tee(*_model_output_event("Agent", input_tokens=2))

    # 正常下游收到了两次。
    assert received == ["model_call.output", "model_call.output"]
    assert collector.snapshot()["Agent"]["model_calls"] == 2


def test_tee_sink_skips_none_downstreams() -> None:
    """None 下游应被忽略，便于调用方直接传入可能为 None 的 record_sink。"""

    collector = LlmMetricsCollector(env_label="test-env")
    tee = TeeSink([None, collector])
    tee(*_model_output_event("Agent"))
    assert collector.snapshot()["Agent"]["model_calls"] == 1


# ---------------------------------------------------------------- #
# derive_env_label
# ---------------------------------------------------------------- #


def test_derive_env_label_takes_last_two_domain_parts() -> None:
    """多级域名取末两段，去掉 www 前缀。"""

    assert (
        derive_env_label(
            "https://open.bigmodel.cn/api/paas/v4",
            "glm-4-flash",
        )
        == "bigmodel.cn/glm-4-flash"
    )
    assert (
        derive_env_label("https://www.example.com/v1", "gpt-4o")
        == "example.com/gpt-4o"
    )


def test_derive_env_label_two_part_host_unchanged() -> None:
    """本身只有两段的域名保持原样。"""

    assert (
        derive_env_label("https://api.deepseek.com/v1", "deepseek-chat")
        == "deepseek.com/deepseek-chat"
    )


def test_derive_env_label_localhost() -> None:
    """本地部署以 localhost 作为标识。"""

    assert (
        derive_env_label("http://localhost:8000/v1", "qwen2")
        == "localhost/qwen2"
    )


def test_derive_env_label_missing_inputs() -> None:
    """base_url 或 model_name 缺失时给出兜底标签，绝不抛错。"""

    assert derive_env_label("", "glm-4") == "unknown/glm-4"
    assert derive_env_label("https://x.cn", "") == "x.cn/unknown-model"


# ---------------------------------------------------------------- #
# SQLiteWorkflowStorage.save_llm_metrics
# ---------------------------------------------------------------- #


def _create_task(storage: SQLiteWorkflowStorage) -> str:
    created = storage.create_task(
        company_code="000038.SZ",
        company_name="测试公司",
        risk_hypotheses=[],
    )
    return created.task_id


def _read_metrics(db_path: Path, task_id: str) -> list[dict[str, Any]]:
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM llm_run_metrics WHERE task_id = ? ORDER BY agent_name",
            (task_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def test_save_llm_metrics_writes_one_row_per_agent(tmp_path: Path) -> None:
    """每个 agent 一行，字段从 snapshot 映射到列。"""

    db = tmp_path / "wf.sqlite3"
    storage = SQLiteWorkflowStorage(db)
    task_id = _create_task(storage)

    collector = LlmMetricsCollector(env_label="bigmodel.cn/glm-4-flash")
    collector(*_model_output_event("风险假设 Agent", input_tokens=100, output_tokens=20))
    collector(*_model_output_event("风险验证 Agent", input_tokens=200, output_tokens=40))

    storage.save_llm_metrics(
        task_id=task_id,
        env_label=collector.env_label,
        agent_metrics=collector.snapshot(),
        wall_clock_seconds=42.5,
        workflow_phases={
            "风险假设 Agent": "risk_hypothesis",
            "风险验证 Agent": "risk_verification",
        },
    )

    rows = _read_metrics(db, task_id)
    assert len(rows) == 2
    by_agent = {r["agent_name"]: r for r in rows}
    assert by_agent["风险假设 Agent"]["input_tokens"] == 100
    assert by_agent["风险假设 Agent"]["workflow_phase"] == "risk_hypothesis"
    assert by_agent["风险验证 Agent"]["input_tokens"] == 200
    assert by_agent["风险验证 Agent"]["workflow_phase"] == "risk_verification"
    assert by_agent["风险假设 Agent"]["wall_clock_seconds"] == 42.5
    assert all(r["env_label"] == "bigmodel.cn/glm-4-flash" for r in rows)


def test_save_llm_metrics_uses_explicit_phase_for_renamed_agent(
    tmp_path: Path,
) -> None:
    """显式阶段应覆盖 Agent 显示名称，名称变化不能写成 unknown。"""

    db = tmp_path / "wf.sqlite3"
    storage = SQLiteWorkflowStorage(db)
    task_id = _create_task(storage)

    collector = LlmMetricsCollector(env_label="env/test")
    collector.set_workflow_phase("risk_verification")
    collector(*_model_output_event("风险核查主 Agent（改名）"))

    storage.save_llm_metrics(
        task_id=task_id,
        env_label=collector.env_label,
        agent_metrics=collector.snapshot(),
        workflow_phases=collector.workflow_phases,
    )

    rows = _read_metrics(db, task_id)
    assert len(rows) == 1
    assert rows[0]["agent_name"] == "风险核查主 Agent（改名）"
    assert rows[0]["workflow_phase"] == "risk_verification"


def test_save_llm_metrics_overwrites_on_retry(tmp_path: Path) -> None:
    """同一任务再次保存应覆盖旧指标，而非累加成两批。"""

    db = tmp_path / "wf.sqlite3"
    storage = SQLiteWorkflowStorage(db)
    task_id = _create_task(storage)

    storage.save_llm_metrics(
        task_id=task_id,
        env_label="env-a",
        agent_metrics={"风险假设 Agent": {"model_calls": 3, "input_tokens": 300}},
    )
    # 重试：新指标应完全取代旧值。
    storage.save_llm_metrics(
        task_id=task_id,
        env_label="env-a",
        agent_metrics={"风险假设 Agent": {"model_calls": 1, "input_tokens": 50}},
    )

    rows = _read_metrics(db, task_id)
    assert len(rows) == 1
    assert rows[0]["model_calls"] == 1
    assert rows[0]["input_tokens"] == 50
    assert rows[0]["workflow_phase"] == "unknown"


def test_save_llm_metrics_unknown_task_raises(tmp_path: Path) -> None:
    """未在 assessment_tasks 登记的 task_id 应抛 KeyError，不静默写入。"""

    storage = SQLiteWorkflowStorage(tmp_path / "wf.sqlite3")
    try:
        storage.save_llm_metrics(
            task_id="TASK-NOPE",
            env_label="env",
            agent_metrics={"Agent": {"model_calls": 1}},
        )
    except KeyError:
        return
    raise AssertionError("应抛 KeyError")


# ---------------------------------------------------------------- #
# LlmMetricsCollector: retry / error 计数
# ---------------------------------------------------------------- #


def _model_error_event(
    agent_name: str,
    error_type: str = "TimeoutError",
    message: str = "请求超时",
) -> tuple[str, dict[str, Any]]:
    """构造一条与中间件 _emit 输出一致的 model_call.error 事件。"""

    return (
        "model_call.error",
        {
            "agent": {"name": agent_name, "session_id": "sess-1"},
            "value": {
                "type": error_type,
                "message": message,
                "arguments": [],
            },
        },
    )


def test_collector_counts_model_call_error() -> None:
    """model_call.error 应记为 model_call_error，按 agent 分桶。"""

    collector = LlmMetricsCollector(env_label="test-env")
    collector(*_model_error_event("风险假设 Agent", "TimeoutError"))
    collector(*_model_error_event("风险假设 Agent", "ConnectionError"))

    retries = collector.retry_snapshot()
    assert len(retries) == 1
    record = retries[0]
    assert record["agent_name"] == "风险假设 Agent"
    assert record["reason_type"] == "model_call_error"
    assert record["occurrence"] == 2
    # last_detail 记最后一次的错误类型。
    assert record["last_detail"] == "ConnectionError"


def test_collector_observe_counts_phase_retry() -> None:
    """executor 三类重试信号经 observe 记入 <executor> 桶。"""

    collector = LlmMetricsCollector(env_label="test-env")
    collector.observe(
        RuntimeObservation("retry", "idle_step_retried", "空转重试1"),
    )
    collector.observe(
        RuntimeObservation("retry", "idle_step_retried", "空转重试2"),
    )
    collector.observe(
        RuntimeObservation(
            "retry",
            "retryable_failure_retried",
            "从可重试异常继续",
        ),
    )

    retries = collector.retry_snapshot()
    by_dim = {(r["agent_name"], r["reason_type"]): r for r in retries}
    assert by_dim["<executor>", "phase_idle_retry"]["occurrence"] == 2
    assert by_dim["<executor>", "retryable_failure_retry"]["occurrence"] == 1


def test_collector_observe_counts_agent_retry() -> None:
    """agent 内重试（name 是 agent 名）走 agent_retry 分支。"""

    collector = LlmMetricsCollector(env_label="test-env")
    collector.observe(
        RuntimeObservation("retry", "报告生成 Agent", "报告生成第1次失败"),
    )
    collector.observe(
        RuntimeObservation("retry", "报告生成 Agent", "报告生成第2次失败"),
    )

    retries = collector.retry_snapshot()
    assert len(retries) == 1
    record = retries[0]
    assert record["agent_name"] == "报告生成 Agent"
    assert record["reason_type"] == "agent_retry"
    assert record["occurrence"] == 2


def test_collector_observe_ignores_non_retry_category() -> None:
    """非 retry category 的 observe 信号不应被计入重试。"""

    collector = LlmMetricsCollector(env_label="test-env")
    collector.observe(RuntimeObservation("agent", "MAIN", "开始运行"))
    collector.observe(RuntimeObservation("lgbm", "prefetch_done", "完成"))
    assert collector.retry_snapshot() == []


def test_collector_record_task_failure() -> None:
    """record_task_failure 注入 task_failure 维度。"""

    collector = LlmMetricsCollector(env_label="test-env")
    collector.record_task_failure("WorkflowStateError")
    collector.record_task_failure("RuntimeError")

    retries = collector.retry_snapshot()
    assert len(retries) == 1
    record = retries[0]
    assert record["agent_name"] == "<task>"
    assert record["reason_type"] == "task_failure"
    assert record["occurrence"] == 2
    assert record["last_detail"] == "RuntimeError"


def test_collector_retries_independent_from_tokens() -> None:
    """token 桶和重试桶互不影响：snapshot 和 retry_snapshot 各自独立。"""

    collector = LlmMetricsCollector(env_label="test-env")
    collector(*_model_output_event("Agent", input_tokens=100))
    collector(*_model_error_event("Agent"))
    collector.observe(RuntimeObservation("retry", "idle_step_retried", "x"))

    assert collector.snapshot()["Agent"]["input_tokens"] == 100
    assert collector.snapshot()["Agent"]["model_calls"] == 1
    assert len(collector.retry_snapshot()) == 2  # model_call_error + phase_idle


# ---------------------------------------------------------------- #
# TeeObserve
# ---------------------------------------------------------------- #


def test_tee_observe_broadcasts_to_callback_and_collector() -> None:
    """一次 observe 应同时到达原回调和 collector。"""

    received: list[str] = []
    collector = LlmMetricsCollector(env_label="test-env")
    tee = TeeObserve(
        lambda obs: received.append(obs.name),
        collector,
    )
    tee(RuntimeObservation("retry", "idle_step_retried", "空转"))

    assert received == ["idle_step_retried"]
    assert collector.retry_snapshot()[0]["reason_type"] == "phase_idle_retry"


def test_tee_observe_isolates_callback_failure() -> None:
    """原回调抛错时，collector 仍应收到信号。"""

    collector = LlmMetricsCollector(env_label="test-env")

    def broken_callback(obs: RuntimeObservation) -> None:
        raise RuntimeError("回调故障")

    tee = TeeObserve(broken_callback, collector)
    # 不应抛错。
    tee(RuntimeObservation("retry", "idle_step_retried", "空转"))
    assert collector.retry_snapshot()[0]["occurrence"] == 1


def test_tee_observe_handles_none_callback() -> None:
    """callback 为 None 时（纯采集场景），collector 仍正常工作。"""

    collector = LlmMetricsCollector(env_label="test-env")
    tee = TeeObserve(None, collector)
    tee(RuntimeObservation("retry", "idle_step_retried", "空转"))
    assert len(collector.retry_snapshot()) == 1


# ---------------------------------------------------------------- #
# SQLiteWorkflowStorage.save_run_retries
# ---------------------------------------------------------------- #


def _read_retries(db_path: Path, task_id: str) -> list[dict[str, Any]]:
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM agent_run_retries WHERE task_id = ? "
            "ORDER BY agent_name, reason_type",
            (task_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def test_save_run_retries_writes_one_row_per_dimension(tmp_path: Path) -> None:
    """每个 (agent, reason_type) 维度一行，字段正确映射。"""

    db = tmp_path / "wf.sqlite3"
    storage = SQLiteWorkflowStorage(db)
    task_id = _create_task(storage)

    storage.save_run_retries(
        task_id=task_id,
        env_label="bigmodel.cn/glm-4-flash",
        retry_records=[
            {
                "agent_name": "风险假设 Agent",
                "reason_type": "model_call_error",
                "occurrence": 3,
                "last_detail": "TimeoutError",
            },
            {
                "agent_name": "<executor>",
                "reason_type": "phase_idle_retry",
                "occurrence": 1,
                "last_detail": "空转重试",
            },
        ],
    )

    rows = _read_retries(db, task_id)
    assert len(rows) == 2
    by_dim = {(r["agent_name"], r["reason_type"]): r for r in rows}
    assert by_dim["风险假设 Agent", "model_call_error"]["occurrence"] == 3
    assert by_dim["<executor>", "phase_idle_retry"]["occurrence"] == 1
    assert all(r["env_label"] == "bigmodel.cn/glm-4-flash" for r in rows)


def test_save_run_retries_overwrites_on_retry(tmp_path: Path) -> None:
    """同一任务再次保存应覆盖旧记录。"""

    db = tmp_path / "wf.sqlite3"
    storage = SQLiteWorkflowStorage(db)
    task_id = _create_task(storage)

    storage.save_run_retries(
        task_id=task_id,
        env_label="env-a",
        retry_records=[
            {"agent_name": "Agent", "reason_type": "model_call_error",
             "occurrence": 5, "last_detail": "old"},
        ],
    )
    storage.save_run_retries(
        task_id=task_id,
        env_label="env-a",
        retry_records=[
            {"agent_name": "Agent", "reason_type": "model_call_error",
             "occurrence": 1, "last_detail": "new"},
        ],
    )

    rows = _read_retries(db, task_id)
    assert len(rows) == 1
    assert rows[0]["occurrence"] == 1
    assert rows[0]["last_detail"] == "new"


def test_save_run_retries_empty_records_is_noop(tmp_path: Path) -> None:
    """空记录列表不应写入任何行（但也不报错）。"""

    db = tmp_path / "wf.sqlite3"
    storage = SQLiteWorkflowStorage(db)
    task_id = _create_task(storage)

    storage.save_run_retries(task_id=task_id, env_label="env", retry_records=[])
    assert _read_retries(db, task_id) == []


def test_save_run_retries_unknown_task_raises(tmp_path: Path) -> None:
    """未登记的 task_id 应抛 KeyError。"""

    storage = SQLiteWorkflowStorage(tmp_path / "wf.sqlite3")
    try:
        storage.save_run_retries(
            task_id="TASK-NOPE",
            env_label="env",
            retry_records=[
                {"agent_name": "Agent", "reason_type": "x", "occurrence": 1},
            ],
        )
    except KeyError:
        return
    raise AssertionError("应抛 KeyError")
