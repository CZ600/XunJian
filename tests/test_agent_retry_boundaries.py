from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest

from xunjianagent.runtime_observation import RuntimeObservation
from xunjianagent.workflow import (
    AssessmentTaskExecutor,
    AssessmentTaskView,
    AgentRetryExhausted,
    HypothesisSubmission,
    HypothesisStatus,
    RiskHypothesisDiscard,
    RiskHypothesisInput,
    TaskInterruptedError,
    WorkflowPhase,
    WorkflowStateError,
    default_task_progress,
    run_with_agent_retries,
)


class _OneAtATimeRunner:
    def __init__(self) -> None:
        self.calls = 0
        self.seen: list[tuple[str, ...]] = []

    def run(
        self,
        task: AssessmentTaskView,
        submit: Callable[[object], AssessmentTaskView],
    ) -> None:
        self.calls += 1
        pending = tuple(
            item.hypothesis_id
            for item in task.risk_hypotheses
            if item.status == "pending"
        )
        self.seen.append(pending)
        if pending:
            submit(
                RiskHypothesisDiscard(
                    pending[0],
                    "测试材料不足。",
                    "test-agent",
                ),
            )


def _executor(
    tmp_path: Path,
    runner: object,
    observations: list[RuntimeObservation] | None = None,
) -> AssessmentTaskExecutor:
    sink = observations.append if observations is not None else None
    return AssessmentTaskExecutor(
        state_database=tmp_path / "workflow.sqlite3",
        reports_directory=tmp_path / "reports",
        risk_verification_runner=runner,
        observe=sink,
    )


def _task(executor: AssessmentTaskExecutor, count: int = 2) -> AssessmentTaskView:
    return executor.create_task(
        company_code="000038.SZ",
        company_name="测试公司",
        risk_hypotheses=[
            RiskHypothesisInput(f"H-{index}", f"第 {index} 项风险。")
            for index in range(count)
        ],
    )


def test_agent_retry_processes_remaining_scope_before_returning(
    tmp_path: Path,
) -> None:
    runner = _OneAtATimeRunner()
    executor = _executor(tmp_path, runner)
    created = _task(executor, count=2)

    result = executor.run_next(created.task_id)

    assert runner.calls == 2
    assert runner.seen == [("H-0", "H-1"), ("H-1",)]
    assert result.workflow_phase == WorkflowPhase.REPORT_GENERATION


def test_agent_retry_exhausts_after_three_consecutive_idle_executions(
    tmp_path: Path,
) -> None:
    observations: list[RuntimeObservation] = []

    class _IdleRunner:
        calls = 0

        def run(self, *_args: object) -> None:
            self.calls += 1

    runner = _IdleRunner()
    executor = _executor(tmp_path, runner, observations)
    created = _task(executor, count=1)

    with pytest.raises(WorkflowStateError, match="连续 3 次"):
        executor.run_next(created.task_id)

    assert runner.calls == 3
    assert not any(event.name == "idle_step_retried" for event in observations)
    assert [
        event.name
        for event in observations
        if event.category == "retry"
    ] == [
        "agent_retry_scheduled",
        "agent_retry_scheduled",
        "agent_retry_exhausted",
    ]


def test_business_progress_resets_idle_counter_and_allows_more_than_three_runs(
    tmp_path: Path,
) -> None:
    runner = _OneAtATimeRunner()
    executor = _executor(tmp_path, runner)
    created = _task(executor, count=5)

    result = executor.run_next(created.task_id)

    assert runner.calls == 5
    assert result.workflow_phase == WorkflowPhase.REPORT_GENERATION


def test_agent_execution_has_hard_cap_even_with_continuous_progress(
    tmp_path: Path,
) -> None:
    runner = _OneAtATimeRunner()
    executor = _executor(tmp_path, runner)
    created = _task(executor, count=101)

    with pytest.raises(AgentRetryExhausted, match="安全上限 100"):
        executor.run_next(created.task_id)

    assert runner.calls == 100
    persisted = executor.get_task(created.task_id)
    assert sum(item.status == HypothesisStatus.DISCARDED for item in persisted.risk_hypotheses) == 100


def test_agent_error_after_scope_settled_does_not_start_another_execution(
    tmp_path: Path,
) -> None:
    class _SubmitThenFail:
        calls = 0

        def run(
            self,
            task: AssessmentTaskView,
            submit: Callable[[object], AssessmentTaskView],
        ) -> None:
            self.calls += 1
            pending = next(
                item
                for item in task.risk_hypotheses
                if item.status == "pending"
            )
            submit(
                RiskHypothesisDiscard(
                    pending.hypothesis_id,
                    "测试材料不足。",
                    "test-agent",
                ),
            )
            raise RuntimeError("收尾失败")

    runner = _SubmitThenFail()
    executor = _executor(tmp_path, runner)
    created = _task(executor, count=1)

    result = executor.run_next(created.task_id)

    assert runner.calls == 1
    assert result.workflow_phase == WorkflowPhase.REPORT_GENERATION


def test_repeating_identical_business_write_does_not_reset_idle_counter(
    tmp_path: Path,
) -> None:
    """修订号增长但业务字段未变时，仍应按连续空转耗尽。"""

    class _RepeatedSubmissionRunner:
        calls = 0

        def run(
            self,
            task: AssessmentTaskView,
            submit: Callable[[object], AssessmentTaskView],
        ) -> None:
            self.calls += 1
            submit(
                # 同一一级标签、同一内容的覆盖会追加审计并递增 revision，
                # 但不改变权威风险假设本身。
                HypothesisSubmission(
                    hypothesis_id="H-REPEAT",
                    description="固定核查方向。",
                    risk_type="财务风险",
                    expected_status=HypothesisStatus.PENDING,
                    reason="固定立项理由。",
                    actor="test-agent",
                ),
            )

    # 先让阶段进入 risk_hypothesis；该 runner 的重复覆盖应在 Agent 边界
    # 内耗尽，而不是因 revision 递增被错误地视为持续进展。
    executor = AssessmentTaskExecutor(
        state_database=tmp_path / "workflow.sqlite3",
        reports_directory=tmp_path / "reports",
        risk_hypothesis_runner=_RepeatedSubmissionRunner(),
    )
    created = executor.create_task(
        company_code="000038.SZ",
        company_name="测试公司",
        risk_hypotheses=[],
    )

    with pytest.raises(AgentRetryExhausted, match="连续 3 次"):
        executor.run_next(created.task_id)


def test_default_progress_ignores_revision_only_and_detects_business_change(
    tmp_path: Path,
) -> None:
    executor = AssessmentTaskExecutor(
        state_database=tmp_path / "workflow.sqlite3",
        reports_directory=tmp_path / "reports",
    )
    task = _task(executor, count=1)
    revision_only = replace(task, revision=task.revision + 1)
    changed = replace(
        revision_only,
        risk_hypotheses=(
            replace(
                task.risk_hypotheses[0],
                status=HypothesisStatus.DISCARDED,
                discard_reason="资料不足。",
            ),
        ),
    )
    assert default_task_progress(task, revision_only) is False
    assert default_task_progress(task, changed) is True


def test_agent_retry_preserves_control_exception_without_retry(
    tmp_path: Path,
) -> None:
    executor = AssessmentTaskExecutor(
        state_database=tmp_path / "workflow.sqlite3",
        reports_directory=tmp_path / "reports",
    )
    task = _task(executor, count=1)
    calls = 0

    def execute_once(_task: AssessmentTaskView, _execution: int) -> None:
        nonlocal calls
        calls += 1
        raise TaskInterruptedError("用户停止")

    with pytest.raises(TaskInterruptedError):
        run_with_agent_retries(
            agent_name="测试 Agent",
            phase="risk_verification",
            initial_task=task,
            execute_once=execute_once,
            load_task=lambda: task,
            is_complete=lambda _current: False,
            observe=None,
            max_idle_attempts=3,
        )
    assert calls == 1
