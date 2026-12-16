from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from threading import Event, Lock
from typing import Any

import pytest
from agentscope.message import TextBlock
from pydantic import SecretStr

from xunjianagent.config import RuntimeConfig
from xunjianagent.risk_verification import (
    LiveRiskVerificationSummary,
    RiskVerificationCoordinator,
    RiskVerificationScope,
)
from xunjianagent.workflow import (
    AssessmentTaskView,
    ExecutionCondition,
    HypothesisStatus,
    RiskHypothesisDiscard,
    RiskHypothesisInput,
    RiskHypothesisView,
    RiskPointStatus,
    RiskPointView,
    RiskVerificationCompletion,
    VerificationConclusionView,
    WorkflowPhase,
    WorkflowStateError,
)
from xunjianagent.risk_verification.prompts import workflow_message
from xunjianagent.workflow.storage import SQLiteWorkflowStorage


def _config(parallel: bool, *, max_idle_attempts: int = 3) -> RuntimeConfig:
    return RuntimeConfig(
        base_url="https://model.example/v1",
        api_key=SecretStr("test-secret"),
        model_name="test-model",
        risk_verification_parallel=parallel,
        agent_max_idle_attempts=max_idle_attempts,
    )


def _task() -> AssessmentTaskView:
    return AssessmentTaskView(
        task_id="TASK-ROUTE",
        company_code="000038.SZ",
        company_name="测试公司",
        workflow_phase=WorkflowPhase.RISK_VERIFICATION,
        execution_condition=ExecutionCondition.READY,
        revision=4,
        archived_at=None,
        risk_hypotheses=(
            RiskHypothesisView(
                "H-FIN",
                "核查财务方向",
                HypothesisStatus.PENDING,
                "财务风险",
            ),
            RiskHypothesisView(
                "H-GOV",
                "核查治理方向",
                HypothesisStatus.PENDING,
                "公司治理风险",
            ),
            RiskHypothesisView(
                "H-OTHER",
                "核查其他方向",
                HypothesisStatus.PENDING,
                "其他重大风险",
            ),
        ),
        risk_points=(),
        audit_records=(),
        report_path=None,
    )


class _Worker:
    def __init__(self, scope: RiskVerificationScope, seen: list[Any]) -> None:
        self.scope = scope
        self.seen = seen
        self.last_summary: LiveRiskVerificationSummary | None = None

    def run(self, task: AssessmentTaskView, submit: Any) -> None:
        del submit
        self.seen.append((self.scope, task))
        self.last_summary = LiveRiskVerificationSummary(
            self.scope.name,
            tuple(item.hypothesis_id for item in task.risk_hypotheses),
            (),
            (),
            "完成",
            completion_requested=True,
        )

    def run_with_recovery(
        self,
        task: AssessmentTaskView,
        submit: Any,
        recovery: Any,
    ) -> None:
        del recovery
        self.run(task, submit)


def test_parallel_routing_starts_only_non_empty_groups_and_merges_once() -> None:
    task = _task()
    seen: list[Any] = []
    submitted: list[Any] = []
    latest = replace(
        task,
        risk_hypotheses=tuple(
            replace(item, status=HypothesisStatus.PROCESSED)
            for item in task.risk_hypotheses
        ),
    )
    coordinator = RiskVerificationCoordinator(
        config=_config(True),
        worker_factory=lambda scope: _Worker(scope, seen),
        load_task=lambda _task_id: latest,
    )

    def submit(command: Any) -> AssessmentTaskView:
        submitted.append(command)
        return latest

    coordinator.run(task, submit)

    assert [scope.name for scope, _ in seen] == [
        "风险验证主 Agent（财务与会计）",
        "风险验证主 Agent（治理与关联交易）",
        "风险验证主 Agent（其他重大风险）",
    ]
    assert [
        tuple(item.hypothesis_id for item in projected.risk_hypotheses)
        for _scope, projected in seen
    ] == [("H-FIN",), ("H-GOV",), ("H-OTHER",)]
    assert len(submitted) == 1
    assert isinstance(submitted[0], RiskVerificationCompletion)


def test_single_mode_uses_legacy_name_and_all_classification_skills() -> None:
    task = _task()
    seen: list[Any] = []
    latest = replace(
        task,
        risk_hypotheses=tuple(
            replace(item, status=HypothesisStatus.DISCARDED)
            for item in task.risk_hypotheses
        ),
    )
    coordinator = RiskVerificationCoordinator(
        config=_config(False),
        worker_factory=lambda scope: _Worker(scope, seen),
        load_task=lambda _task_id: latest,
    )

    coordinator.run(task, lambda _command: latest)

    assert len(seen) == 1
    scope, projected = seen[0]
    assert scope.name == "风险验证主 Agent"
    assert scope.agent_state_key == "风险验证主 Agent"
    assert len(scope.category_skills) == 5
    assert tuple(item.hypothesis_id for item in projected.risk_hypotheses) == (
        "H-FIN",
        "H-GOV",
        "H-OTHER",
    )


def test_parallel_failure_keeps_other_group_results_and_retry_routes_remaining(
    tmp_path: Path,
) -> None:
    storage = SQLiteWorkflowStorage(tmp_path / "workflow.sqlite3")
    created = storage.create_task(
        company_code="000038.SZ",
        company_name="测试公司",
        risk_hypotheses=[
            # 让失败组先保留 pending，其他组可以独立提交并完成。
            # 风险假设阶段的一级标签不在这里重新推断。
            RiskHypothesisInput("H-FIN", "财务", "财务风险"),
            RiskHypothesisInput("H-GOV", "治理", "公司治理风险"),
            RiskHypothesisInput("H-OTHER", "其他", "其他重大风险"),
        ],
    )
    attempts: dict[str, int] = {}
    seen: list[str] = []

    class _FailingWorker(_Worker):
        def run(self, task: AssessmentTaskView, submit: Any) -> None:
            seen.append(self.scope.name)
            attempts[self.scope.name] = attempts.get(self.scope.name, 0) + 1
            if (
                self.scope.name == "风险验证主 Agent（治理与关联交易）"
                and attempts[self.scope.name] == 1
            ):
                raise RuntimeError("治理组故障")
            for hypothesis in task.risk_hypotheses:
                submit(
                    RiskHypothesisDiscard(
                        hypothesis.hypothesis_id,
                        "测试完成",
                        self.scope.name,
                    ),
                )
            self.last_summary = LiveRiskVerificationSummary(
                self.scope.name,
                tuple(item.hypothesis_id for item in task.risk_hypotheses),
                (),
                (),
                "完成",
                completion_requested=True,
            )

    def commit(command: Any) -> AssessmentTaskView:
        current = storage.get_task(created.task_id)
        if isinstance(command, RiskHypothesisDiscard):
            storage.discard_risk_hypothesis(task=current, command=command)
        elif isinstance(command, RiskVerificationCompletion):
            storage.advance_risk_verification(task=current, actor=command.actor)
        else:
            raise AssertionError(type(command).__name__)
        return storage.get_task(created.task_id)

    def build() -> RiskVerificationCoordinator:
        return RiskVerificationCoordinator(
            config=_config(True),
            worker_factory=lambda scope: _FailingWorker(scope, []),
            load_task=storage.get_task,
        )

    build().run(created, commit)
    after_run = storage.get_task(created.task_id)
    assert {
        item.hypothesis_id: item.status
        for item in after_run.risk_hypotheses
    } == {
        "H-FIN": HypothesisStatus.DISCARDED,
        "H-GOV": HypothesisStatus.DISCARDED,
        "H-OTHER": HypothesisStatus.DISCARDED,
    }
    assert attempts["风险验证主 Agent（治理与关联交易）"] == 2
    assert (
        after_run.workflow_phase
        == WorkflowPhase.REPORT_GENERATION
    )


def test_parallel_agent_retries_are_not_synchronized_into_waves(
    tmp_path: Path,
) -> None:
    storage = SQLiteWorkflowStorage(tmp_path / "workflow.sqlite3")
    # 这里的存储只用于让 scope 收敛和最终阶段屏障拥有真实权威状态。
    task = storage.create_task(
        company_code="000038.SZ",
        company_name="测试公司",
        risk_hypotheses=[
            RiskHypothesisInput("H-FIN", "财务", "财务风险"),
            RiskHypothesisInput("H-GOV", "治理", "公司治理风险"),
        ],
    )
    first_financial = Event()
    second_financial = Event()
    seen: list[tuple[str, int]] = []
    timeline: list[tuple[str, str, int]] = []
    counts: dict[str, int] = {}
    seen_lock = Lock()

    class _WaveWorker:
        def __init__(self, scope: RiskVerificationScope) -> None:
            self.scope = scope
            self.last_summary: LiveRiskVerificationSummary | None = None
            self.execution_attempt = 0

        def set_execution_attempt(self, execution_attempt: int) -> None:
            self.execution_attempt = execution_attempt

        def run(self, current: AssessmentTaskView, submit: Any) -> None:
            with seen_lock:
                attempt = counts.get(self.scope.name, 0) + 1
                counts[self.scope.name] = attempt
                seen.append((self.scope.name, attempt))
                timeline.append(("start", self.scope.name, attempt))
                assert self.execution_attempt == attempt
            if self.scope.name == "风险验证主 Agent（财务与会计）":
                if attempt == 1:
                    first_financial.set()
                    self.last_summary = LiveRiskVerificationSummary(
                        self.scope.name,
                        ("H-FIN",),
                        (),
                        (),
                        "",
                    )
                    with seen_lock:
                        timeline.append(("return", self.scope.name, attempt))
                    return
                second_financial.set()
            elif self.scope.name == "风险验证主 Agent（治理与关联交易）":
                assert first_financial.wait(timeout=2)
                # 财务组第二次执行必须在治理组第一次返回前启动，说明
                # coordinator 没有等待所有 Agent 对齐到同一重试波次。
                assert second_financial.wait(timeout=2)
                if attempt >= 2:
                    submit(
                        RiskHypothesisDiscard(
                            current.risk_hypotheses[0].hypothesis_id,
                            "治理组测试完成。",
                            self.scope.name,
                        ),
                    )
                with seen_lock:
                    timeline.append(("return", self.scope.name, attempt))
            if (
                self.scope.name == "风险验证主 Agent（财务与会计）"
                and attempt >= 2
            ):
                submit(
                    RiskHypothesisDiscard(
                        current.risk_hypotheses[0].hypothesis_id,
                        "财务组测试完成。",
                        self.scope.name,
                    ),
                )
            self.last_summary = LiveRiskVerificationSummary(
                self.scope.name,
                tuple(item.hypothesis_id for item in current.risk_hypotheses),
                (),
                (),
                "",
            )

    coordinator = RiskVerificationCoordinator(
        config=_config(True),
        worker_factory=_WaveWorker,
        load_task=storage.get_task,
    )

    def commit(command: Any) -> AssessmentTaskView:
        current = storage.get_task(task.task_id)
        if isinstance(command, RiskHypothesisDiscard):
            storage.discard_risk_hypothesis(task=current, command=command)
        elif isinstance(command, RiskVerificationCompletion):
            storage.advance_risk_verification(task=current, actor=command.actor)
        else:
            raise AssertionError(type(command).__name__)
        return storage.get_task(task.task_id)

    coordinator.run(task, commit)

    financial = "风险验证主 Agent（财务与会计）"
    governance = "风险验证主 Agent（治理与关联交易）"
    assert timeline.index(("start", financial, 2)) < timeline.index(
        ("return", governance, 1),
    )


def test_exhausted_parallel_group_stops_new_attempts_and_stage_retry_reroutes(
    tmp_path: Path,
) -> None:
    storage = SQLiteWorkflowStorage(tmp_path / "workflow.sqlite3")
    task = storage.create_task(
        company_code="000038.SZ",
        company_name="测试公司",
        risk_hypotheses=[
            RiskHypothesisInput("H-FIN", "财务", "财务风险"),
            RiskHypothesisInput("H-GOV", "治理", "公司治理风险"),
        ],
    )
    attempts: dict[str, int] = {}

    def commit(command: Any) -> AssessmentTaskView:
        current = storage.get_task(task.task_id)
        if isinstance(command, RiskHypothesisDiscard):
            storage.discard_risk_hypothesis(task=current, command=command)
        elif isinstance(command, RiskVerificationCompletion):
            storage.advance_risk_verification(task=current, actor=command.actor)
        else:
            raise AssertionError(type(command).__name__)
        return storage.get_task(task.task_id)

    class _FailingGroupWorker:
        def __init__(self, scope: RiskVerificationScope) -> None:
            self.scope = scope
            self.last_summary: LiveRiskVerificationSummary | None = None

        def run(self, current: AssessmentTaskView, submit: Any) -> None:
            attempts[self.scope.name] = attempts.get(self.scope.name, 0) + 1
            if self.scope.name == "风险验证主 Agent（治理与关联交易）":
                self.last_summary = LiveRiskVerificationSummary(
                    self.scope.name,
                    tuple(item.hypothesis_id for item in current.risk_hypotheses),
                    (),
                    (),
                    "",
                )
                return
            submit(
                RiskHypothesisDiscard(
                    current.risk_hypotheses[0].hypothesis_id,
                    "财务组测试完成。",
                    self.scope.name,
                ),
            )
            self.last_summary = LiveRiskVerificationSummary(
                self.scope.name,
                tuple(item.hypothesis_id for item in current.risk_hypotheses),
                (),
                (),
                "",
            )

    first = RiskVerificationCoordinator(
        config=_config(True),
        worker_factory=_FailingGroupWorker,
        load_task=storage.get_task,
    )
    with pytest.raises(WorkflowStateError, match="风险验证执行失败"):
        first.run(task, commit)

    after_failure = storage.get_task(task.task_id)
    assert after_failure.risk_hypotheses[0].status == HypothesisStatus.DISCARDED
    assert after_failure.risk_hypotheses[1].status == HypothesisStatus.PENDING
    assert attempts["风险验证主 Agent（治理与关联交易）"] == 3

    resumed_attempts: list[str] = []

    class _ResumedWorker(_FailingGroupWorker):
        def run(self, current: AssessmentTaskView, submit: Any) -> None:
            resumed_attempts.append(self.scope.name)
            submit(
                RiskHypothesisDiscard(
                    current.risk_hypotheses[0].hypothesis_id,
                    "阶段级重试完成。",
                    self.scope.name,
                ),
            )
            self.last_summary = LiveRiskVerificationSummary(
                self.scope.name,
                tuple(item.hypothesis_id for item in current.risk_hypotheses),
                (),
                (),
                "",
            )

    resumed = RiskVerificationCoordinator(
        config=_config(True),
        worker_factory=_ResumedWorker,
        load_task=storage.get_task,
    )
    resumed.run(after_failure, commit)
    assert resumed_attempts == ["风险验证主 Agent（治理与关联交易）"]
    assert storage.get_task(task.task_id).workflow_phase == WorkflowPhase.REPORT_GENERATION


def test_returned_free_text_without_hypothesis_is_visible_to_other_major_scope() -> None:
    point = RiskPointView(
        "RP-FREE",
        None,
        RiskPointStatus.RETURNED,
        "历史自由文本类型",
        (VerificationConclusionView(1, "概述", "结论", (), ()),),
    )
    task = replace(_task(), risk_hypotheses=(), risk_points=(point,))
    latest = replace(
        task,
        risk_points=(replace(point, status=RiskPointStatus.ACCEPTED),),
    )
    seen: list[Any] = []
    coordinator = RiskVerificationCoordinator(
        config=_config(True),
        worker_factory=lambda scope: _Worker(scope, seen),
        load_task=lambda _task_id: latest,
    )

    coordinator.run(task, lambda _command: latest)

    assert len(seen) == 1
    scope, projected = seen[0]
    assert scope.allowed_primary_categories == frozenset({"其他重大风险"})
    message = workflow_message(projected, scope=scope)
    assert any(
        isinstance(block, TextBlock) and "RP-FREE" in block.text
        for block in message.content
    )


def test_returned_point_keeps_processed_hypothesis_for_scope_validation() -> None:
    base = _task()
    hypothesis = replace(
        base.risk_hypotheses[0],
        status=HypothesisStatus.PROCESSED,
    )
    task = replace(
        base,
        risk_hypotheses=(
            hypothesis,
            replace(base.risk_hypotheses[1], status=HypothesisStatus.PROCESSED),
            replace(base.risk_hypotheses[2], status=HypothesisStatus.PROCESSED),
        ),
        risk_points=(
            RiskPointView(
                "RP-RETURNED",
                hypothesis.hypothesis_id,
                RiskPointStatus.RETURNED,
                "毛利率异动",
                (VerificationConclusionView(1, "概述", "结论", (), ()),),
            ),
        ),
    )
    latest = replace(
        task,
        risk_points=(replace(task.risk_points[0], status=RiskPointStatus.ACCEPTED),),
    )
    seen: list[Any] = []
    coordinator = RiskVerificationCoordinator(
        config=_config(True),
        worker_factory=lambda scope: _Worker(scope, seen),
        load_task=lambda _task_id: latest,
    )

    coordinator.run(task, lambda _command: latest)

    assert len(seen) == 1
    _scope, projected = seen[0]
    assert tuple(item.hypothesis_id for item in projected.risk_hypotheses) == (
        "H-FIN",
    )


def test_pending_hypothesis_rejects_whitespace_padded_primary_type() -> None:
    base = _task()
    task = replace(
        base,
        risk_hypotheses=(
            replace(base.risk_hypotheses[0], risk_type=" 财务风险 "),
            *base.risk_hypotheses[1:],
        ),
    )
    coordinator = RiskVerificationCoordinator(config=_config(True))

    with pytest.raises(WorkflowStateError, match="一级风险类型无效"):
        coordinator.run(task, lambda _command: task)
