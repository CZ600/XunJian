from __future__ import annotations

from pathlib import Path
from typing import Any

from agentscope.message import AssistantMsg
from agentscope.state import AgentState
from agentscope.tool import Toolkit
import pytest
from pydantic import SecretStr

from xunjianagent.config import RuntimeConfig
from xunjianagent.risk_verification import LiveRiskVerificationAgent
from xunjianagent.runtime_observation import RuntimeObservation
from xunjianagent.sources import TocIndexTool
from xunjianagent.workflow import (
    AgentRetryExhausted,
    AssessmentTaskExecutor,
    HypothesisStatus,
    RiskHypothesisDiscard,
    RiskHypothesisInput,
)


PREVIEW_SKILL = (
    Path(__file__).parents[1]
    / "xunjianagent"
    / "skills"
    / "风险验证来源引用预览"
)
TOC_INDEX_PATH = (
    Path(__file__).parents[1]
    / "output"
    / "toc_extract"
    / "000038.SZ_2022_annual_report_cn_1213267792_索引.json"
)


class _CheckpointingRunner:
    agent_state_key = "test-risk-verification-agent"

    def __init__(
        self,
        state_json: str = '{"context":[]}',
        *,
        max_submissions: int | None = None,
    ) -> None:
        self._state_json = state_json
        self._max_submissions = max_submissions
        self._submission_count = 0

    def run_with_recovery(
        self,
        task: Any,
        submit: Any,
        recovery: Any,
    ) -> None:
        if (
            self._max_submissions is not None
            and self._submission_count >= self._max_submissions
        ):
            return
        hypothesis = next(
            item
            for item in task.risk_hypotheses
            if item.status is HypothesisStatus.PENDING
        )
        submit(
            RiskHypothesisDiscard(
                hypothesis_id=hypothesis.hypothesis_id,
                discard_reason="恢复测试中资料不足。",
                actor=self.agent_state_key,
            ),
        )
        self._submission_count += 1
        recovery.save(self._state_json, "business_submission")


class _PlainRunner:
    def __init__(self, *, max_submissions: int | None = None) -> None:
        self._max_submissions = max_submissions
        self._submission_count = 0

    def run(self, task: Any, submit: Any) -> None:
        if (
            self._max_submissions is not None
            and self._submission_count >= self._max_submissions
        ):
            return
        hypothesis = next(
            item
            for item in task.risk_hypotheses
            if item.status is HypothesisStatus.PENDING
        )
        submit(
            RiskHypothesisDiscard(
                hypothesis_id=hypothesis.hypothesis_id,
                discard_reason="不保存 AgentState 的执行。",
                actor="plain-risk-verification-agent",
            ),
        )
        self._submission_count += 1


class _InterruptedRunner(_PlainRunner):
    def run(self, task: Any, submit: Any) -> None:
        super().run(task, submit)
        raise SystemExit("模拟进程在业务提交后异常退出")


def _create_task(executor: AssessmentTaskExecutor, count: int) -> Any:
    return executor.create_task(
        company_code="000038.SZ",
        company_name="深圳大通实业股份有限公司",
        risk_hypotheses=[
            RiskHypothesisInput(f"HYP-{index:03d}", f"第 {index} 项风险假设。")
            for index in range(1, count + 1)
        ],
    )


def test_interrupted_execution_keeps_committed_hypothesis_progress(
    tmp_path: Path,
) -> None:
    database = tmp_path / "workflow.sqlite3"
    interrupted_executor = AssessmentTaskExecutor(
        state_database=database,
        reports_directory=tmp_path / "reports",
        risk_verification_runner=_InterruptedRunner(),
    )
    created = _create_task(interrupted_executor, 2)

    try:
        interrupted_executor.run_next(created.task_id)
    except SystemExit:
        pass

    interrupted = interrupted_executor.get_task(created.task_id)
    resumed = AssessmentTaskExecutor(
        state_database=database,
        reports_directory=tmp_path / "reports",
        risk_verification_runner=_PlainRunner(),
    ).run_next(created.task_id)

    assert [item.status for item in interrupted.risk_hypotheses] == [
        HypothesisStatus.DISCARDED,
        HypothesisStatus.PENDING,
    ]
    assert [item.status for item in resumed.risk_hypotheses] == [
        HypothesisStatus.DISCARDED,
        HypothesisStatus.DISCARDED,
    ]


def test_stale_checkpoint_falls_back_to_committed_business_state(
    tmp_path: Path,
) -> None:
    database = tmp_path / "workflow.sqlite3"
    first = AssessmentTaskExecutor(
        state_database=database,
        reports_directory=tmp_path / "reports",
        risk_verification_runner=_CheckpointingRunner(max_submissions=1),
    )
    created = _create_task(first, 3)
    with pytest.raises(AgentRetryExhausted):
        first.run_next(created.task_id)
    second = AssessmentTaskExecutor(
        state_database=database,
        reports_directory=tmp_path / "reports",
        risk_verification_runner=_PlainRunner(max_submissions=1),
    )
    with pytest.raises(AgentRetryExhausted):
        second.run_next(created.task_id)

    observations: list[RuntimeObservation] = []
    resumed = AssessmentTaskExecutor(
        state_database=database,
        reports_directory=tmp_path / "reports",
        risk_verification_runner=_CheckpointingRunner(),
        observe=observations.append,
    ).run_next(created.task_id)

    assert all(
        item.status is HypothesisStatus.DISCARDED
        for item in resumed.risk_hypotheses
    )
    assert any(
        event.category == "recovery"
        and event.name == "business_state_fallback"
        for event in observations
    )


class _StatefulScriptedAgent:
    def __init__(
        self,
        *,
        name: str,
        toolkit: Toolkit,
        state: AgentState,
        hypothesis_ids: list[str],
        raise_after_submission: bool = False,
        **_kwargs: Any,
    ) -> None:
        self.name = name
        self.state = state
        self._toolkit = toolkit
        self._hypothesis_ids = hypothesis_ids
        self._raise_after_submission = raise_after_submission

    async def reply(self, _message: Any) -> Any:
        run_number = int(self.state.middle_context.get("run_number", 0)) + 1
        self.state.middle_context["run_number"] = run_number
        hypothesis_id = self._hypothesis_ids.pop(0)
        discard = await self._toolkit.get_tool("discard_risk_hypothesis")
        assert discard is not None
        await discard.call(
            hypothesis_id=hypothesis_id,
            discard_reason=f"第 {run_number} 次执行：资料不足。",
        )
        if self._raise_after_submission:
            raise SystemExit("模拟进程在业务提交后异常退出")
        return AssistantMsg(name=self.name, content=f"完成第 {run_number} 次执行。")


def _live_executor(
    database: Path,
    reports: Path,
    hypothesis_ids: list[str],
    observations: list[RuntimeObservation],
    *,
    interrupt_after_submission: bool = False,
) -> AssessmentTaskExecutor:
    def factory(**kwargs: Any) -> _StatefulScriptedAgent:
        return _StatefulScriptedAgent(
            **kwargs,
            hypothesis_ids=hypothesis_ids,
            raise_after_submission=interrupt_after_submission,
        )

    agent = LiveRiskVerificationAgent(
        config=RuntimeConfig(
            base_url="https://model.example/v1",
            api_key=SecretStr("test-only-secret"),
            model_name="test-model",
        ),
        toc_index_tool=TocIndexTool([]),
        preview_skill=PREVIEW_SKILL,
        observe=observations.append,
        agent_factory=factory,
    )
    return AssessmentTaskExecutor(
        state_database=database,
        reports_directory=reports,
        risk_verification_runner=agent,
        observe=observations.append,
    )


def test_live_agent_restores_agentscope_state_and_saves_safe_points(
    tmp_path: Path,
) -> None:
    database = tmp_path / "workflow.sqlite3"
    identifiers = ["HYP-001", "HYP-002"]
    first_observations: list[RuntimeObservation] = []
    first = _live_executor(
        database,
        tmp_path / "reports",
        identifiers,
        first_observations,
        interrupt_after_submission=True,
    )
    created = _create_task(first, 2)
    with pytest.raises(SystemExit):
        first.run_next(created.task_id)

    resumed_observations: list[RuntimeObservation] = []
    completed = _live_executor(
        database,
        tmp_path / "reports",
        identifiers,
        resumed_observations,
    ).run_next(created.task_id)

    assert all(
        item.status is HypothesisStatus.DISCARDED
        for item in completed.risk_hypotheses
    )
    second_audit = next(
        record
        for record in completed.audit_records
        if record.object_id == "HYP-002"
        and record.event_type == "risk_hypothesis_discarded"
    )
    assert second_audit.reason.startswith("第 2 次执行")
    assert any(
        event.category == "recovery" and event.name == "agent_state_restored"
        for event in resumed_observations
    )
    assert any(
        event.category == "checkpoint" and event.name == "agent_state_saved"
        for event in first_observations
    )


def test_corrupt_checkpoint_falls_back_without_replaying_business_results(
    tmp_path: Path,
) -> None:
    database = tmp_path / "workflow.sqlite3"
    corrupt = _CheckpointingRunner("not-json", max_submissions=1)
    corrupt.agent_state_key = LiveRiskVerificationAgent.agent_state_key
    first = AssessmentTaskExecutor(
        state_database=database,
        reports_directory=tmp_path / "reports",
        risk_verification_runner=corrupt,
    )
    created = _create_task(first, 2)
    with pytest.raises(AgentRetryExhausted):
        first.run_next(created.task_id)

    observations: list[RuntimeObservation] = []
    completed = _live_executor(
        database,
        tmp_path / "reports",
        ["HYP-002"],
        observations,
    ).run_next(created.task_id)

    assert all(
        item.status is HypothesisStatus.DISCARDED
        for item in completed.risk_hypotheses
    )
    assert any(
        event.category == "recovery"
        and event.name == "business_state_fallback"
        and "无法读取" in event.summary
        for event in observations
    )
