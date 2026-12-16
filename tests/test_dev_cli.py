from __future__ import annotations

import json
import logging
import os
import shutil
import sqlite3
import subprocess
import sys
from dataclasses import replace
from io import StringIO
from pathlib import Path
from typing import Any

import pytest
from pydantic import SecretStr

from xunjianagent.api.settings import ApiSettings
from xunjianagent.config import RuntimeConfig
from xunjianagent.dev.cli import (
    DevCliOptions,
    _silence_development_console_logging,
    run_development_cli,
)
from xunjianagent.runtime_observation import RuntimeObservation
from xunjianagent.workflow import (
    AssessmentTaskView,
    SourceCitationDraft,
    EvidencePurpose,
    ExecutionCondition,
    FactClaimDraft,
    FactClaimReviewDraft,
    FactClaimReviewResult,
    HistoricalCaseDraft,
    HypothesisStatus,
    QuantitativeAssessmentView,
    RiskHypothesisCompletion,
    RiskHypothesisView,
    RiskPointSubmission,
    RiskPointStatus,
    RiskPointReviewSubmission,
    RiskPointView,
    VerificationConclusionDraft,
    WorkflowPhase,
    RiskHypothesisInput,
)
from xunjianagent.sources import SourceExcerpt, SourceIdentity, SourceKind, SourceLocator
from xunjianagent.workflow.storage import SQLiteWorkflowStorage
from xunjianagent.user_cli import _build_argument_parser, run_cli


def _xunjian_command(*arguments: str) -> list[str]:
    uv = shutil.which("uv")
    assert uv is not None
    return [uv, "run", "xunjian", *arguments]


def _config() -> RuntimeConfig:
    return RuntimeConfig(
        base_url="https://model.example/v1",
        api_key=SecretStr("test-only-secret"),
        model_name="test-model",
    )


def _task(
    phase: WorkflowPhase,
    *,
    revision: int,
    risk_points: tuple[RiskPointView, ...] = (),
) -> AssessmentTaskView:
    return AssessmentTaskView(
        task_id="TASK-ISOLATED",
        company_code="000036.SZ",
        company_name="华联控股股份有限公司",
        workflow_phase=phase,
        execution_condition=ExecutionCondition.READY,
        revision=revision,
        archived_at=None,
        risk_hypotheses=(),
        risk_points=risk_points,
        audit_records=(),
        report_path=None,
    )


class _FakeRunner:
    def __init__(self, settings: ApiSettings, **kwargs: Any) -> None:
        self.settings = settings
        self.record = kwargs["record_agent_conversation"]
        self.initial = _task(WorkflowPhase.RISK_HYPOTHESIS, revision=0)
        self.created: dict[str, object] = {}
        self.target_phase: WorkflowPhase | None = None

    def create_task(self, **kwargs: object) -> AssessmentTaskView:
        self.created = kwargs
        self.settings.state_database.touch()
        return self.initial

    def run(self, task_id: str, observe: Any, _cancel: Any, *, target_phase: WorkflowPhase | None = None) -> AssessmentTaskView:
        self.target_phase = target_phase
        observe(RuntimeObservation("workflow", "workflow_stage_started", "开始", {"phase": "risk_hypothesis"}))
        self.record(
            "tool_call.input",
            {
                "agent": {"name": "风险假设主 Agent", "session_id": "s1"},
                "call": 1,
                "value": {"tool_call": {"name": "submit_risk_hypothesis", "input": "{}"}},
            },
        )
        self.record(
            "tool_call.output",
            {
                "agent": {"name": "风险假设主 Agent", "session_id": "s1"},
                "call": 1,
                "status": "success",
                "duration_seconds": 0.05,
                "value": {"state": "success", "content": []},
            },
        )
        observe(RuntimeObservation("business", "workflow_phase_changed", "阶段变化", {"from": "risk_hypothesis", "to": "risk_verification"}))
        return replace(
            self.initial,
            workflow_phase=WorkflowPhase.RISK_VERIFICATION,
            revision=1,
            risk_hypotheses=(
                RiskHypothesisView(
                    "RISK-001",
                    "真实生成的风险描述",
                    HypothesisStatus.PENDING,
                ),
            ),
        )


class _FailingRunner(_FakeRunner):
    def create_task(self, **kwargs: object) -> AssessmentTaskView:
        del kwargs
        self.initial = SQLiteWorkflowStorage(self.settings.state_database).create_task(
            company_code="000036.SZ",
            company_name="华联控股股份有限公司",
            risk_hypotheses=[RiskHypothesisInput("RISK-PERSISTED", "异常前已经持久化的风险")],
        )
        return self.initial

    def run(self, task_id: str, observe: Any, _cancel: Any, *, target_phase: WorkflowPhase | None = None) -> AssessmentTaskView:
        del task_id, target_phase
        observe(RuntimeObservation("workflow", "workflow_stage_started", "开始", {"phase": "risk_hypothesis"}))
        raise RuntimeError("upstream rejected test-only-secret")


class _ProjectedCaseRunner(_FakeRunner):
    def create_task(self, **kwargs: object) -> AssessmentTaskView:
        raise AssertionError(f"阶段案例不应由 runner 创建空任务：{kwargs}")

    def run(self, task_id: str, observe: Any, _cancel: Any, *, target_phase: WorkflowPhase | None = None) -> AssessmentTaskView:
        del observe, _cancel
        self.target_phase = target_phase
        self.initial = SQLiteWorkflowStorage(self.settings.state_database).get_task(task_id)
        return self.initial


class _CompletedReportRunner(_ProjectedCaseRunner):
    def run(self, task_id: str, observe: Any, _cancel: Any, *, target_phase: WorkflowPhase | None = None) -> AssessmentTaskView:
        del _cancel
        self.target_phase = target_phase
        self.initial = SQLiteWorkflowStorage(self.settings.state_database).get_task(task_id)
        observe(RuntimeObservation("workflow", "workflow_stage_started", "开始", {"phase": "report_generation"}))
        observe(
            RuntimeObservation(
                "business",
                "report_completed",
                "报告完成",
                {
                    "report_path": str(self.settings.reports_directory / "report.md"),
                },
            ),
        )
        observe(RuntimeObservation("business", "workflow_phase_changed", "阶段变化", {"from": "report_generation", "to": "completed"}))
        return replace(self.initial, workflow_phase=WorkflowPhase.COMPLETED)


class _EvidenceResultRunner(_ProjectedCaseRunner):
    def run(self, task_id: str, observe: Any, _cancel: Any, *, target_phase: WorkflowPhase | None = None) -> AssessmentTaskView:
        del _cancel
        self.target_phase = target_phase
        storage = SQLiteWorkflowStorage(self.settings.state_database)
        self.initial = storage.get_task(task_id)
        risk = self.initial.risk_points[0]
        observe(RuntimeObservation("workflow", "workflow_stage_started", "开始", {"phase": "evidence_tracing"}))
        storage.commit_risk_point_review(
            task=self.initial,
            submission=RiskPointReviewSubmission(
                risk_point_id=risk.risk_point_id,
                expected_status=RiskPointStatus.PROVISIONALLY_CONFIRMED,
                target_status=RiskPointStatus.ACCEPTED,
                reason="公司材料与历史案例共同支持该风险。",
                actor="test",
                expected_conclusion_version=1,
                historical_cases=(_case("CASE-RESULT"),),
                fact_claim_reviews=(
                    FactClaimReviewDraft(
                        claim_id="CLAIM-001",
                        result=FactClaimReviewResult.SUPPORTED,
                    ),
                ),
            ),
            target_phase=WorkflowPhase.REPORT_GENERATION,
        )
        observe(RuntimeObservation("business", "workflow_phase_changed", "阶段变化", {"from": "evidence_tracing", "to": "report_generation"}))
        return storage.get_task(task_id)


def _citation(source_id: str) -> SourceCitationDraft:
    excerpt = SourceExcerpt(
        identity=SourceIdentity(kind=SourceKind.COMPANY, source_id=source_id),
        title=f"{source_id} 标题",
        quoted_text=f"{source_id} 原文",
        locator=SourceLocator(document_reference=f"{source_id}.pdf", page_numbers=(1,)),
        content_fingerprint=f"fingerprint-{source_id}",
    )
    return SourceCitationDraft.from_selection(
        excerpt.select_quote(),
        claim_id="CLAIM-001",
        purpose=EvidencePurpose.SUPPORT,
    )


def _case(source_id: str) -> HistoricalCaseDraft:
    excerpt = SourceExcerpt(
        identity=SourceIdentity(SourceKind.HISTORICAL_CASE, source_id),
        title=f"{source_id} 标题",
        quoted_text=f"{source_id} 原文",
        locator=SourceLocator(f"{source_id}.pdf", (1,)),
        content_fingerprint=f"fingerprint-{source_id}",
    )
    return HistoricalCaseDraft.from_selection(excerpt.select_quote())


def _accepted_source_task(database: Path) -> AssessmentTaskView:
    storage = SQLiteWorkflowStorage(database)
    task = storage.create_task(
        company_code="000036.SZ",
        company_name="华联控股股份有限公司",
        risk_hypotheses=[RiskHypothesisInput("RISK-001", "源风险描述")],
        benchmark_year=2024,
    )
    with sqlite3.connect(database) as connection:
        connection.execute(
            """
            UPDATE risk_hypotheses
            SET risk_type = ?, reason = ?
            WHERE task_id = ? AND hypothesis_id = ?
            """,
            ("收入确认", "收入变化需要独立核验。", task.task_id, "RISK-001"),
        )
    storage.commit_risk_point_submission(
        task=task,
        submission=RiskPointSubmission(
            hypothesis_id="RISK-001",
            risk_point_id=None,
            target_status=RiskPointStatus.PROVISIONALLY_CONFIRMED,
            risk_type=None,
            actor="test",
            conclusion=VerificationConclusionDraft(
                overview="源风险点概述",
                conclusion="最新验证结论",
                claims=(FactClaimDraft("CLAIM-001", "事实主张"),),
                citations=(_citation("COMPANY-001"),),
            ),
        ),
    )
    task = storage.get_task(task.task_id)
    storage.complete_risk_hypothesis(
        task=task,
        command=RiskHypothesisCompletion("RISK-001", "test"),
    )
    task = storage.get_task(task.task_id)
    storage.advance_risk_verification(task=task, actor="test")
    task = storage.get_task(task.task_id)
    point = task.risk_points[0]
    storage.commit_risk_point_review(
        task=task,
        submission=RiskPointReviewSubmission(
            risk_point_id=point.risk_point_id,
            expected_status=RiskPointStatus.PROVISIONALLY_CONFIRMED,
            target_status=RiskPointStatus.ACCEPTED,
            reason="历史案例支持。",
            actor="test",
            expected_conclusion_version=1,
            historical_cases=(_case("CASE-001"),),
            fact_claim_reviews=(
                FactClaimReviewDraft(
                    claim_id="CLAIM-001",
                    result=FactClaimReviewResult.SUPPORTED,
                ),
            ),
        ),
        target_phase=WorkflowPhase.REPORT_GENERATION,
    )
    storage.save_quantitative_assessment(
        task.task_id,
        QuantitativeAssessmentView(
            report_type="年报",
            probability=0.73,
            threshold=0.5,
            prediction=1,
            top_features=(),
            benchmark_date="2025-04-01",
        ),
    )
    return storage.get_task(task.task_id)


def test_evidence_tracing_projects_source_task_without_writing_source_database(
    tmp_path: Path,
) -> None:
    source_database = tmp_path / "source.sqlite3"
    source = _accepted_source_task(source_database)
    source_bytes = source_database.read_bytes()
    output = StringIO()
    captured: list[_ProjectedCaseRunner] = []

    def factory(settings: ApiSettings, **kwargs: Any) -> _ProjectedCaseRunner:
        runner = _ProjectedCaseRunner(settings, **kwargs)
        captured.append(runner)
        return runner

    result = run_development_cli(
        DevCliOptions(
            stage="evidence-tracing",
            output_dir=tmp_path / "runs",
            source_state_database=source_database,
            task_id=source.task_id,
        ),
        _config(),
        output=output,
        runner_factory=factory,
    )

    assert result == 0
    assert source_database.read_bytes() == source_bytes
    projected = captured[0].initial
    assert projected.task_id != source.task_id
    assert projected.workflow_phase == WorkflowPhase.EVIDENCE_TRACING
    assert projected.revision == 0
    assert projected.risk_points[0].status == RiskPointStatus.PROVISIONALLY_CONFIRMED
    assert projected.risk_points[0].risk_type == "收入确认"
    assert projected.risk_points[0].conclusions[0].conclusion == "最新验证结论"
    assert len(projected.risk_points[0].conclusions[0].citations) == 1
    assert projected.quantitative_assessments == source.quantitative_assessments
    assert captured[0].target_phase == WorkflowPhase.EVIDENCE_TRACING
    assert "源任务：" + source.task_id in output.getvalue()
    summary_path = next((tmp_path / "runs").glob("*/summary.json"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["case"]["source"] == str(source_database)
    assert summary["case"]["source_task_id"] == source.task_id


def test_evidence_tracing_result_prints_only_aggregate_count(
    tmp_path: Path,
) -> None:
    source_database = tmp_path / "source.sqlite3"
    source = _accepted_source_task(source_database)
    output = StringIO()

    result = run_development_cli(
        DevCliOptions(
            stage="evidence-tracing",
            output_dir=tmp_path / "runs",
            source_state_database=source_database,
            task_id=source.task_id,
        ),
        _config(),
        output=output,
        runner_factory=_EvidenceResultRunner,
    )

    assert result == 0
    text = output.getvalue()
    assert "复核 1 个风险点" in text
    assert "理由：公司材料与历史案例共同支持该风险。" not in text
    assert "公司来源引用" not in text


def test_risk_verification_uses_custom_risks_but_keeps_source_company(
    tmp_path: Path,
) -> None:
    source_database = tmp_path / "source.sqlite3"
    source = _accepted_source_task(source_database)
    risks_file = tmp_path / "risks.json"
    risks_file.write_text(
        json.dumps(
            {"risks": [{"hypothesis_id": "CUSTOM-007", "description": "自定义风险"}]},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    captured: list[_ProjectedCaseRunner] = []

    def factory(settings: ApiSettings, **kwargs: Any) -> _ProjectedCaseRunner:
        runner = _ProjectedCaseRunner(settings, **kwargs)
        captured.append(runner)
        return runner

    result = run_development_cli(
        DevCliOptions(
            stage="risk-verification",
            output_dir=tmp_path / "runs",
            source_state_database=source_database,
            task_id=source.task_id,
            risks_file=risks_file,
        ),
        _config(),
        output=StringIO(),
        runner_factory=factory,
    )

    assert result == 0
    projected = captured[0].initial
    assert (projected.company_code, projected.company_name) == (
        source.company_code,
        source.company_name,
    )
    assert projected.workflow_phase == WorkflowPhase.RISK_VERIFICATION
    assert projected.risk_hypotheses[0].hypothesis_id == "CUSTOM-007"
    assert projected.risk_hypotheses[0].description == "自定义风险"
    assert projected.risk_points == ()
    assert projected.quantitative_assessments == ()


def test_risk_verification_keeps_source_hypothesis_context(
    tmp_path: Path,
) -> None:
    source_database = tmp_path / "source.sqlite3"
    source = _accepted_source_task(source_database)
    captured: list[_ProjectedCaseRunner] = []

    def factory(settings: ApiSettings, **kwargs: Any) -> _ProjectedCaseRunner:
        runner = _ProjectedCaseRunner(settings, **kwargs)
        captured.append(runner)
        return runner

    result = run_development_cli(
        DevCliOptions(
            stage="risk-verification",
            output_dir=tmp_path / "runs",
            source_state_database=source_database,
            task_id=source.task_id,
        ),
        _config(),
        output=StringIO(),
        runner_factory=factory,
    )

    assert result == 0
    projected = captured[0].initial
    assert projected.risk_hypotheses[0].risk_type == "收入确认"
    assert projected.risk_hypotheses[0].reason == "收入变化需要独立核验。"


def test_report_generation_projects_all_latest_citations_without_old_outputs(
    tmp_path: Path,
) -> None:
    source_database = tmp_path / "source.sqlite3"
    source = _accepted_source_task(source_database)
    captured: list[_ProjectedCaseRunner] = []

    def factory(settings: ApiSettings, **kwargs: Any) -> _ProjectedCaseRunner:
        runner = _ProjectedCaseRunner(settings, **kwargs)
        captured.append(runner)
        return runner

    result = run_development_cli(
        DevCliOptions(
            stage="report-generation",
            output_dir=tmp_path / "runs",
            source_state_database=source_database,
            task_id=source.task_id,
        ),
        _config(),
        output=StringIO(),
        runner_factory=factory,
    )

    assert result == 0
    projected = captured[0].initial
    assert projected.workflow_phase == WorkflowPhase.REPORT_GENERATION
    assert projected.risk_points[0].status == RiskPointStatus.ACCEPTED
    assert len(projected.risk_points[0].conclusions[0].citations) == 1
    assert len(projected.risk_points[0].conclusions[0].historical_cases) == 1
    assert projected.report_path is None
    assert projected.comprehensive_judgment is None
    assert projected.audit_records[0].actor == "development_cli"
    assert all(record.actor != "test" for record in projected.audit_records)


def test_report_generation_terminal_only_prints_completion_and_on_demand_report(
    tmp_path: Path,
) -> None:
    source_database = tmp_path / "source.sqlite3"
    source = _accepted_source_task(source_database)
    output = StringIO()

    result = run_development_cli(
        DevCliOptions(
            stage="report-generation",
            output_dir=tmp_path / "runs",
            source_state_database=source_database,
            task_id=source.task_id,
        ),
        _config(),
        output=output,
        runner_factory=_CompletedReportRunner,
    )

    assert result == 0
    text = output.getvalue()
    assert "[阶段完成] 报告生成" in text
    assert "[报告] " not in text
    assert "[脚本报告] " not in text
    assert "[阶段结果] 报告生成" not in text
    run_dirs = list((tmp_path / "runs").iterdir())
    assert len(run_dirs) == 1
    assert not (run_dirs[0] / "reports").exists()


def test_default_latest_source_task_failure_does_not_scan_older_tasks(
    tmp_path: Path,
) -> None:
    source_database = tmp_path / "source.sqlite3"
    older = _accepted_source_task(source_database)
    storage = SQLiteWorkflowStorage(source_database)
    latest = storage.create_task(
        company_code="000036.SZ",
        company_name="华联控股股份有限公司",
        risk_hypotheses=[],
    )
    error_output = StringIO()

    result = run_development_cli(
        DevCliOptions(
            stage="evidence-tracing",
            output_dir=tmp_path / "runs",
            source_state_database=source_database,
        ),
        _config(),
        output=StringIO(),
        error_output=error_output,
        runner_factory=_ProjectedCaseRunner,
    )

    assert result == 2
    assert "源任务没有需要证据溯源的风险点" in error_output.getvalue()
    assert latest.task_id != older.task_id


def test_development_cli_creates_isolated_artifacts_and_uses_fixed_company(
    tmp_path: Path,
) -> None:
    output = StringIO()
    captured: list[_FakeRunner] = []

    def factory(settings: ApiSettings, **kwargs: Any) -> _FakeRunner:
        runner = _FakeRunner(settings, **kwargs)
        captured.append(runner)
        return runner

    result = run_development_cli(
        DevCliOptions(stage="risk-hypothesis", output_dir=tmp_path),
        _config(),
        output=output,
        runner_factory=factory,
    )

    assert result == 0
    runner = captured[0]
    assert runner.created == {
        "company_code": "000036.SZ",
        "company_name": "华联控股股份有限公司",
        "risk_hypotheses": [],
        "benchmark_year": None,
    }
    assert runner.target_phase == WorkflowPhase.RISK_HYPOTHESIS
    run_dirs = [path for path in tmp_path.iterdir() if path.is_dir()]
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]
    assert runner.settings.state_database == run_dir / "workflow-state.sqlite3"
    assert runner.settings.reports_directory == run_dir / "reports"
    assert (run_dir / "events.jsonl").is_file()
    assert (run_dir / "summary.json").is_file()
    assert (run_dir / "console.txt").read_text(encoding="utf-8") == output.getvalue()
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "completed"
    assert summary["exit_code"] == 0
    assert summary["case"]["isolated_task_id"] == "TASK-ISOLATED"
    assert summary["initial_state"]["workflow_phase"] == "risk_hypothesis"
    assert summary["final_state"]["workflow_phase"] == "risk_verification"
    assert summary["risk_hypotheses"][0]["hypothesis_id"] == "RISK-001"
    assert summary["tools"]["submit_risk_hypothesis"]["success_count"] == 1
    assert not ({"git", "operating_system", "python", "workspace"} & summary.keys())
    text = output.getvalue()
    assert "模式：单阶段 / 风险假设" in text
    assert "案例：华联控股股份有限公司 000036.SZ" in text
    assert "[阶段结果] 风险假设 → 风险验证" in text
    assert "生成 1 条风险假设" in text
    assert "RISK-001  真实生成的风险描述" not in text
    assert "[运行完成] 风险假设" in text


def test_development_terminal_suppresses_agentscope_internal_logger() -> None:
    agentscope_logger = logging.getLogger("as")
    agentscope_logger.setLevel(logging.WARNING)

    _silence_development_console_logging()

    assert not agentscope_logger.isEnabledFor(logging.CRITICAL)


def test_development_cli_failure_keeps_traceback_only_in_redacted_artifacts(
    tmp_path: Path,
) -> None:
    output = StringIO()
    error_output = StringIO()

    result = run_development_cli(
        DevCliOptions(stage="risk-hypothesis", output_dir=tmp_path),
        _config(),
        output=output,
        error_output=error_output,
        runner_factory=_FailingRunner,
    )

    assert result == 1
    run_dir = next(path for path in tmp_path.iterdir() if path.is_dir())
    raw_events = (run_dir / "events.jsonl").read_text(encoding="utf-8")
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    console_text = (run_dir / "console.txt").read_text(encoding="utf-8")
    assert "traceback" in raw_events
    assert "test-only-secret" not in raw_events
    assert "test-only-secret" not in error_output.getvalue()
    assert "traceback" not in error_output.getvalue().lower()
    assert "[运行失败] 风险假设" in console_text
    assert "traceback" not in console_text.lower()
    assert summary["status"] == "failed"
    assert summary["exit_code"] == 1
    assert summary["final_state"]["workflow_phase"] == "risk_verification"
    assert summary["risk_hypotheses"][0]["hypothesis_id"] == "RISK-PERSISTED"
    failure_event = next(
        json.loads(line)
        for line in raw_events.splitlines()
        if json.loads(line)["type"] == "cli_failed"
    )
    assert summary["error"]["last_successful_event_sequence"] < failure_event["sequence"]


class _SecretResultRunner(_FakeRunner):
    def run(self, task_id: str, observe: Any, _cancel: Any, *, target_phase: WorkflowPhase | None = None) -> AssessmentTaskView:
        result = super().run(task_id, observe, _cancel, target_phase=target_phase)
        return replace(
            result,
            risk_hypotheses=(
                RiskHypothesisView(
                    "RISK-SECRET",
                    "业务文本 test-only-secret 不得泄漏",
                    HypothesisStatus.PENDING,
                ),
            ),
        )


def test_development_terminal_redacts_credentials_in_persisted_stage_results(
    tmp_path: Path,
) -> None:
    output = StringIO()

    result = run_development_cli(
        DevCliOptions(stage="risk-hypothesis", output_dir=tmp_path),
        _config(),
        output=output,
        runner_factory=_SecretResultRunner,
    )

    assert result == 0
    assert "test-only-secret" not in output.getvalue()
    assert "生成 1 条风险假设" in output.getvalue()


def test_parser_exposes_dev_mode_and_rejects_removed_default_flag() -> None:
    parser = _build_argument_parser()
    args = parser.parse_args(
        ["--dev", "--stage", "risk-hypothesis", "--info-db", "info.sqlite3"],
    )
    assert args.dev is True
    assert args.stage == "risk-hypothesis"
    assert args.info_db == Path("info.sqlite3")
    with pytest.raises(SystemExit):
        parser.parse_args(["--default"])


def test_parser_accepts_all_four_development_stage_names() -> None:
    parser = _build_argument_parser()
    for stage in (
        "risk-hypothesis",
        "risk-verification",
        "evidence-tracing",
        "report-generation",
    ):
        assert parser.parse_args(["--dev", "--stage", stage]).stage == stage


def test_development_stage_parameters_follow_stage_specific_contract(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    captured: list[DevCliOptions] = []

    def fake_run(options: DevCliOptions, **_kwargs: object) -> int:
        captured.append(options)
        return 0

    monkeypatch.setattr("xunjianagent.dev.cli.run_development_cli", fake_run)
    assert run_cli(
        [
            "--dev",
            "--stage",
            "risk-verification",
            "--source-state-database",
            str(tmp_path / "source.sqlite3"),
            "--task-id",
            "TASK-SOURCE",
            "--risks-file",
            str(tmp_path / "risks.json"),
        ],
    ) == 0
    assert captured[0].task_id == "TASK-SOURCE"
    assert captured[0].risks_file == tmp_path / "risks.json"

    with pytest.raises(SystemExit):
        run_cli(
            [
                "--dev",
                "--stage",
                "report-generation",
                "--risks-file",
                str(tmp_path / "risks.json"),
            ],
        )


def test_xunjian_dev_configuration_failure_has_isolated_diagnostic_artifacts(
    tmp_path: Path,
) -> None:
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("XUNJIAN_")
    }
    environment["XUNJIAN_SKIP_DOTENV"] = "1"
    completed = subprocess.run(
        [
            *_xunjian_command(),
            "--dev",
            "--stage",
            "risk-hypothesis",
            "--output-dir",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=environment,
        timeout=30,
    )

    assert completed.returncode == 2
    assert "配置错误" in completed.stderr
    run_dirs = [path for path in tmp_path.iterdir() if path.is_dir()]
    assert len(run_dirs) == 1
    assert (run_dirs[0] / "events.jsonl").is_file()
    assert (run_dirs[0] / "workflow-state.sqlite3").is_file()
    summary = json.loads((run_dirs[0] / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "configuration_failed"
    assert summary["exit_code"] == 2
    assert "traceback" in (run_dirs[0] / "events.jsonl").read_text(encoding="utf-8")


def test_removed_cli_entry_and_default_flag_are_not_supported() -> None:
    removed_module = subprocess.run(
        [sys.executable, "-m", "xunjianagent.cli"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
    )
    removed_flag = subprocess.run(
        _xunjian_command("--default"),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
    )

    assert removed_module.returncode != 0
    assert removed_flag.returncode == 2
    assert "unrecognized arguments: --default" in removed_flag.stderr
