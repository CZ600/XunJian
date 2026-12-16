"""综合研判提交、投影与兼容性契约。"""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sqlite3

import pytest

from xunjianagent.report_generation.judgment_prompts import workflow_message
from xunjianagent.workflow import (
    ComprehensiveJudgmentSubmission,
    RiskPointStatus,
    WorkflowStateError,
)
from xunjianagent.workflow.script_report import _render_script_report
from xunjianagent.workflow.storage import SQLiteWorkflowStorage
from tests.test_report_generation_stage_contract import (
    _AcceptRisk,
    _ConfirmRisk,
    _SubmitJudgment,
)
from tests.workflow_test_support import quantitative_assessment
from xunjianagent.workflow import AssessmentTaskExecutor, RiskHypothesisInput


def _report_entry(tmp_path: Path) -> tuple[AssessmentTaskExecutor, object]:
    executor = AssessmentTaskExecutor(
        state_database=tmp_path / "workflow.sqlite3",
        reports_directory=tmp_path / "reports",
        risk_verification_runner=_ConfirmRisk(),
        evidence_tracing_runner=_AcceptRisk(),
        report_generation_runner=_SubmitJudgment(),
    )
    created = executor.create_task(
        company_code="000001.SZ",
        company_name="测试公司",
        risk_hypotheses=[RiskHypothesisInput("RISK-1", "收入确认依据不足")],
        benchmark_report_type="年报",
        benchmark_year=2024,
    )
    SQLiteWorkflowStorage(tmp_path / "workflow.sqlite3").save_quantitative_assessment(
        created.task_id,
        quantitative_assessment(),
    )
    executor.run_next(created.task_id)
    return executor, executor.run_next(created.task_id)


def test_agent_input_exposes_only_risk_identity_needed_for_submission(
    tmp_path: Path,
) -> None:
    _, task = _report_entry(tmp_path)
    payload = json.loads(workflow_message(task).get_text_content())

    assert payload["risks"][0]["risk_point_id"] == task.risk_points[0].risk_point_id
    serialized = json.dumps(payload, ensure_ascii=False)
    assert task.task_id not in serialized
    assert "CLAIM-1" not in serialized
    assert "source_id" not in serialized
    assert "content_fingerprint" not in serialized


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"reasoning": "  "}, "研判理由不能为空"),
        ({"quantitative_consistency": ""}, "定量印证分析不能为空"),
        ({"core_risk_point_ids": ("RISK-1", "RISK-1")}, "不能重复"),
        ({"core_risk_point_ids": ("RISK-NOT-EXISTS",)}, "已采信"),
    ],
)
def test_controlled_submission_rejects_invalid_complete_judgment(
    tmp_path: Path,
    changes: dict[str, object],
    message: str,
) -> None:
    executor, task = _report_entry(tmp_path)
    initial_revision = task.revision
    initial_audit_count = len(task.audit_records)
    submission = ComprehensiveJudgmentSubmission(
        reasoning="风险影响有限。",
        core_risk_point_ids=(),
        quantitative_consistency="量化评估与定性研判一致。",
        actor="test_report_agent",
    )

    with pytest.raises(WorkflowStateError, match=message):
        executor._storage.commit_comprehensive_judgment(  # noqa: SLF001
            task=task,
            submission=replace(submission, **changes),
        )

    unchanged = executor.get_task(task.task_id)
    assert unchanged.comprehensive_judgment is None
    assert unchanged.revision == initial_revision
    assert len(unchanged.audit_records) == initial_audit_count


def test_submission_rejects_stale_revision_and_duplicate_result(
    tmp_path: Path,
) -> None:
    executor, task = _report_entry(tmp_path)
    submission = ComprehensiveJudgmentSubmission(
        reasoning="风险影响有限。",
        core_risk_point_ids=(task.risk_points[0].risk_point_id,),
        quantitative_consistency="量化评估与定性研判一致。",
        actor="test_report_agent",
    )

    with pytest.raises(WorkflowStateError, match="业务状态已变化"):
        executor._storage.commit_comprehensive_judgment(  # noqa: SLF001
            task=replace(task, revision=task.revision - 1),
            submission=submission,
        )
    executor._storage.commit_comprehensive_judgment(  # noqa: SLF001
        task=task,
        submission=submission,
    )
    submitted = executor.get_task(task.task_id)

    with pytest.raises(WorkflowStateError, match="已经成功提交"):
        executor._storage.commit_comprehensive_judgment(  # noqa: SLF001
            task=replace(task, revision=submitted.revision),
            submission=submission,
        )

    unchanged = executor.get_task(task.task_id)
    assert unchanged.revision == submitted.revision
    assert len(unchanged.audit_records) == len(submitted.audit_records)


def test_submission_rejects_discarded_risk_as_core_risk(tmp_path: Path) -> None:
    executor, task = _report_entry(tmp_path)
    discarded_task = replace(
        task,
        risk_points=(
            replace(task.risk_points[0], status=RiskPointStatus.DISCARDED),
        ),
    )

    with pytest.raises(WorkflowStateError, match="已采信"):
        executor._storage.commit_comprehensive_judgment(  # noqa: SLF001
            task=discarded_task,
            submission=ComprehensiveJudgmentSubmission(
                reasoning="已丢弃风险不能成为核心风险。",
                core_risk_point_ids=(task.risk_points[0].risk_point_id,),
                quantitative_consistency="量化评估与定性研判一致。",
                actor="test_report_agent",
            ),
        )

    unchanged = executor.get_task(task.task_id)
    assert unchanged.comprehensive_judgment is None
    assert unchanged.revision == task.revision


def test_submission_transaction_rolls_back_when_core_relation_write_fails(
    tmp_path: Path,
) -> None:
    executor, task = _report_entry(tmp_path)
    database = tmp_path / "workflow.sqlite3"
    with sqlite3.connect(database) as connection:
        connection.execute(
            """
            CREATE TRIGGER fail_core_relation
            BEFORE INSERT ON comprehensive_judgment_core_risks
            BEGIN
                SELECT RAISE(ABORT, 'forced core relation failure');
            END
            """,
        )
    initial_audit_count = len(task.audit_records)

    with pytest.raises(sqlite3.IntegrityError, match="forced core relation"):
        executor._storage.commit_comprehensive_judgment(  # noqa: SLF001
            task=task,
            submission=ComprehensiveJudgmentSubmission(
                reasoning="验证事务回滚。",
                core_risk_point_ids=(task.risk_points[0].risk_point_id,),
                quantitative_consistency="量化评估与定性研判一致。",
                actor="test_report_agent",
            ),
        )

    unchanged = executor.get_task(task.task_id)
    assert unchanged.comprehensive_judgment is None
    assert unchanged.revision == task.revision
    assert len(unchanged.audit_records) == initial_audit_count
    with sqlite3.connect(database) as connection:
        judgment_count = connection.execute(
            "SELECT COUNT(*) FROM comprehensive_judgments WHERE task_id = ?",
            (task.task_id,),
        ).fetchone()[0]
        relation_count = connection.execute(
            """
            SELECT COUNT(*) FROM comprehensive_judgment_core_risks
            WHERE task_id = ?
            """,
            (task.task_id,),
        ).fetchone()[0]
    assert (judgment_count, relation_count) == (0, 0)


def test_empty_core_risks_are_valid_and_render_as_none(tmp_path: Path) -> None:
    executor, task = _report_entry(tmp_path)
    executor._storage.commit_comprehensive_judgment(  # noqa: SLF001
        task=task,
        submission=ComprehensiveJudgmentSubmission(
            reasoning="风险事实成立但整体影响不大。",
            core_risk_point_ids=(),
            quantitative_consistency="量化评估与定性研判一致。",
            actor="test_report_agent",
        ),
    )
    submitted = executor.get_task(task.task_id)

    html = _render_script_report(submitted)
    assert "<summary>核心风险</summary>" in html
    assert '<div class="judgment-detail-content"><p>无</p></div>' in html


def test_legacy_judgment_schema_reports_incompatible_without_modifying_file(
    tmp_path: Path,
) -> None:
    database = tmp_path / "legacy.sqlite3"
    with sqlite3.connect(database) as connection:
        connection.execute(
            """
            CREATE TABLE comprehensive_judgments (
                task_id TEXT PRIMARY KEY,
                conclusion TEXT NOT NULL,
                key_risk_summary TEXT NOT NULL
            )
            """,
        )
    before = database.read_bytes()

    with pytest.raises(WorkflowStateError, match="状态库版本不兼容"):
        SQLiteWorkflowStorage(database)

    assert database.read_bytes() == before
