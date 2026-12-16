"""按需报告渲染的行为契约测试。"""

from __future__ import annotations

from dataclasses import replace
import json
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from xunjianagent.sources import SourceLocator
from xunjianagent.api.reports import download_report, read_report
from xunjianagent.api.settings import ApiSettings
from xunjianagent.api import create_app
from xunjianagent.workflow import (
    AssessmentTaskView,
    ComprehensiveJudgmentView,
    ComprehensiveJudgmentSubmission,
    ExecutionCondition,
    FactClaimView,
    InquiryLikelihood,
    OverallRiskLevel,
    RiskPointStatus,
    RiskPointView,
    RiskHypothesisPhaseCompletion,
    SourceCitationView,
    VerificationConclusionView,
    WorkflowPhase,
)
from xunjianagent.workflow.executor import AssessmentTaskExecutor
from xunjianagent.workflow.script_report import render_report
from tests.workflow_test_support import quantitative_assessment


def _table_database(path: Path, *, body: str, caption: object, footnote: object) -> Path:
    connection = sqlite3.connect(path)
    connection.executescript(
        """
        CREATE TABLE documents (
            id INTEGER PRIMARY KEY,
            relative_pdf TEXT NOT NULL UNIQUE,
            title TEXT,
            code TEXT NOT NULL,
            year INTEGER NOT NULL,
            page_count INTEGER NOT NULL,
            chunk_count INTEGER NOT NULL,
            item_count INTEGER NOT NULL
        );
        CREATE TABLE text_items (
            document_id INTEGER NOT NULL,
            item_index INTEGER NOT NULL,
            page_idx INTEGER,
            text TEXT,
            text_level INTEGER,
            heading_level INTEGER,
            PRIMARY KEY (document_id, item_index)
        );
        CREATE TABLE table_items (
            document_id INTEGER NOT NULL,
            item_index INTEGER NOT NULL,
            page_idx INTEGER,
            img_path TEXT,
            table_caption TEXT,
            table_footnote TEXT,
            table_body TEXT,
            PRIMARY KEY (document_id, item_index)
        );
        """
    )
    connection.execute(
        """
        INSERT INTO documents (
            relative_pdf, title, code, year, page_count, chunk_count, item_count
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        ("000001.SZ/2024/annual_report/doc.pdf", "测试年报", "000001.SZ", 2024, 10, 1, 1),
    )
    connection.execute(
        """
        INSERT INTO table_items (
            document_id, item_index, page_idx, img_path, table_caption,
            table_footnote, table_body
        ) VALUES (1, 7, 2, NULL, ?, ?, ?)
        """,
        (json.dumps(caption, ensure_ascii=False), json.dumps(footnote, ensure_ascii=False), body),
    )
    connection.commit()
    connection.close()
    return path


def _task(source_id: str, quote: str = "持久化引用文本") -> AssessmentTaskView:
    citation = SourceCitationView(
        claim_id="CLAIM-1",
        source_id=source_id,
        purpose="support",
        title="测试年报",
        locator=SourceLocator("doc.pdf", (3,), section="经营分析"),
        quote=quote,
        content_fingerprint="sha256:test",
    )
    conclusion = VerificationConclusionView(
        version=1,
        overview="测试风险点",
        conclusion="结论成立。",
        claims=(FactClaimView("CLAIM-1", "测试事实主张"),),
        citations=(citation,),
    )
    risk = RiskPointView(
        risk_point_id="RISK-1",
        hypothesis_id=None,
        status=RiskPointStatus.ACCEPTED,
        risk_type="财务风险",
        conclusions=(conclusion,),
    )
    return AssessmentTaskView(
        task_id="TASK-1",
        company_code="000001.SZ",
        company_name="测试公司",
        workflow_phase=WorkflowPhase.COMPLETED,
        execution_condition=ExecutionCondition.READY,
        revision=1,
        archived_at=None,
        risk_hypotheses=(),
        risk_points=(risk,),
        audit_records=(),
        report_path=None,
        comprehensive_judgment=ComprehensiveJudgmentView(
            inquiry_likelihood=InquiryLikelihood.MEDIUM,
            overall_risk_level=OverallRiskLevel.MEDIUM,
            reasoning="综合判断。",
            core_risk_point_ids=("RISK-1",),
            quantitative_consistency="定性判断。",
        ),
    )


def test_renderer_outputs_complete_sanitized_table_with_caption_and_footnote(
    tmp_path: Path,
) -> None:
    body = (
        '<table class="unsafe"><thead><tr><th>列一</th><th colspan="2">列二</th></tr>'
        '</thead><tbody><tr><td rowspan="2">甲</td><td>乙</td><td>丙</td></tr>'
        '<tr><td>丁</td><td><img src="https://evil.invalid/x" onerror="alert(1)">戊</td></tr>'
        '<tr><td><script>alert(1)</script>己</td><td style="color:red">庚</td><td>辛</td></tr>'
        '<tr><td>壬</td><td>癸</td><td>子</td></tr>'
        '<tr><td>丑</td><td>寅</td><td>卯</td></tr>'
        '<tr><td>辰</td><td>巳</td><td>午</td></tr></tbody></table>'
    )
    db = _table_database(
        tmp_path / "mineru.sqlite3",
        body=body,
        caption=["表格标题"],
        footnote=["脚注说明"],
    )

    html = render_report(
        _task("company:000001.SZ:2024:annual_report:doc:item:7:table"),
        company_info_db=db,
    )

    assert "表格标题" in html
    assert "<th>列一</th>" in html
    assert 'colspan="2"' in html
    assert 'rowspan="2"' in html
    assert "脚注说明" in html
    assert "<img" not in html
    assert "<script" not in html
    assert "onerror" not in html
    assert "style=" not in html
    assert "展开表格" in html
    assert "收起表格" in html
    assert "⌄" not in html
    assert 'class="source-table-chevron source-table-chevron-down"' in html
    assert 'class="source-table-chevron source-table-chevron-up"' in html
    assert ".source-table-details > summary::marker { content: \"\"; }" in html
    assert ".source-table-compact tbody:last-of-type > tr:last-child > * {" in html
    assert "mask-image: linear-gradient(to bottom, #000 0%, transparent 100%);" in html
    assert ".historical-case summary::after" not in html
    assert ".claim summary::after" not in html
    assert "margin-top: -54px" not in html
    assert 'content="2026-08-30-table-v2"' in html
    assert ".source-table-details[open] {" in html
    assert "flex-direction: column;" in html
    assert ".source-table-details[open] > summary {\n  order: 2;" in html


def test_renderer_degrades_unresolvable_table_to_persisted_plain_text(
    tmp_path: Path,
) -> None:
    html = render_report(
        _task(
            "company:000001.SZ:2024:annual_report:missing:item:7:table",
            quote="表格读取失败时保留的纯文本",
        ),
        company_info_db=tmp_path / "missing.sqlite3",
    )

    assert "表格读取失败时保留的纯文本" in html
    assert '<div class="source-table' not in html


def test_renderer_degrades_table_render_exception_to_persisted_plain_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    body = "<table><tbody><tr><td>表格内容</td></tr></tbody></table>"
    db = _table_database(
        tmp_path / "mineru.sqlite3",
        body=body,
        caption=["表格标题"],
        footnote=["脚注说明"],
    )
    import xunjianagent.workflow.script_report as script_report

    def raise_render_error(_source: object) -> str:
        raise RecursionError("模拟异常 HTML 清理")

    monkeypatch.setattr(script_report, "_table_citation_block", raise_render_error)
    html = script_report.render_report(
        _task(
            "company:000001.SZ:2024:annual_report:doc:item:7:table",
            quote="表格渲染异常时保留的纯文本",
        ),
        company_info_db=db,
    )

    assert "表格渲染异常时保留的纯文本" in html
    assert '<div class="source-table' not in html


class _CloseHypothesisPhase:
    def run(self, task: AssessmentTaskView, submit: object) -> None:
        del task
        submit(RiskHypothesisPhaseCompletion("test"))  # type: ignore[operator]


class _SubmitJudgment:
    def run(self, task: AssessmentTaskView, submit: object) -> None:
        submit(  # type: ignore[operator]
            ComprehensiveJudgmentSubmission(
                reasoning="综合判断。",
                core_risk_point_ids=(),
                quantitative_consistency="量化评估与定性研判一致。",
                actor="test",
            ),
        )


def test_workflow_completion_does_not_create_report_file(tmp_path: Path) -> None:
    reports_directory = tmp_path / "reports"
    executor = AssessmentTaskExecutor(
        state_database=tmp_path / "workflow.sqlite3",
        reports_directory=reports_directory,
        risk_hypothesis_runner=_CloseHypothesisPhase(),
        report_generation_runner=_SubmitJudgment(),
    )
    task = executor.create_task(
        company_code="000001.SZ",
        company_name="测试公司",
        risk_hypotheses=[],
        benchmark_year=2024,
    )
    executor._storage.save_quantitative_assessment(  # type: ignore[attr-defined]
        task.task_id,
        quantitative_assessment(),
    )

    completed = executor.run_to_completion(task.task_id)

    assert completed.workflow_phase is WorkflowPhase.COMPLETED
    assert completed.comprehensive_judgment is not None
    assert completed.report_path is None
    assert not reports_directory.exists()


def test_download_renders_and_atomically_caches_report_with_code_filename(
    tmp_path: Path,
) -> None:
    settings = ApiSettings(
        host="127.0.0.1",
        port=8000,
        state_database=tmp_path / "workflow.sqlite3",
        reports_directory=tmp_path / "reports",
        cors_origins=(),
    )

    viewed = read_report(_task("legacy:source"), settings)
    assert viewed.content_bytes.startswith(b"<!doctype html>")
    assert not settings.reports_directory.exists()

    downloaded = download_report(_task("legacy:source"), settings)
    assert downloaded.filename == "000001.SZ.html"
    assert downloaded.content_bytes == viewed.content_bytes
    assert (settings.reports_directory / "TASK-1.html").is_file()


def test_download_promotes_valid_legacy_cache_to_canonical_task_cache(
    tmp_path: Path,
) -> None:
    reports_directory = tmp_path / "reports"
    reports_directory.mkdir()
    legacy_path = reports_directory / "historical.html"
    task = replace(
        _task("legacy:source"),
        report_path=str(legacy_path),
    )
    legacy_path.write_text(render_report(task), encoding="utf-8")
    settings = ApiSettings(
        host="127.0.0.1",
        port=8000,
        state_database=tmp_path / "workflow.sqlite3",
        reports_directory=reports_directory,
        cors_origins=(),
    )

    downloaded = download_report(task, settings)

    canonical_path = reports_directory / "TASK-1.html"
    assert downloaded.content_bytes == legacy_path.read_bytes()
    assert canonical_path.is_file()
    assert canonical_path.read_bytes() == legacy_path.read_bytes()


def test_invalid_cache_is_ignored_and_download_failure_does_not_fail_response(
    tmp_path: Path,
) -> None:
    reports_directory = tmp_path / "reports"
    reports_directory.mkdir()
    cache = reports_directory / "TASK-1.html"
    cache.write_text("<!doctype html><p>旧版</p>", encoding="utf-8")
    settings = ApiSettings(
        host="127.0.0.1",
        port=8000,
        state_database=tmp_path / "workflow.sqlite3",
        reports_directory=reports_directory,
        cors_origins=(),
    )

    fresh = read_report(_task("legacy:source"), settings)
    assert "旧版" not in fresh.content

    blocked_directory = tmp_path / "reports-file"
    blocked_directory.write_text("not a directory", encoding="utf-8")
    blocked_settings = ApiSettings(
        host="127.0.0.1",
        port=8000,
        state_database=tmp_path / "workflow-2.sqlite3",
        reports_directory=blocked_directory,
        cors_origins=(),
    )
    downloaded = download_report(_task("legacy:source"), blocked_settings)
    assert downloaded.content_bytes.startswith(b"<!doctype html>")


def test_previous_table_renderer_cache_is_invalidated(tmp_path: Path) -> None:
    reports_directory = tmp_path / "reports"
    reports_directory.mkdir()
    cache = reports_directory / "TASK-1.html"
    cache.write_text(
        """<!doctype html>
        <html><head><meta name="xunjian-report-version"
        content="2026-08-30-table-v1"></head>
        <body><span class="source-table-chevron">⌄</span>展开表格</body></html>
        """,
        encoding="utf-8",
    )
    settings = ApiSettings(
        host="127.0.0.1",
        port=8000,
        state_database=tmp_path / "workflow.sqlite3",
        reports_directory=reports_directory,
        cors_origins=(),
    )

    fresh = read_report(_task("legacy:source"), settings)

    assert "⌄" not in fresh.content
    assert 'content="2026-08-30-table-v2"' in fresh.content


def test_report_http_endpoints_render_without_path_and_download_to_cache(
    tmp_path: Path,
) -> None:
    settings = ApiSettings(
        host="127.0.0.1",
        port=8000,
        state_database=tmp_path / "workflow.sqlite3",
        reports_directory=tmp_path / "reports",
        cors_origins=(),
        auth_database=tmp_path / "auth.sqlite3",
        evolution_database=tmp_path / "evolution.sqlite3",
        evolution_daily_summary=False,
    )
    executor = AssessmentTaskExecutor(
        state_database=settings.state_database,
        reports_directory=settings.reports_directory,
        risk_hypothesis_runner=_CloseHypothesisPhase(),
        report_generation_runner=_SubmitJudgment(),
    )
    task = executor.create_task(
        company_code="000001.SZ",
        company_name="测试公司",
        risk_hypotheses=[],
        benchmark_year=2024,
    )
    executor._storage.save_quantitative_assessment(  # type: ignore[attr-defined]
        task.task_id,
        quantitative_assessment(),
    )
    executor.run_to_completion(task.task_id)

    with TestClient(create_app(settings=settings, task_executor=executor)) as client:
        login = client.post(
            "/api/auth/login",
            json={"username": "admin", "password": settings.auth_initial_password},
        )
        assert login.status_code == 200, login.text
        client.headers.update({"Authorization": f"Bearer {login.json()['token']}"})
        detail = client.get(f"/api/assessment-tasks/{task.task_id}")
        viewed = client.get(f"/api/assessment-tasks/{task.task_id}/report")
        downloaded = client.get(
            f"/api/assessment-tasks/{task.task_id}/report/download",
        )

    assert detail.json()["report_available"] is True
    assert viewed.status_code == 200
    assert downloaded.status_code == 200
    assert viewed.content == downloaded.content
    assert 'filename="000001.SZ.html"' in downloaded.headers["content-disposition"]
    assert (settings.reports_directory / f"{task.task_id}.html").is_file()
