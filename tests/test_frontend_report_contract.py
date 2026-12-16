"""报告页与后端 HTML 交付契约的轻量静态回归测试。"""

from pathlib import Path


FRONTEND = Path(__file__).parents[1] / "front" / "src"


def _source(relative_path: str) -> str:
    return (FRONTEND / relative_path).read_text(encoding="utf-8")


def test_report_page_uses_sandboxed_iframe_and_refreshes_document() -> None:
    page = _source("pages/assessment/AssessmentReportPage.tsx")

    assert "<iframe" in page
    assert 'sandbox=""' in page
    assert "key={reportKey}" in page
    assert "setReportKey((current) => current + 1)" in page


def test_report_loading_and_download_filename_follow_backend_contract() -> None:
    api = _source("api/assessmentTasks.ts")
    hook = _source("hooks/useAssessmentReport.ts")

    assert "client.stream(taskPath(taskId, '/report')" in api
    assert "response.headers.get('Content-Disposition')" in api
    assert "anchor.download = filename" in hook
    assert "company_name}-监管问询前瞻研判报告" not in hook


def test_report_preview_is_loaded_through_authenticated_client() -> None:
    page = _source("pages/assessment/AssessmentReportPage.tsx")
    api = _source("api/assessmentTasks.ts")
    hook = _source("hooks/useAssessmentReport.ts")

    assert "client.stream(taskPath(taskId, '/report')" in api
    assert "assessmentTasksApi.loadReport(taskId)" in hook
    assert "URL.createObjectURL(blob)" in hook
    assert "URL.revokeObjectURL" in hook
    assert "src={reportUrl}" in page
    assert "src={assessmentTasksApi.reportUrl(taskId)}" not in page
