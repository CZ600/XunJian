from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
import sqlite3
from threading import Event, Thread
from time import sleep
from typing import cast

import pytest
from fastapi.testclient import TestClient

from xunjianagent.api import ApiSettings, create_app
from xunjianagent.api.execution import (
    ExecutionUnavailableError,
    LiveAssessmentRunner,
)
from xunjianagent.api.events import TaskEventBroker, encode_sse
from xunjianagent.api.trace_event_log import (
    TraceEventLogSink,
    max_persisted_sequence,
)
from xunjianagent.api.run_manager import (
    RunManager,
    TaskAlreadyRunningError,
)
from xunjianagent.api.settings import ApiConfigurationError
from xunjianagent.workflow import (
    AgentRetryExhausted,
    AssessmentTaskExecutor,
    AssessmentTaskView,
    ComprehensiveJudgmentSubmission,
    FactClaimDraft,
    HypothesisSubmission,
    HypothesisStatus,
    ReportOutcome,
    RiskHypothesisCommand,
    RiskHypothesisCompletion,
    RiskHypothesisDiscard,
    RiskHypothesisPhaseCompletion,
    RiskHypothesisInput,
    RiskPointStatus,
    RiskPointReviewSubmission,
    RiskPointSubmission,
    RiskPointView,
    StageOutcome,
    VerificationConclusionDraft,
    RiskVerificationCompletion,
    WorkflowPhase,
)
from xunjianagent.runtime_observation import RuntimeObservation
from xunjianagent.risk_verification.prompts import workflow_message
from xunjianagent.sources import SourceExcerpt, SourceIdentity, SourceKind, SourceLocator
from xunjianagent.workflow import (
    EvidencePurpose,
    FactClaimReviewDraft,
    FactClaimReviewResult,
    HistoricalCaseDraft,
    SourceCitationDraft,
)
from tests.workflow_test_support import quantitative_assessment


def _selected_material(kind: SourceKind, source_id: str):
    return SourceExcerpt(
        identity=SourceIdentity(kind, source_id),
        title="测试材料",
        quoted_text="测试材料原文",
        locator=SourceLocator("test.pdf", (1,)),
        content_fingerprint="source",
    ).select_quote()


def _source_citation(claim_id: str) -> SourceCitationDraft:
    return SourceCitationDraft.from_selection(
        _selected_material(SourceKind.COMPANY, f"SOURCE-{claim_id}"),
        claim_id=claim_id,
        purpose=EvidencePurpose.SUPPORT,
    )


def _historical_case() -> HistoricalCaseDraft:
    return HistoricalCaseDraft.from_selection(
        _selected_material(SourceKind.HISTORICAL_CASE, "CASE-1"),
    )


def _ensure_quantitative_assessment(
    executor: AssessmentTaskExecutor,
    task_id: str,
) -> None:
    task = executor.get_task(task_id)
    if task.benchmark_year is None or task.quantitative_assessments:
        return
    executor._storage.save_quantitative_assessment(  # type: ignore[attr-defined]
        task_id,
        quantitative_assessment(
            benchmark_date=f"{task.benchmark_year}-12-31",
        ),
    )


def _settings(tmp_path: Path) -> ApiSettings:
    return ApiSettings(
        host="127.0.0.1",
        port=8000,
        state_database=tmp_path / "workflow.sqlite3",
        reports_directory=tmp_path / "reports",
        cors_origins=("http://localhost:5173",),
        auth_database=tmp_path / "auth.sqlite3",
    )


def _write_info_db(
    path: Path,
    rows: list[tuple[str, str, int]] | None = None,
) -> Path:
    """构建最小 MinerU 全文库夹具：默认含 000038.SZ 的 2024 年报。"""
    import sqlite3

    if rows is None:
        rows = [("000038.SZ/2024/annual_report/cn_38.pdf", "000038.SZ", 2024)]
    connection = sqlite3.connect(path)
    connection.executescript(
        """
        CREATE TABLE documents (
            id INTEGER PRIMARY KEY, relative_pdf TEXT NOT NULL UNIQUE,
            title TEXT, code TEXT NOT NULL, year INTEGER NOT NULL,
            page_count INTEGER NOT NULL, chunk_count INTEGER NOT NULL,
            item_count INTEGER NOT NULL
        );
        CREATE TABLE text_items (
            document_id INTEGER NOT NULL, item_index INTEGER NOT NULL,
            page_idx INTEGER, text TEXT, text_level INTEGER,
            heading_level INTEGER,
            PRIMARY KEY (document_id, item_index)
        );
        CREATE TABLE table_items (
            document_id INTEGER NOT NULL, item_index INTEGER NOT NULL,
            page_idx INTEGER, img_path TEXT, table_caption TEXT,
            table_footnote TEXT, table_body TEXT,
            PRIMARY KEY (document_id, item_index)
        );
        """
    )
    for relative_pdf, code, year in rows:
        connection.execute(
            "INSERT INTO documents (relative_pdf, title, code, year,"
            " page_count, chunk_count, item_count) VALUES (?, '', ?, ?, 1, 1, 0)",
            (relative_pdf, code, year),
        )
    connection.commit()
    connection.close()
    return path


def _auth_client(
    settings: ApiSettings | None = None,
    **app_kwargs: object,
) -> TestClient:
    """创建应用并以内置账号 admin 登录，客户端默认携带 Bearer 令牌。"""

    client = TestClient(create_app(settings=settings, **app_kwargs))
    password = (
        settings.auth_initial_password
        if settings is not None
        else "Xunjian@2026"
    )
    login = client.post(
        "/api/auth/login",
        json={"username": "admin", "password": password},
    )
    assert login.status_code == 200, login.text
    client.headers.update(
        {"Authorization": f"Bearer {login.json()['token']}"},
    )
    return client


def _task_payload(
    *,
    company_code: str = "000038.SZ",
    company_name: str = "深圳大通实业股份有限公司",
) -> dict[str, object]:
    return {
        "company_code": company_code,
        "company_name": company_name,
        "benchmark_report_type": "年报",
        "benchmark_year": 2024,
        "risk_hypotheses": [
            {
                "hypothesis_id": "HYP-CASHFLOW-001",
                "description": "经营现金流与应收账款变动可能不匹配。",
            },
            {
                "hypothesis_id": "HYP-GOODWILL-002",
                "description": "商誉减值测试依据可能披露不足。",
            },
        ],
    }


def _task_summary(full: dict[str, object]) -> dict[str, object]:
    """从完整任务详情提取列表页所需的概要字段。"""

    return {
        "task_id": full["task_id"],
        "company_code": full["company_code"],
        "company_name": full["company_name"],
        "workflow_phase": full["workflow_phase"],
        "execution_condition": full["execution_condition"],
        "revision": full["revision"],
        "archived_at": full["archived_at"],
        "risk_points": [
            {
                "risk_point_id": risk["risk_point_id"],
                "risk_type": risk["risk_type"],
                "status": risk["status"],
            }
            for risk in full["risk_points"]
        ],
        "report_available": full["report_available"],
        "benchmark_report_type": full["benchmark_report_type"],
        "benchmark_year": full["benchmark_year"],
    }


def test_health_endpoint_starts_without_model_credentials(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for variable in (
        "XUNJIAN_OPENAI_BASE_URL",
        "XUNJIAN_OPENAI_API_KEY",
        "XUNJIAN_MODEL_NAME",
    ):
        monkeypatch.delenv(variable, raising=False)

    with _auth_client(_settings(tmp_path)) as client:
        response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "service": "xunjian-agent-api",
        "version": "0.1.0",
        "model_configured": False,
    }
    assert (tmp_path / "workflow.sqlite3").is_file()


def test_cors_allows_configured_react_origin(tmp_path: Path) -> None:
    with _auth_client(_settings(tmp_path)) as client:
        response = client.options(
            "/api/health",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "GET",
            },
        )

    assert response.status_code == 200
    assert (
        response.headers["access-control-allow-origin"]
        == "http://localhost:5173"
    )


def test_api_settings_resolve_relative_paths_from_project_root() -> None:
    settings = ApiSettings.from_env(
        {
            "XUNJIAN_API_STATE_DATABASE": "var/api-test.sqlite3",
            "XUNJIAN_API_REPORTS_DIRECTORY": "reports/api-test",
        },
    )

    project_root = Path(__file__).resolve().parents[1]
    assert settings.state_database == (
        project_root / "var" / "api-test.sqlite3"
    ).resolve()
    assert settings.reports_directory == (
        project_root / "reports" / "api-test"
    ).resolve()


@pytest.mark.parametrize("port", ["0", "65536", "not-a-number"])
def test_api_settings_reject_invalid_port(port: str) -> None:
    with pytest.raises(ApiConfigurationError, match="XUNJIAN_API_PORT"):
        ApiSettings.from_env({"XUNJIAN_API_PORT": port})


def test_live_assessment_runner_configures_lgbm_for_risk_verification(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_dir = tmp_path / "LightGBM"
    feature_csv = model_dir / "data" / "train_samples_v6_clean.csv"
    toc_index_tool = object()
    captured: dict[str, dict[str, object]] = {}

    for name, value in {
        "XUNJIAN_OPENAI_BASE_URL": "https://model.example/v1",
        "XUNJIAN_OPENAI_API_KEY": "test-only-secret",
        "XUNJIAN_MODEL_NAME": "test-model",
        "XUNJIAN_LGBM_MODEL_DIR": str(model_dir),
        "XUNJIAN_LGBM_FEATURE_CSV": str(feature_csv),
    }.items():
        monkeypatch.setenv(name, value)

    class _FakeCaseLibraryTool:
        def __init__(self, path: Path) -> None:
            captured["case_library"] = {"path": path}

    class _FakeRiskHypothesisAgent:
        def __init__(self, **kwargs: object) -> None:
            captured["hypothesis_agent"] = kwargs

    class _FakeRiskVerificationAgent:
        def __init__(self, **kwargs: object) -> None:
            captured["risk_agent"] = kwargs

    class _FakeEvidenceTracingAgent:
        def __init__(self, **kwargs: object) -> None:
            captured["evidence_agent"] = kwargs

    class _FakeReportGenerationAgent:
        def __init__(self, **kwargs: object) -> None:
            captured["report_agent"] = kwargs

    monkeypatch.setattr(
        "xunjianagent.sources.CaseLibraryTool",
        _FakeCaseLibraryTool,
    )
    monkeypatch.setattr(
        "xunjianagent.risk_hypothesis.LiveRiskHypothesisAgent",
        _FakeRiskHypothesisAgent,
    )
    monkeypatch.setattr(
        "xunjianagent.risk_verification.LiveRiskVerificationAgent",
        _FakeRiskVerificationAgent,
    )
    monkeypatch.setattr(
        "xunjianagent.evidence_tracing.LiveEvidenceTracingAgent",
        _FakeEvidenceTracingAgent,
    )
    monkeypatch.setattr(
        "xunjianagent.report_generation.LiveReportGenerationAgent",
        _FakeReportGenerationAgent,
    )

    LiveAssessmentRunner(_settings(tmp_path))._build_executor(
        toc_index_tool=toc_index_tool,
    )

    assert captured["hypothesis_agent"]["toc_index_tool"] is toc_index_tool
    assert captured["hypothesis_agent"]["lgbm_model_dir"] == model_dir
    assert captured["risk_agent"]["lgbm_model_dir"] == model_dir
    assert captured["risk_agent"]["lgbm_feature_csv_path"] == feature_csv
    assert captured["risk_agent"]["toc_index_tool"] is toc_index_tool
    assert callable(
        captured["risk_agent"]["save_quantitative_assessment"],
    )
    assert "company_information" not in captured["risk_agent"]
    assert "lgbm_model_dir" not in captured["evidence_agent"]
    assert "lgbm_feature_csv_path" not in captured["evidence_agent"]
    assert "lgbm_model_dir" not in captured["report_agent"]
    assert "lgbm_feature_csv_path" not in captured["report_agent"]


def test_runner_phase_boundary_uses_company_information_and_emits_events(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """从验证阶段续跑时仍按任务公司加载同一套公司信息库。"""

    for name, value in {
        "XUNJIAN_OPENAI_BASE_URL": "https://model.example/v1",
        "XUNJIAN_OPENAI_API_KEY": "test-only-secret",
        "XUNJIAN_MODEL_NAME": "test-model",
    }.items():
        monkeypatch.setenv(name, value)

    toc_dir = tmp_path / "toc"
    toc_dir.mkdir()
    info_db = _write_info_db(toc_dir / "info.sqlite3")
    settings = ApiSettings(
        host="127.0.0.1",
        port=8000,
        state_database=tmp_path / "workflow.sqlite3",
        reports_directory=tmp_path / "reports",
        cors_origins=("http://localhost:5173",),
        company_info_db=info_db,
        agent_conversation_log_directory=tmp_path / "conversations",
    )
    task = AssessmentTaskExecutor(
        state_database=settings.state_database,
        reports_directory=settings.reports_directory,
    ).create_task(
        company_code="000038.SZ",
        company_name="测试公司",
        risk_hypotheses=[RiskHypothesisInput("RISK-LIVE-BOUNDARY", "验证阶段入口。")],
    )

    class _CompanyAwareVerificationRunner:
        def __init__(self, *, toc_index_tool: object | None, **_kwargs: object) -> None:
            self._toc_index_tool = toc_index_tool

        def run(
            self,
            current: AssessmentTaskView,
            submit: Callable[[RiskPointReviewSubmission], AssessmentTaskView],
        ) -> None:
            if self._toc_index_tool is None:
                raise RuntimeError("验证阶段未获得公司信息库")
            assert current.benchmark_year == 2024
            hypothesis = current.risk_hypotheses[0]
            submit(
                RiskHypothesisDiscard(
                    hypothesis_id=hypothesis.hypothesis_id,
                    discard_reason="正式入口已加载公司信息库。",
                    actor="contract_test_agent",
                ),
            )
            submit(RiskVerificationCompletion("contract_test_agent"))

    monkeypatch.setattr(
        "xunjianagent.risk_verification.LiveRiskVerificationAgent",
        _CompanyAwareVerificationRunner,
    )
    observations: list[RuntimeObservation] = []
    result = LiveAssessmentRunner(settings).run(
        task.task_id,
        observations.append,
        lambda: None,
        target_phase=WorkflowPhase.RISK_VERIFICATION,
    )

    assert result.workflow_phase == WorkflowPhase.REPORT_GENERATION
    assert result.report_path is None
    assert result.risk_hypotheses[0].status == HypothesisStatus.DISCARDED
    assert result.benchmark_year == 2024
    assert any(event.name == "workflow_stage_started" for event in observations)
    assert any(event.name == "workflow_phase_changed" for event in observations)


def test_runner_requires_toc_index_for_hypothesis_phase(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """空起步任务（假设阶段）在缺少公司信息库索引时必须报错。"""

    for name, value in {
        "XUNJIAN_OPENAI_BASE_URL": "https://model.example/v1",
        "XUNJIAN_OPENAI_API_KEY": "test-only-secret",
        "XUNJIAN_MODEL_NAME": "test-model",
    }.items():
        monkeypatch.setenv(name, value)

    settings = ApiSettings(
        host="127.0.0.1",
        port=8000,
        state_database=tmp_path / "workflow.sqlite3",
        reports_directory=tmp_path / "reports",
        cors_origins=("http://localhost:5173",),
        company_info_db=tmp_path / "absent-info.sqlite3",
        agent_conversation_log_directory=tmp_path / "conversations",
    )
    hypothesis_task = AssessmentTaskExecutor(
        state_database=settings.state_database,
        reports_directory=settings.reports_directory,
    ).create_task(
        company_code="000038.SZ",
        company_name="测试公司",
        risk_hypotheses=[],
    )

    runner = LiveAssessmentRunner(settings)
    with pytest.raises(ExecutionUnavailableError, match="公司信息库"):
        runner.run(hypothesis_task.task_id, lambda _o: None, lambda: None)


def test_runner_creates_task_with_company_benchmark_from_formal_toc(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name, value in {
        "XUNJIAN_OPENAI_BASE_URL": "https://model.example/v1",
        "XUNJIAN_OPENAI_API_KEY": "test-only-secret",
        "XUNJIAN_MODEL_NAME": "test-model",
    }.items():
        monkeypatch.setenv(name, value)
    toc_dir = tmp_path / "toc"
    toc_dir.mkdir()
    info_db = _write_info_db(toc_dir / "info.sqlite3")
    settings = ApiSettings(
        host="127.0.0.1",
        port=8000,
        state_database=tmp_path / "workflow.sqlite3",
        reports_directory=tmp_path / "reports",
        cors_origins=("http://localhost:5173",),
        company_info_db=info_db,
        agent_conversation_log_directory=tmp_path / "conversations",
    )

    created = LiveAssessmentRunner(settings).create_task(
        company_code="000038.SZ",
        company_name="测试公司",
        risk_hypotheses=[],
    )

    assert created.workflow_phase == WorkflowPhase.RISK_HYPOTHESIS
    assert created.company_code == "000038.SZ"
    assert created.benchmark_year == 2024


def test_assessment_task_rest_round_trip(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    with _auth_client(settings) as client:
        empty = client.get("/api/assessment-tasks")
        created = client.post(
            "/api/assessment-tasks",
            json=_task_payload(),
        )
        listed = client.get("/api/assessment-tasks")
        task_id = created.json()["task_id"]
        detail = client.get(f"/api/assessment-tasks/{task_id}")

    assert empty.status_code == 200
    assert empty.json() == {"items": [], "total": 0}
    assert created.status_code == 201
    assert created.json() == detail.json()
    assert created.json()["company_code"] == "000038.SZ"
    assert created.json()["workflow_phase"] == "risk_verification"
    assert created.json()["execution_condition"] == "ready"
    assert created.json()["revision"] == 0
    assert created.json()["report_available"] is False
    assert "report_path" not in created.json()
    assert created.json()["quantitative_assessments"] == []
    assert [item["status"] for item in created.json()["risk_hypotheses"]] == [
        "pending",
        "pending",
    ]
    assert created.json()["risk_points"] == []
    assert created.json()["audit_records"][0]["event_type"] == "task_created"
    assert listed.status_code == 200
    assert listed.json()["total"] == 1
    assert listed.json()["items"] == [_task_summary(created.json())]


def test_create_assessment_task_without_risks_starts_hypothesis_phase(
    tmp_path: Path,
) -> None:
    with _auth_client(_settings(tmp_path)) as client:
        created = client.post(
            "/api/assessment-tasks",
            json={
                "company_code": "000038.SZ",
                "company_name": "深圳大通实业股份有限公司",
                "risk_hypotheses": [],
            },
        )

    assert created.status_code == 201
    assert created.json()["workflow_phase"] == "risk_hypothesis"
    assert created.json()["execution_condition"] == "ready"
    assert created.json()["risk_hypotheses"] == []
    assert created.json()["risk_points"] == []
    assert created.json()["audit_records"][0]["to_code"] == "risk_hypothesis"


def test_empty_task_hypothesis_submission_updates_authoritative_state(
    tmp_path: Path,
) -> None:
    observations: list[RuntimeObservation] = []

    class _HypothesisRunner:
        def run(
            self,
            _task: AssessmentTaskView,
            submit: Callable[[RiskHypothesisCommand], AssessmentTaskView],
        ) -> None:
            submit(
                HypothesisSubmission(
                    hypothesis_id="HYP-001",
                    description="自动生成的待验证风险。",
                    risk_type="财务舞弊风险",
                    expected_status=HypothesisStatus.PENDING,
                    reason="企业材料存在异常变动。",
                    actor="live_risk_hypothesis_agent",
                ),
            )
            submit(
                RiskHypothesisPhaseCompletion(
                    actor="live_risk_hypothesis_agent",
                ),
            )

    executor = AssessmentTaskExecutor(
        state_database=tmp_path / "workflow.sqlite3",
        reports_directory=tmp_path / "reports",
        risk_hypothesis_runner=_HypothesisRunner(),
        observe=observations.append,
    )
    created = executor.create_task(
        company_code="000038.SZ",
        company_name="深圳大通实业股份有限公司",
        risk_hypotheses=[],
    )

    updated = executor.run_next(created.task_id)

    assert updated.workflow_phase.value == "risk_verification"
    assert [
        (item.hypothesis_id, item.risk_type, item.reason, item.status)
        for item in updated.risk_hypotheses
    ] == [
        ("HYP-001", "财务舞弊风险", "企业材料存在异常变动。", HypothesisStatus.PENDING),
    ]
    assert [
        record.event_type
        for record in updated.audit_records
        if record.event_type
        in {"task_created", "hypothesis_submitted", "workflow_phase_changed"}
    ] == [
        "task_created",
        "hypothesis_submitted",
        "workflow_phase_changed",
    ]
    assert [
        observation.name
        for observation in observations
        if observation.name
        in {"risk_status_changed", "workflow_phase_changed"}
    ] == [
        "risk_status_changed",
        "workflow_phase_changed",
    ]
    message = json.loads(workflow_message(updated).content[0].text)
    assert message["pending_hypotheses"] == [
        {
            "hypothesis_id": "HYP-001",
            "description": "自动生成的待验证风险。",
            "risk_type": "财务舞弊风险",
            "reason": "企业材料存在异常变动。",
            "formed_risk_points": [],
        },
    ]


def test_select_documents_uses_latest_annual_as_primary(tmp_path: Path) -> None:
    """多份年报候选时，以最新披露年年报为主（首位），跨公司不误选。"""
    import sqlite3

    from xunjianagent.sources import mineru_db

    info_db = _write_info_db(
        tmp_path / "info.sqlite3",
        [
            ("000038.SZ/2022/annual_report/cn_a.pdf", "000038.SZ", 2022),
            ("000038.SZ/2024/annual_report/cn_b.pdf", "000038.SZ", 2024),
            ("600000.SH/2025/annual_report/cn_c.pdf", "600000.SH", 2025),
        ],
    )
    connection = sqlite3.connect(info_db)
    try:
        matched = mineru_db.select_documents(connection, "000038.SZ")
    finally:
        connection.close()

    # 最新年报排在首位；仅有一份年报候选时无补充，列表只含主年报。
    assert [item.doc_id for item in matched] == ["cn_b"]


def test_select_documents_prefers_annual_over_newer_short_notice(
    tmp_path: Path,
) -> None:
    """核心回归：短公告披露年更新，但年报仍为主、短公告降级为补充。

    复现 002399.SZ 故障：2025 equity_distribution 因年份更新曾误选为主，
    导致零提交。修复后年报（2024）为主、窗口内其他报告为补充。
    """
    import sqlite3

    from xunjianagent.sources import mineru_db

    info_db = _write_info_db(
        tmp_path / "info.sqlite3",
        [
            # 年报（2024）——主文档
            ("002399.SZ/2024/annual_report/cn_ar.pdf", "002399.SZ", 2024),
            # 短公告：披露年更新（2025）——旧逻辑会误选它
            ("002399.SZ/2025/equity_distribution/cn_ed.pdf", "002399.SZ", 2025),
            # 同披露年补充
            ("002399.SZ/2024/semi_report/cn_sr.pdf", "002399.SZ", 2024),
            # 前一披露年补充（在窗口内）
            ("002399.SZ/2023/q3_report/cn_q3.pdf", "002399.SZ", 2023),
            # 窗口外（前前一披露年）应被排除
            ("002399.SZ/2022/q1_report/cn_q1.pdf", "002399.SZ", 2022),
        ],
    )
    connection = sqlite3.connect(info_db)
    try:
        matched = mineru_db.select_documents(connection, "002399.SZ")
    finally:
        connection.close()

    relatives = [item.relative_pdf for item in matched]
    # 主文档是年报，不是更新年份的短公告。
    assert relatives[0] == "002399.SZ/2024/annual_report/cn_ar.pdf"
    # 短公告 2025 在窗口（{2024,2023}）外，不应出现。
    assert "002399.SZ/2025/equity_distribution/cn_ed.pdf" not in relatives
    # 2022 在窗口外，也不应出现。
    assert "002399.SZ/2022/q1_report/cn_q1.pdf" not in relatives
    # 窗口内的 2024 semi、2023 q3 作为补充纳入（年降序）。
    assert relatives[1:] == [
        "002399.SZ/2024/semi_report/cn_sr.pdf",
        "002399.SZ/2023/q3_report/cn_q3.pdf",
    ]


def test_select_documents_empty_without_annual(tmp_path: Path) -> None:
    """无年报候选时返回空列表（自主生成模式应报错）。"""
    import sqlite3

    from xunjianagent.sources import mineru_db

    info_db = _write_info_db(
        tmp_path / "info.sqlite3",
        [("002399.SZ/2025/risk_warning/cn_rw.pdf", "002399.SZ", 2025)],
    )
    connection = sqlite3.connect(info_db)
    try:
        assert mineru_db.select_documents(connection, "002399.SZ") == []
    finally:
        connection.close()


def test_assessment_tasks_survive_api_app_recreation(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    with _auth_client(settings) as first_client:
        created = first_client.post(
            "/api/assessment-tasks",
            json=_task_payload(),
        ).json()

    with _auth_client(settings) as restarted_client:
        detail = restarted_client.get(
            f"/api/assessment-tasks/{created['task_id']}",
        )
        listed = restarted_client.get("/api/assessment-tasks")

    assert detail.status_code == 200
    assert detail.json() == created
    assert listed.json()["items"] == [_task_summary(created)]


def test_assessment_task_list_returns_newest_first(tmp_path: Path) -> None:
    with _auth_client(_settings(tmp_path)) as client:
        first = client.post(
            "/api/assessment-tasks",
            json=_task_payload(),
        ).json()
        second = client.post(
            "/api/assessment-tasks",
            json=_task_payload(
                company_code="600000.SH",
                company_name="浦发银行",
            ),
        ).json()
        listed = client.get("/api/assessment-tasks").json()

    assert listed["total"] == 2
    assert [item["task_id"] for item in listed["items"]] == [
        second["task_id"],
        first["task_id"],
    ]


def test_archived_assessment_task_is_hidden_but_remains_readable(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    with _auth_client(settings) as client:
        created = client.post(
            "/api/assessment-tasks",
            json=_task_payload(),
        ).json()
        task_id = created["task_id"]

        archived = client.post(
            f"/api/assessment-tasks/{task_id}/archive",
        )
        listed = client.get("/api/assessment-tasks")
        archived_list = client.get("/api/assessment-tasks?archived=true")
        detail = client.get(f"/api/assessment-tasks/{task_id}")

    assert archived.status_code == 200
    assert archived.json()["archived_at"] is not None
    assert archived.json()["audit_records"][-1] == {
        "event_type": "task_archived",
        "object_id": task_id,
        "from_code": None,
        "to_code": "archived",
        "reason": "用户从任务工作台归档任务。",
            "actor": "api_user",
            "revision": 0,
            "conclusion_id": None,
    }
    assert listed.json() == {"items": [], "total": 0}
    assert archived_list.status_code == 200
    assert archived_list.json() == {
        "items": [_task_summary(archived.json())],
        "total": 1,
    }
    assert detail.status_code == 200
    assert detail.json() == archived.json()


def test_archived_assessment_task_cannot_run(tmp_path: Path) -> None:
    with _auth_client(_settings(tmp_path)) as client:
        task_id = client.post(
            "/api/assessment-tasks",
            json=_task_payload(),
        ).json()["task_id"]
        client.post(f"/api/assessment-tasks/{task_id}/archive")

        response = client.post(f"/api/assessment-tasks/{task_id}/run")

    assert response.status_code == 409
    assert response.json() == {
        "detail": "已经归档的研判任务不能运行",
    }


def test_run_registration_and_archive_are_atomic(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    executor = AssessmentTaskExecutor(
        state_database=settings.state_database,
        reports_directory=settings.reports_directory,
    )
    task = executor.create_task(
        company_code="000038.SZ",
        company_name="深圳大通实业股份有限公司",
        risk_hypotheses=[RiskHypothesisInput("RISK-ARCHIVE-001", "归档竞态测试。")],
    )
    runner = _BlockingRunner(executor)
    manager = RunManager(runner)
    prepare_entered = Event()
    release_prepare = Event()
    archive_finished = Event()
    archive_errors: list[BaseException] = []

    def prepare() -> None:
        prepare_entered.set()
        if not release_prepare.wait(timeout=5):
            raise TimeoutError("测试未及时释放启动前校验")
        current = executor.get_task(task.task_id)
        assert current.archived_at is None

    def start_task() -> None:
        manager.start(task.task_id, prepare=prepare)

    def archive_task() -> None:
        try:
            manager.archive(
                task.task_id,
                persist=lambda: executor.archive_task(task.task_id),
            )
        except BaseException as error:
            archive_errors.append(error)
        finally:
            archive_finished.set()

    start_thread = Thread(target=start_task)
    archive_thread = Thread(target=archive_task)
    try:
        start_thread.start()
        assert prepare_entered.wait(timeout=2)
        archive_thread.start()
        assert not archive_finished.wait(timeout=0.05)
        release_prepare.set()
        start_thread.join(timeout=2)
        archive_thread.join(timeout=2)

        assert not start_thread.is_alive()
        assert not archive_thread.is_alive()
        assert len(archive_errors) == 1
        assert isinstance(archive_errors[0], TaskAlreadyRunningError)
        assert executor.get_task(task.task_id).archived_at is None
    finally:
        release_prepare.set()
        runner.release.set()
        start_thread.join(timeout=2)
        archive_thread.join(timeout=2)
        manager.shutdown(wait=True)


@pytest.mark.parametrize(
    ("payload", "expected_message"),
    [
        (
            {
                "company_code": "",
                "company_name": "测试公司",
                "risk_hypotheses": [
                    {
                        "hypothesis_id": "HYP-001",
                        "description": "有效风险。",
                    },
                ],
            },
            "company_code",
        ),
        (
            {
                "company_code": "000001.SZ",
                "company_name": "测试公司",
                "risk_hypotheses": [
                    {
                        "hypothesis_id": "HYP-001",
                        "description": "第一项风险。",
                    },
                    {
                        "hypothesis_id": " HYP-001 ",
                        "description": "重复风险。",
                    },
                ],
            },
            "风险假设编号不能重复",
        ),
    ],
)
def test_create_assessment_task_rejects_invalid_input(
    tmp_path: Path,
    payload: dict[str, object],
    expected_message: str,
) -> None:
    with _auth_client(_settings(tmp_path)) as client:
        response = client.post("/api/assessment-tasks", json=payload)

    assert response.status_code == 422
    assert expected_message in response.text


def test_get_unknown_assessment_task_returns_404(tmp_path: Path) -> None:
    with _auth_client(_settings(tmp_path)) as client:
        response = client.get("/api/assessment-tasks/TASK-NOT-FOUND")

    assert response.status_code == 404
    assert response.json() == {
        "detail": "未找到研判任务：TASK-NOT-FOUND",
    }


class _BlockingRunner:
    def __init__(self, executor: AssessmentTaskExecutor) -> None:
        self._executor = executor
        self.started = Event()
        self.release = Event()
        self.run_count = 0

    def validate(self) -> None:
        return

    def run(
        self,
        task_id: str,
        observe: Callable[[RuntimeObservation], None],
        check_cancelled: Callable[[], None],
        *,
        publish_trace_event: Callable[..., None] | None = None,
    ) -> AssessmentTaskView:
        del observe
        self.run_count += 1
        self.started.set()
        if not self.release.wait(timeout=5):
            raise TimeoutError("测试未及时释放后台运行")
        check_cancelled()
        return self._executor.get_task(task_id)


class _FailingBehavior:
    def run(self, task: AssessmentTaskView, submit: object) -> None:
        del task, submit
        raise RuntimeError("受控后台执行失败")
    def verify_risk(
        self,
        task: AssessmentTaskView,
        risk: RiskPointView,
    ) -> StageOutcome:
        del task, risk
        raise RuntimeError("受控后台执行失败")

    def trace_evidence(
        self,
        task: AssessmentTaskView,
        risk: RiskPointView,
    ) -> StageOutcome:
        del task, risk
        raise AssertionError("不应进入证据溯源")

    def generate_report(
        self,
        task: AssessmentTaskView,
    ) -> ReportOutcome:
        del task
        raise AssertionError("不应进入报告生成")


class _CompletingBehavior:
    def verify_risk(
        self,
        task: AssessmentTaskView,
        risk: RiskPointView,
    ) -> StageOutcome:
        del task
        return StageOutcome(
            narrative="测试中依据现有材料初步确认风险。",
            submission=RiskPointReviewSubmission(
                risk_id=risk.risk_id,
                expected_status=risk.status,
                target_status=RiskPointStatus.PROVISIONALLY_CONFIRMED,
                reason="后台执行闭环测试。",
                actor="api_background_test",
                conclusion=VerificationConclusionDraft(
                    summary="测试材料支持继续独立复核。",
                    claims=(
                        FactClaimDraft(
                            claim_id=f"{risk.risk_id}-CLAIM-001",
                            statement="测试材料未形成风险事实基础。",
                        ),
                    ),
                    citations=(_source_citation(f"{risk.risk_id}-CLAIM-001"),),
                ),
            ),
        )

    def trace_evidence(
        self,
        task: AssessmentTaskView,
        risk: RiskPointView,
    ) -> StageOutcome:
        del task
        return StageOutcome(
            narrative="测试中完成独立复核。",
            submission=RiskPointReviewSubmission(
                risk_id=risk.risk_id,
                expected_status=RiskPointStatus.PROVISIONALLY_CONFIRMED,
                target_status=RiskPointStatus.ACCEPTED,
                reason="后台执行闭环测试已完成独立复核。",
                actor="api_background_test",
                fact_claim_reviews=(
                    FactClaimReviewDraft(
                        claim_id=f"{risk.risk_id}-CLAIM-001",
                        result=FactClaimReviewResult.SUPPORTED,
                    ),
                ),
                historical_cases=(_historical_case(),),
            ),
        )

    def generate_report(
        self,
        task: AssessmentTaskView,
    ) -> ReportOutcome:
        assert all(risk.status == RiskPointStatus.ACCEPTED for risk in task.risks)
        return ReportOutcome(
            narrative="后台测试报告已生成。",
            content="# 后台测试报告",
            actor="api_background_test",
        )

    def run(
        self,
        task: AssessmentTaskView,
        submit: Callable[
            [ComprehensiveJudgmentSubmission],
            AssessmentTaskView,
        ],
    ) -> None:
        if task.workflow_phase == WorkflowPhase.RISK_VERIFICATION:
            for hypothesis in task.risk_hypotheses:
                if hypothesis.status.value != "pending":
                    continue
                claim_id = f"{hypothesis.hypothesis_id}-CLAIM-001"
                submit(
                    RiskPointSubmission(
                        hypothesis.hypothesis_id,
                        None,
                        RiskPointStatus.PROVISIONALLY_CONFIRMED,
                        None,
                        "api_background_test",
                        VerificationConclusionDraft(
                            overview=hypothesis.description,
                            conclusion="测试材料支持继续独立复核。",
                            claims=(FactClaimDraft(claim_id, "测试风险事实成立。"),),
                            citations=(_source_citation(claim_id),),
                        ),
                    ),
                )
                submit(
                    RiskHypothesisCompletion(
                        hypothesis.hypothesis_id,
                        "api_background_test",
                    ),
                )
            submit(RiskVerificationCompletion("api_background_test"))
            return
        if task.workflow_phase == WorkflowPhase.EVIDENCE_TRACING:
            for point in task.risk_points:
                if point.status != RiskPointStatus.PROVISIONALLY_CONFIRMED:
                    continue
                submit(
                    RiskPointReviewSubmission(
                        risk_point_id=point.risk_point_id,
                        expected_status=RiskPointStatus.PROVISIONALLY_CONFIRMED,
                        target_status=RiskPointStatus.ACCEPTED,
                        reason="后台执行闭环测试已完成独立复核。",
                        actor="api_background_test",
                        fact_claim_reviews=tuple(
                            FactClaimReviewDraft(
                                claim_id=claim.claim_id,
                                result=FactClaimReviewResult.SUPPORTED,
                            )
                            for claim in point.conclusions[-1].claims
                        ),
                        historical_cases=(_historical_case(),),
                    ),
                )
            return
        submit(
            ComprehensiveJudgmentSubmission(
                reasoning="后台闭环测试中的已采信风险支撑综合判断。",
                core_risk_point_ids=tuple(
                    point.risk_point_id
                    for point in task.risk_points
                    if point.status is RiskPointStatus.ACCEPTED
                ),
                quantitative_consistency="量化评估与定性研判一致。",
                actor="api_background_test",
            ),
        )


class _BlockingCompletingBehavior(_CompletingBehavior):
    def __init__(self) -> None:
        self.started = Event()
        self.release = Event()

    def verify_risk(
        self,
        task: AssessmentTaskView,
        risk: RiskPointView,
    ) -> StageOutcome:
        self.started.set()
        if not self.release.wait(timeout=5):
            raise TimeoutError("测试未及时释放阶段行为")
        return super().verify_risk(task, risk)

    def run(self, task: AssessmentTaskView, submit: Callable[..., object]) -> None:
        if task.workflow_phase == WorkflowPhase.RISK_VERIFICATION:
            self.started.set()
            if not self.release.wait(timeout=5):
                raise TimeoutError("测试未及时释放阶段行为")
        super().run(task, submit)


class _ExecutorRunner:
    def __init__(self, executor: AssessmentTaskExecutor) -> None:
        self._executor = executor

    def validate(self) -> None:
        return

    def run(
        self,
        task_id: str,
        observe: Callable[[RuntimeObservation], None],
        check_cancelled: Callable[[], None],
        *,
        publish_trace_event: Callable[..., None] | None = None,
    ) -> AssessmentTaskView:
        del observe, check_cancelled
        _ensure_quantitative_assessment(self._executor, task_id)
        return self._executor.run_to_completion(task_id)


class _CancellableExecutorRunner:
    def __init__(
        self,
        settings: ApiSettings,
        behavior: _CompletingBehavior,
    ) -> None:
        self._settings = settings
        self._behavior = behavior

    def validate(self) -> None:
        return

    def run(
        self,
        task_id: str,
        observe: Callable[[RuntimeObservation], None],
        check_cancelled: Callable[[], None],
        *,
        publish_trace_event: Callable[..., None] | None = None,
    ) -> AssessmentTaskView:
        executor = AssessmentTaskExecutor(
            state_database=self._settings.state_database,
            reports_directory=self._settings.reports_directory,
            risk_verification_runner=self._behavior,
            evidence_tracing_runner=self._behavior,
            report_generation_runner=self._behavior,
            observe=observe,
            check_cancelled=check_cancelled,
        )
        _ensure_quantitative_assessment(executor, task_id)
        return executor.run_to_completion(task_id)


def _wait_for_run_state(
    client: TestClient,
    task_id: str,
    expected_state: str,
) -> dict[str, object]:
    for _ in range(200):
        payload = cast(
            dict[str, object],
            client.get(
                f"/api/assessment-tasks/{task_id}/status",
            ).json(),
        )
        run = cast(dict[str, object] | None, payload["run"])
        if run is not None and run["state"] == expected_state:
            return payload
        sleep(0.01)
    raise AssertionError(f"后台运行未进入状态：{expected_state}")


def test_background_run_is_async_and_single_flight_per_task(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    executor = AssessmentTaskExecutor(
        state_database=settings.state_database,
        reports_directory=settings.reports_directory,
    )
    runner = _BlockingRunner(executor)
    manager = RunManager(runner, max_workers=1)

    with _auth_client(
            settings=settings,
            task_executor=executor,
            run_manager=manager,
    ) as client:
        task_id = client.post(
            "/api/assessment-tasks",
            json=_task_payload(),
        ).json()["task_id"]
        started = client.post(f"/api/assessment-tasks/{task_id}/run")
        assert runner.started.wait(timeout=2)
        duplicate = client.post(f"/api/assessment-tasks/{task_id}/run")
        running = client.get(
            f"/api/assessment-tasks/{task_id}/status",
        )
        runner.release.set()
        completed = _wait_for_run_state(client, task_id, "succeeded")

    assert started.status_code == 202
    assert started.json()["task_id"] == task_id
    assert started.json()["state"] in {"queued", "running"}
    assert duplicate.status_code == 409
    assert running.status_code == 200
    assert running.json()["run"]["state"] == "running"
    assert cast(dict[str, object], completed["run"])["state"] == "succeeded"
    assert runner.run_count == 1


def test_run_requires_model_configuration_before_queueing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for variable in (
        "XUNJIAN_OPENAI_BASE_URL",
        "XUNJIAN_OPENAI_API_KEY",
        "XUNJIAN_MODEL_NAME",
    ):
        monkeypatch.delenv(variable, raising=False)

    with _auth_client(_settings(tmp_path)) as client:
        task_id = client.post(
            "/api/assessment-tasks",
            json=_task_payload(),
        ).json()["task_id"]
        response = client.post(f"/api/assessment-tasks/{task_id}/run")
        status_response = client.get(
            f"/api/assessment-tasks/{task_id}/status",
        )

    assert response.status_code == 503
    assert "XUNJIAN_OPENAI_BASE_URL" in response.json()["detail"]
    assert status_response.status_code == 200
    assert status_response.json()["run"] is None
    assert status_response.json()["execution_condition"] == "ready"


def test_background_failure_becomes_retryable_and_retry_can_start(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    failing_executor = AssessmentTaskExecutor(
        state_database=settings.state_database,
        reports_directory=settings.reports_directory,
        risk_verification_runner=_FailingBehavior(),
    )
    task = failing_executor.create_task(
        company_code="000038.SZ",
        company_name="深圳大通实业股份有限公司",
        risk_hypotheses=[RiskHypothesisInput("RISK-FAIL-001", "后台失败测试。")],
        benchmark_year=2024,
    )

    with _auth_client(
            settings=settings,
            task_executor=failing_executor,
            run_manager=RunManager(_ExecutorRunner(failing_executor)),
    ) as client:
        started = client.post(
            f"/api/assessment-tasks/{task.task_id}/run",
        )
        failed = _wait_for_run_state(client, task.task_id, "failed")

    assert started.status_code == 202
    assert failed["execution_condition"] == "retryable_failure"
    failed_run = cast(dict[str, object], failed["run"])
    assert failed_run["error_type"] == AgentRetryExhausted.__name__
    # 失败时应把异常类型与首段消息暴露给前端，而非通用文案。
    assert "连续 3 次执行" in str(failed_run["error_message"])
    assert "AgentRetryExhausted" in str(failed_run)

    retry_executor = AssessmentTaskExecutor(
        state_database=settings.state_database,
        reports_directory=settings.reports_directory,
        risk_verification_runner=_CompletingBehavior(),
        evidence_tracing_runner=_CompletingBehavior(),
        report_generation_runner=_CompletingBehavior(),
    )
    with _auth_client(
            settings=settings,
            task_executor=retry_executor,
            run_manager=RunManager(_ExecutorRunner(retry_executor)),
    ) as client:
        retried = client.post(
            f"/api/assessment-tasks/{task.task_id}/retry",
        )
        completed = _wait_for_run_state(
            client,
            task.task_id,
            "succeeded",
        )
        detail = client.get(
            f"/api/assessment-tasks/{task.task_id}",
        ).json()

    assert retried.status_code == 202
    assert completed["workflow_phase"] == "completed"
    assert completed["execution_condition"] == "ready"
    assert detail["report_available"] is True


def test_retry_recovers_running_state_left_by_process_restart(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    executor = AssessmentTaskExecutor(
        state_database=settings.state_database,
        reports_directory=settings.reports_directory,
        risk_verification_runner=_CompletingBehavior(),
        evidence_tracing_runner=_CompletingBehavior(),
        report_generation_runner=_CompletingBehavior(),
    )
    task = executor.create_task(
        company_code="000038.SZ",
        company_name="深圳大通实业股份有限公司",
        risk_hypotheses=[RiskHypothesisInput("RISK-RESTART-001", "进程重启恢复测试。")],
        benchmark_year=2024,
    )
    with sqlite3.connect(settings.state_database) as connection:
        connection.execute(
            """
            UPDATE assessment_tasks
            SET execution_condition = 'running'
            WHERE task_id = ?
            """,
            (task.task_id,),
        )

    manager = RunManager(_ExecutorRunner(executor))
    with _auth_client(
            settings=settings,
            task_executor=executor,
            run_manager=manager,
    ) as client:
        retried = client.post(
            f"/api/assessment-tasks/{task.task_id}/retry",
        )
        completed = _wait_for_run_state(
            client,
            task.task_id,
            "succeeded",
        )

    assert retried.status_code == 202
    assert completed["workflow_phase"] == "completed"
    assert completed["execution_condition"] == "ready"


def test_report_read_and_download_are_controlled(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    executor = AssessmentTaskExecutor(
        state_database=settings.state_database,
        reports_directory=settings.reports_directory,
        risk_verification_runner=_CompletingBehavior(),
        evidence_tracing_runner=_CompletingBehavior(),
        report_generation_runner=_CompletingBehavior(),
    )
    task = executor.create_task(
        company_code="000038.SZ",
        company_name="深圳大通实业股份有限公司",
        risk_hypotheses=[RiskHypothesisInput("RISK-REPORT-001", "报告接口测试。")],
        benchmark_year=2024,
    )
    _ensure_quantitative_assessment(executor, task.task_id)
    executor.run_to_completion(task.task_id)

    with _auth_client(settings, task_executor=executor) as client:
        viewed = client.get(
            f"/api/assessment-tasks/{task.task_id}/report",
        )
        downloaded = client.get(
            f"/api/assessment-tasks/{task.task_id}/report/download",
        )

    assert viewed.status_code == 200
    assert viewed.headers["content-type"].startswith("text/html")
    assert viewed.text.startswith("<!doctype html>")
    assert "report_path" not in viewed.text
    assert viewed.headers["cache-control"] == "no-store"
    assert viewed.headers["x-content-type-options"] == "nosniff"
    assert downloaded.status_code == 200
    assert downloaded.content == viewed.content
    assert 'filename="000038.SZ.html"' in downloaded.headers[
        "content-disposition"
    ]
    assert downloaded.headers["content-security-policy"] == "default-src 'none'"


def test_report_endpoints_reject_unavailable_report(tmp_path: Path) -> None:
    with _auth_client(_settings(tmp_path)) as client:
        task_id = client.post(
            "/api/assessment-tasks",
            json=_task_payload(),
        ).json()["task_id"]
        viewed = client.get(f"/api/assessment-tasks/{task_id}/report")
        downloaded = client.get(
            f"/api/assessment-tasks/{task_id}/report/download",
        )

    assert viewed.status_code == 409
    assert downloaded.status_code == 409
    assert viewed.json()["detail"] == "研判报告尚未生成"


def test_report_endpoint_ignores_path_outside_report_directory(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    executor = AssessmentTaskExecutor(
        state_database=settings.state_database,
        reports_directory=settings.reports_directory,
        risk_verification_runner=_CompletingBehavior(),
        evidence_tracing_runner=_CompletingBehavior(),
        report_generation_runner=_CompletingBehavior(),
    )
    task = executor.create_task(
        company_code="000038.SZ",
        company_name="深圳大通实业股份有限公司",
        risk_hypotheses=[RiskHypothesisInput("RISK-PATH-001", "路径边界测试。")],
        benchmark_year=2024,
    )
    outside_path = tmp_path / "outside.html"
    outside_path.write_text("# 不应读取", encoding="utf-8")
    _ensure_quantitative_assessment(executor, task.task_id)
    executor.run_to_completion(task.task_id)
    with sqlite3.connect(settings.state_database) as connection:
        connection.execute(
            "UPDATE assessment_tasks SET report_path = ? WHERE task_id = ?",
            (str(outside_path), task.task_id),
        )

    with _auth_client(settings, task_executor=executor) as client:
        response = client.get(
            f"/api/assessment-tasks/{task.task_id}/report",
        )

    assert response.status_code == 200
    assert response.text.startswith("<!doctype html>")
    assert str(outside_path) not in response.text


def test_fixture_api_end_to_end_reaches_downloadable_report(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    executor = AssessmentTaskExecutor(
        state_database=settings.state_database,
        reports_directory=settings.reports_directory,
        risk_verification_runner=_CompletingBehavior(),
        evidence_tracing_runner=_CompletingBehavior(),
        report_generation_runner=_CompletingBehavior(),
    )
    manager = RunManager(_ObservedCompletingRunner(settings))

    with _auth_client(
            settings=settings,
            task_executor=executor,
            run_manager=manager,
    ) as client:
        created = client.post(
            "/api/assessment-tasks",
            json=_task_payload(),
        )
        task_id = created.json()["task_id"]
        started = client.post(f"/api/assessment-tasks/{task_id}/run")
        completed = _wait_for_run_state(client, task_id, "succeeded")
        detail = client.get(f"/api/assessment-tasks/{task_id}")
        events = client.get(f"/api/assessment-tasks/{task_id}/events")
        report = client.get(f"/api/assessment-tasks/{task_id}/report")
        download = client.get(
            f"/api/assessment-tasks/{task_id}/report/download",
        )

    assert created.status_code == 201
    assert started.status_code == 202
    assert completed["workflow_phase"] == "completed"
    assert detail.json()["report_available"] is True
    assert "event: business.report_completed" in events.text
    assert "event: run.succeeded" in events.text
    assert report.headers["content-type"].startswith("text/html")
    assert report.text.startswith("<!doctype html>")
    assert download.content == report.content


def test_retry_rejects_ready_task(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    executor = AssessmentTaskExecutor(
        state_database=settings.state_database,
        reports_directory=settings.reports_directory,
    )
    runner = _BlockingRunner(executor)
    with _auth_client(
            settings=settings,
            task_executor=executor,
            run_manager=RunManager(runner),
    ) as client:
        task_id = client.post(
            "/api/assessment-tasks",
            json=_task_payload(),
        ).json()["task_id"]
        response = client.post(
            f"/api/assessment-tasks/{task_id}/retry",
        )

    assert response.status_code == 409
    assert "retryable_failure" in response.json()["detail"]


def test_running_task_can_be_interrupted_and_retried(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    executor = AssessmentTaskExecutor(
        state_database=settings.state_database,
        reports_directory=settings.reports_directory,
    )
    behavior = _BlockingCompletingBehavior()
    manager = RunManager(_CancellableExecutorRunner(settings, behavior))

    with _auth_client(
            settings=settings,
            task_executor=executor,
            run_manager=manager,
    ) as client:
        task_id = client.post(
            "/api/assessment-tasks",
            json=_task_payload(),
        ).json()["task_id"]
        started = client.post(f"/api/assessment-tasks/{task_id}/run")
        assert behavior.started.wait(timeout=2)

        interrupted = client.post(
            f"/api/assessment-tasks/{task_id}/interrupt",
            json={"reason": "用户要求暂停并复核输入材料。"},
        )
        detail_during_interrupt = client.get(
            f"/api/assessment-tasks/{task_id}",
        ).json()
        duplicate = client.post(
            f"/api/assessment-tasks/{task_id}/interrupt",
            json={"reason": "重复请求。"},
        )
        early_retry = client.post(
            f"/api/assessment-tasks/{task_id}/retry",
        )

        behavior.release.set()
        final_status = _wait_for_run_state(
            client,
            task_id,
            "interrupted",
        )
        events = client.get(
            f"/api/assessment-tasks/{task_id}/events",
        ).text

        retried = client.post(
            f"/api/assessment-tasks/{task_id}/retry",
        )
        completed = _wait_for_run_state(client, task_id, "succeeded")

    assert started.status_code == 202
    assert interrupted.status_code == 202
    assert interrupted.json()["state"] == "interrupting"
    assert (
        interrupted.json()["interruption_reason"]
        == "用户要求暂停并复核输入材料。"
    )
    assert interrupted.json()["interruption_requested_at"] is not None
    assert detail_during_interrupt["execution_condition"] == (
        "retryable_failure"
    )
    assert [
        hypothesis["status"]
        for hypothesis in detail_during_interrupt["risk_hypotheses"]
    ] == [
        "pending",
        "pending",
    ]
    interrupt_audit = detail_during_interrupt["audit_records"][-1]
    assert interrupt_audit == {
        "event_type": "execution_interrupted",
        "object_id": task_id,
        "from_code": "running",
        "to_code": "retryable_failure",
        "reason": "用户要求暂停并复核输入材料。",
        "conclusion_id": None,
        "actor": "api_user",
        "revision": 0,
    }
    assert duplicate.status_code == 409
    assert early_retry.status_code == 409
    assert cast(dict[str, object], final_status["run"])["state"] == (
        "interrupted"
    )
    assert events.index("event: run.interrupt_requested") < events.index(
        "event: run.interrupted",
    )
    assert retried.status_code == 202
    assert completed["workflow_phase"] == "completed"


def test_interrupt_rejects_task_without_active_run(tmp_path: Path) -> None:
    with _auth_client(_settings(tmp_path)) as client:
        task_id = client.post(
            "/api/assessment-tasks",
            json=_task_payload(),
        ).json()["task_id"]
        response = client.post(
            f"/api/assessment-tasks/{task_id}/interrupt",
            json={"reason": "当前无需继续。"},
        )
        detail = client.get(
            f"/api/assessment-tasks/{task_id}",
        ).json()

    assert response.status_code == 409
    assert detail["execution_condition"] == "ready"
    assert all(
        record["event_type"] != "execution_interrupted"
        for record in detail["audit_records"]
    )


def test_interrupt_requires_non_empty_reason(tmp_path: Path) -> None:
    with _auth_client(_settings(tmp_path)) as client:
        task_id = client.post(
            "/api/assessment-tasks",
            json=_task_payload(),
        ).json()["task_id"]
        response = client.post(
            f"/api/assessment-tasks/{task_id}/interrupt",
            json={"reason": "   "},
        )

    assert response.status_code == 422


def test_queued_task_interrupts_without_starting_runner(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    executor = AssessmentTaskExecutor(
        state_database=settings.state_database,
        reports_directory=settings.reports_directory,
    )
    runner = _BlockingRunner(executor)
    manager = RunManager(runner, max_workers=1)

    with _auth_client(
            settings=settings,
            task_executor=executor,
            run_manager=manager,
    ) as client:
        first_task = client.post(
            "/api/assessment-tasks",
            json=_task_payload(),
        ).json()["task_id"]
        second_task = client.post(
            "/api/assessment-tasks",
            json=_task_payload(
                company_code="600000.SH",
                company_name="浦发银行",
            ),
        ).json()["task_id"]
        client.post(f"/api/assessment-tasks/{first_task}/run")
        assert runner.started.wait(timeout=2)
        client.post(f"/api/assessment-tasks/{second_task}/run")

        interrupted = client.post(
            f"/api/assessment-tasks/{second_task}/interrupt",
            json={"reason": "取消尚未开始的排队任务。"},
        )
        runner.release.set()
        _wait_for_run_state(client, first_task, "succeeded")
        _wait_for_run_state(client, second_task, "interrupted")
        events = client.get(
            f"/api/assessment-tasks/{second_task}/events",
        ).text

    assert interrupted.status_code == 202
    assert runner.run_count == 1
    assert "event: run.interrupt_requested" in events
    assert "event: run.interrupted" in events
    assert "event: run.started" not in events


class _ObservedCompletingRunner:
    def __init__(self, settings: ApiSettings) -> None:
        self._settings = settings

    def validate(self) -> None:
        return

    def run(
        self,
        task_id: str,
        observe: Callable[[RuntimeObservation], None],
        check_cancelled: Callable[[], None],
        *,
        publish_trace_event: Callable[..., None] | None = None,
    ) -> AssessmentTaskView:
        observe(
            RuntimeObservation(
                "agent",
                "risk_agent_completed",
                "风险验证 Agent 已完成。",
            ),
        )
        executor = AssessmentTaskExecutor(
            state_database=self._settings.state_database,
            reports_directory=self._settings.reports_directory,
            risk_verification_runner=_CompletingBehavior(),
        evidence_tracing_runner=_CompletingBehavior(),
            report_generation_runner=_CompletingBehavior(),
            observe=observe,
            check_cancelled=check_cancelled,
        )
        _ensure_quantitative_assessment(executor, task_id)
        return executor.run_to_completion(task_id)


def test_task_event_broker_replays_after_last_event_id() -> None:
    broker = TaskEventBroker(max_events_per_task=4)
    first = broker.publish(
        task_id="TASK-001",
        run_id="RUN-001",
        event_type="run.queued",
        data={"state": "queued"},
    )
    second = broker.publish(
        task_id="TASK-001",
        run_id="RUN-001",
        event_type="run.started",
        data={"state": "running"},
    )

    cursor = broker.cursor_for("TASK-001", first.event_id)
    replay = broker.wait_after("TASK-001", cursor, timeout=0)

    assert replay == (second,)
    assert broker.cursor_for("TASK-001", "OTHER:999") == 0
    frame = encode_sse(second)
    assert f"id: {second.event_id}\n" in frame
    assert "event: run.started\n" in frame
    assert '"task_id":"TASK-001"' in frame


def test_task_sse_stream_contains_stable_envelope_and_runtime_event(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    executor = AssessmentTaskExecutor(
        state_database=settings.state_database,
        reports_directory=settings.reports_directory,
    )
    manager = RunManager(_ObservedCompletingRunner(settings))

    with _auth_client(
            settings=settings,
            task_executor=executor,
            run_manager=manager,
    ) as client:
        task_id = client.post(
            "/api/assessment-tasks",
            json=_task_payload(),
        ).json()["task_id"]
        started = client.post(f"/api/assessment-tasks/{task_id}/run")
        _wait_for_run_state(client, task_id, "succeeded")
        response = client.get(
            f"/api/assessment-tasks/{task_id}/events",
        )
        replay = client.get(
            f"/api/assessment-tasks/{task_id}/events",
            headers={"Last-Event-ID": f"{task_id}:1"},
        )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert "event: run.queued" in response.text
    assert "event: run.started" in response.text
    assert "event: runtime.observation" in response.text
    assert "event: business.risk_changed" in response.text
    assert "event: business.phase_changed" in response.text
    assert "event: business.report_completed" in response.text
    assert "event: run.succeeded" in response.text
    assert f'"task_id":"{task_id}"' in response.text
    assert f'"run_id":"{started.json()["run_id"]}"' in response.text
    assert '"sequence":1' in response.text
    assert "event: run.queued" not in replay.text
    assert "event: run.started" in replay.text
    assert "event: run.succeeded" in replay.text


def test_task_sse_replays_terminal_event_when_cursor_passed_it(
    tmp_path: Path,
) -> None:
    """断点已越过终止事件的重连必须补发终止事件，防客户端无限重连。"""

    settings = _settings(tmp_path)
    trace_dir = settings.trace_event_log_directory

    def make_manager() -> RunManager:
        # 与 create_app 默认装配一致的持久化事件代理。
        broker = TaskEventBroker(
            on_publish=lambda event: TraceEventLogSink(
                event.task_id,
                trace_dir,
            )(event),
            sequence_initializer=lambda task_id: max_persisted_sequence(
                task_id,
                trace_dir,
            ),
        )
        return RunManager(_ObservedCompletingRunner(settings), event_broker=broker)

    task_id = ""
    with _auth_client(
            settings=settings,
            task_executor=AssessmentTaskExecutor(
                state_database=settings.state_database,
                reports_directory=settings.reports_directory,
            ),
            run_manager=make_manager(),
    ) as client:
        task_id = client.post(
            "/api/assessment-tasks",
            json=_task_payload(),
        ).json()["task_id"]
        client.post(f"/api/assessment-tasks/{task_id}/run")
        _wait_for_run_state(client, task_id, "succeeded")
        full = client.get(f"/api/assessment-tasks/{task_id}/events")
        last_id = full.text.rstrip().split('id: ')[-1].split("\n")[0]

    # 模拟服务重启后访问已完成任务：内存缓冲为空，断点即终止事件序号。
    with _auth_client(
            settings=settings,
            task_executor=AssessmentTaskExecutor(
                state_database=settings.state_database,
                reports_directory=settings.reports_directory,
            ),
            run_manager=make_manager(),
    ) as client:
        replay = client.get(
            f"/api/assessment-tasks/{task_id}/events",
            headers={"Last-Event-ID": last_id},
        )

    assert replay.status_code == 200
    assert "event: run.succeeded" in replay.text
    assert "event: run.queued" not in replay.text
    assert "event: run.started" not in replay.text
    # 除首帧 retry 外只补发终止事件一条，不回放全部历史。
    assert len(replay.text.rstrip().split("\n\n")) == 2


def test_task_sse_ignores_terminal_event_from_previous_run(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    executor = AssessmentTaskExecutor(
        state_database=settings.state_database,
        reports_directory=settings.reports_directory,
    )
    manager = RunManager(_ObservedCompletingRunner(settings))

    with _auth_client(
            settings=settings,
            task_executor=executor,
            run_manager=manager,
    ) as client:
        task_id = client.post(
            "/api/assessment-tasks",
            json=_task_payload(),
        ).json()["task_id"]
        manager.events.publish(
            task_id=task_id,
            run_id="RUN-PREVIOUS",
            event_type="run.failed",
            data={"state": "failed"},
        )
        started = client.post(f"/api/assessment-tasks/{task_id}/run")
        _wait_for_run_state(client, task_id, "succeeded")
        response = client.get(f"/api/assessment-tasks/{task_id}/events")

    assert response.status_code == 200
    assert "RUN-PREVIOUS" in response.text
    assert "event: run.failed" in response.text
    assert f'"run_id":"{started.json()["run_id"]}"' in response.text
    assert "event: run.succeeded" in response.text
    assert response.text.index("event: run.failed") < response.text.index(
        "event: run.succeeded",
    )


def test_task_sse_returns_404_before_opening_unknown_stream(
    tmp_path: Path,
) -> None:
    with _auth_client(_settings(tmp_path)) as client:
        response = client.get(
            "/api/assessment-tasks/TASK-NOT-FOUND/events",
        )

    assert response.status_code == 404


    RiskPointSubmission,
    RiskVerificationCompletion,


def test_task_sse_replays_from_trace_event_file_across_restart(
    tmp_path: Path,
) -> None:
    """服务重启后（内存清空），SSE 从运行追踪事件文件完整回放（ADR-0019）。"""

    settings = _settings(tmp_path)
    trace_dir = settings.trace_event_log_directory

    def make_manager() -> RunManager:
        # 与 create_app 默认装配一致的持久化事件代理。
        broker = TaskEventBroker(
            on_publish=lambda event: TraceEventLogSink(
                event.task_id,
                trace_dir,
            )(event),
            sequence_initializer=lambda task_id: max_persisted_sequence(
                task_id,
                trace_dir,
            ),
        )
        return RunManager(_ObservedCompletingRunner(settings), event_broker=broker)

    task_id = ""
    with _auth_client(
            settings=settings,
            task_executor=AssessmentTaskExecutor(
                state_database=settings.state_database,
                reports_directory=settings.reports_directory,
            ),
            run_manager=make_manager(),
    ) as client:
        task_id = client.post(
            "/api/assessment-tasks",
            json=_task_payload(),
        ).json()["task_id"]
        client.post(f"/api/assessment-tasks/{task_id}/run")
        _wait_for_run_state(client, task_id, "succeeded")

    # 模拟服务重启：全新的 broker / RunManager / executor，事件文件保留。
    with _auth_client(
            settings=settings,
            task_executor=AssessmentTaskExecutor(
                state_database=settings.state_database,
                reports_directory=settings.reports_directory,
            ),
            run_manager=make_manager(),
    ) as client:
        replay = client.get(f"/api/assessment-tasks/{task_id}/events")
        partial = client.get(
            f"/api/assessment-tasks/{task_id}/events",
            headers={"Last-Event-ID": f"{task_id}:1"},
        )

    assert "event: run.queued" in replay.text
    assert "event: business.phase_changed" in replay.text
    assert "event: run.succeeded" in replay.text
    # Last-Event-ID 过滤在文件回放路径同样生效。
    assert "event: run.queued" not in partial.text
    assert "event: run.started" in partial.text
