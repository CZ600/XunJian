"""MCP server 处理函数的行为测试（临时状态库 + 假 runner）。"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest

from xunjianagent.api.run_manager import RunManager
from xunjianagent.api.settings import ApiSettings
from xunjianagent.mcp_server import handlers
from xunjianagent.mcp_server.handlers import McpToolError
from xunjianagent.mcp_server.runtime import McpRuntime
from xunjianagent.workflow import (
    AssessmentTaskExecutor,
    ComprehensiveJudgmentSubmission,
    ExecutionCondition,
    InquiryLikelihood,
    OverallRiskLevel,
    QuantitativeAssessmentView,
    QuantitativeFeatureContributionView,
    RiskHypothesisPhaseCompletion,
    TaskInterruptedError,
    WorkflowPhase,
)


class _InstantRunner:
    """立即成功返回的假 runner（不推进业务阶段）。"""

    def validate(self) -> None:
        return None

    def run(self, task_id: str, observe, check_cancelled, **_kwargs):
        check_cancelled()
        return None


class _BlockingRunner:
    """阻塞在事件上的假 runner，用于演练排队/并发/中断路径。"""

    def __init__(self) -> None:
        self.release = threading.Event()

    def validate(self) -> None:
        return None

    def run(self, task_id: str, observe, check_cancelled, **_kwargs) -> None:
        while not self.release.wait(timeout=0.05):
            check_cancelled()
        raise TaskInterruptedError("测试中断")


class _CloseHypothesisPhase:
    def run(self, task, submit) -> None:
        del task
        submit(RiskHypothesisPhaseCompletion("test"))  # type: ignore[operator]


class _SubmitJudgment:
    def run(self, task, submit) -> None:
        submit(  # type: ignore[operator]
            ComprehensiveJudgmentSubmission(
                reasoning="综合判断。",
                core_risk_point_ids=(),
                quantitative_consistency="量化评估与定性研判一致。",
                actor="test",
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


def _runtime(tmp_path: Path, runner) -> McpRuntime:
    settings = _settings(tmp_path)
    return McpRuntime(
        settings=settings,
        executor=AssessmentTaskExecutor(
            state_database=settings.state_database,
            reports_directory=settings.reports_directory,
        ),
        run_manager=RunManager(runner),
    )


def _wait_for_run_state(rt: McpRuntime, task_id: str, state: str, timeout: float = 5.0):
    deadline = time.monotonic() + timeout
    run = rt.run_manager.get(task_id)
    while time.monotonic() < deadline:
        run = rt.run_manager.get(task_id)
        if run is not None and run.state == state:
            return run
        time.sleep(0.02)
    raise AssertionError(f"运行未在 {timeout}s 内到达 {state}：{run}")


def test_create_start_status_roundtrip(tmp_path: Path) -> None:
    rt = _runtime(tmp_path, _InstantRunner())
    created = handlers.create_assessment_task(
        rt,
        company_code="000001.SZ",
        company_name="测试公司",
        risk_hypotheses=[
            {"hypothesis_id": "H1", "description": "收入确认激进"},
        ],
    )
    assert created["execution_condition"] == "ready"
    # 预设了风险假设的任务跳过自主生成，直接进入风险验证阶段。
    assert created["workflow_phase"] == "risk_verification"

    started = handlers.start_assessment_run(rt, created["task_id"])
    assert started["run"]["state"] in {"queued", "running", "succeeded"}

    _wait_for_run_state(rt, created["task_id"], "succeeded")
    status = handlers.get_assessment_status(rt, created["task_id"])
    assert status["run"]["state"] == "succeeded"
    # 假 runner 不推进业务阶段：阶段与业务条件保持创建时取值。
    assert status["workflow_phase"] == "risk_verification"
    assert status["execution_condition"] == "ready"
    assert status["report_available"] is False
    assert status["risk_hypotheses"]["total"] == 1

    listing = handlers.list_assessment_tasks(rt)
    assert listing["total"] == 1
    assert listing["items"][0]["company_code"] == "000001.SZ"


def test_create_rejects_malformed_hypotheses(tmp_path: Path) -> None:
    rt = _runtime(tmp_path, _InstantRunner())
    with pytest.raises(McpToolError, match="hypothesis_id"):
        handlers.create_assessment_task(
            rt,
            company_code="000001.SZ",
            company_name="测试公司",
            risk_hypotheses=[{"description": "缺少编号"}],
        )
    with pytest.raises(McpToolError, match="100"):
        handlers.create_assessment_task(
            rt,
            company_code="000001.SZ",
            company_name="测试公司",
            risk_hypotheses=[
                {"hypothesis_id": f"H{i}", "description": "x"} for i in range(101)
            ],
        )


def test_start_missing_task_reports_resource_error(tmp_path: Path) -> None:
    rt = _runtime(tmp_path, _InstantRunner())
    with pytest.raises(McpToolError, match="资源不存在"):
        handlers.start_assessment_run(rt, "TASK-ABSENT")


def test_interrupt_and_restart_leftover_hint(tmp_path: Path) -> None:
    runner = _BlockingRunner()
    rt = _runtime(tmp_path, runner)
    created = handlers.create_assessment_task(
        rt,
        company_code="000001.SZ",
        company_name="测试公司",
    )
    task_id = created["task_id"]

    handlers.start_assessment_run(rt, task_id)
    _wait_for_run_state(rt, task_id, "running")
    # 同一任务重复 start 会被运行管理器互斥拒绝。
    with pytest.raises(McpToolError, match="已经在执行"):
        handlers.start_assessment_run(rt, task_id)

    interrupted = handlers.interrupt_assessment_task(rt, task_id, reason="测试中断")
    assert interrupted["run"]["state"] == "interrupting"
    runner.release.set()
    _wait_for_run_state(rt, task_id, "interrupted")

    # 模拟进程重启：新 RunManager（无运行记录）+ 业务态停留在 RUNNING。
    rt.executor._storage.set_execution_condition(  # type: ignore[attr-defined]
        task_id,
        ExecutionCondition.RUNNING,
    )
    fresh = McpRuntime(
        settings=rt.settings,
        executor=rt.executor,
        run_manager=RunManager(_InstantRunner()),
    )
    status = handlers.get_assessment_status(fresh, task_id)
    assert status["run"] is None
    assert status["execution_condition"] == "running"
    assert "retry_assessment_task" in status["hint"]

    retried = handlers.retry_assessment_task(fresh, task_id)
    assert retried["run"]["state"] in {"queued", "running", "succeeded"}
    _wait_for_run_state(fresh, task_id, "succeeded")


def test_retry_rejects_ready_task(tmp_path: Path) -> None:
    rt = _runtime(tmp_path, _InstantRunner())
    created = handlers.create_assessment_task(
        rt,
        company_code="000001.SZ",
        company_name="测试公司",
    )
    with pytest.raises(McpToolError, match="retryable_failure"):
        handlers.retry_assessment_task(rt, created["task_id"])


def test_report_requires_completion(tmp_path: Path) -> None:
    rt = _runtime(tmp_path, _InstantRunner())
    created = handlers.create_assessment_task(
        rt,
        company_code="000001.SZ",
        company_name="测试公司",
    )
    with pytest.raises(McpToolError, match="研判报告尚未生成"):
        handlers.get_assessment_report(rt, created["task_id"])


def test_report_markdown_after_completion(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    executor = AssessmentTaskExecutor(
        state_database=settings.state_database,
        reports_directory=settings.reports_directory,
        risk_hypothesis_runner=_CloseHypothesisPhase(),
        report_generation_runner=_SubmitJudgment(),
    )
    rt = McpRuntime(
        settings=settings,
        executor=executor,
        run_manager=RunManager(_InstantRunner()),
    )
    created = handlers.create_assessment_task(
        rt,
        company_code="000001.SZ",
        company_name="测试公司",
        benchmark_year=2024,
    )
    task_id = created["task_id"]
    executor._storage.save_quantitative_assessment(  # type: ignore[attr-defined]
        task_id,
        QuantitativeAssessmentView(
            report_type="年报",
            probability=0.7314,
            threshold=0.5,
            prediction=1,
            top_features=(
                QuantitativeFeatureContributionView(
                    rank=1,
                    feature="f_receivable_ratio",
                    gain=0.21,
                    split=0.0,
                    cn_name="应收账款占比",
                    meaning="应收账款占总资产比例",
                ),
            ),
            benchmark_date="2024-04-30",
        ),
    )

    completed = executor.run_to_completion(task_id)
    assert completed.workflow_phase is WorkflowPhase.COMPLETED

    report = handlers.get_assessment_report(rt, task_id)
    assert "询鉴研判报告：测试公司（000001.SZ）" in report
    assert "综合研判" in report
    assert "问询可能性" in report
    assert "综合判断。" in report
    assert "定量评估" in report
    assert "73.14%" in report
    assert "应收账款占比" in report
    assert "Web UI" in report
