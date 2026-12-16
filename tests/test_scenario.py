from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from agentscope.event import ToolResultEndEvent
from agentscope.message import ToolResultState
from pydantic import SecretStr
import pytest

from xunjianagent.config import ConfigurationError, RuntimeConfig
from xunjianagent.runtime_observation import RuntimeObservation
from xunjianagent.scenario import run_assessment
from xunjianagent.workflow import (
    AssessmentTaskView,
    FactClaimDraft,
    RiskHypothesisCompletion,
    RiskHypothesisInput,
    RiskPointStatus,
    RiskPointReviewSubmission,
    RiskPointSubmission,
    RiskVerificationCompletion,
    VerificationConclusionDraft,
    WorkflowStateError,
)
from tests.workflow_test_support import (
    historical_case,
    quantitative_assessment,
    source_citation,
    supported_review,
)


CASE_DATABASE = Path(__file__).parents[1] / "results.sqlite3"
def _skip_without_credentials() -> RuntimeConfig:
    try:
        return RuntimeConfig.from_env()
    except ConfigurationError:
        pytest.skip(
            "需要 XUNJIAN_OPENAI_BASE_URL、XUNJIAN_OPENAI_API_KEY "
            "和 XUNJIAN_MODEL_NAME",
        )



# ---- 离线：装配逻辑（脚本化 runner 注入，验证报告落盘到持久目录）----


class _ScriptedRiskRunner:
    """把所有 pending 风险推进到 provisionally_confirmed。"""

    def __init__(self, save_quantitative_assessment: Callable[..., None]) -> None:
        self._save_quantitative_assessment = save_quantitative_assessment

    def run(
        self,
        task: AssessmentTaskView,
        submit: Callable[[object], AssessmentTaskView],
    ) -> None:
        assert task.benchmark_year is not None
        self._save_quantitative_assessment(
            task.task_id,
            quantitative_assessment(
                benchmark_date=f"{task.benchmark_year}-12-31",
            ),
        )
        for hypothesis in task.risk_hypotheses:
            if hypothesis.status == "pending":
                submit(
                    RiskPointSubmission(
                        hypothesis_id=hypothesis.hypothesis_id,
                        risk_point_id=None,
                        target_status=RiskPointStatus.PROVISIONALLY_CONFIRMED,
                        risk_type=None,
                        actor="scripted_runner",
                        conclusion=VerificationConclusionDraft(
                            overview="脚本化风险点",
                            conclusion="脚本化结论。",
                            claims=(
                                FactClaimDraft(
                                    claim_id=f"CLAIM-{hypothesis.hypothesis_id}",
                                    statement="脚本化事实主张。",
                                ),
                            ),
                            citations=(source_citation(f"CLAIM-{hypothesis.hypothesis_id}"),),
                        ),
                    ),
                )
                submit(RiskHypothesisCompletion(hypothesis.hypothesis_id, "scripted_runner"))
        submit(RiskVerificationCompletion("scripted_runner"))


class _ScriptedEvidenceRunner:
    """把所有 provisionally_confirmed 风险推进到 accepted。"""

    def run(
        self,
        task: AssessmentTaskView,
        submit: Callable[[RiskPointReviewSubmission], AssessmentTaskView],
    ) -> None:
        for risk in task.risk_points:
            if risk.status == RiskPointStatus.PROVISIONALLY_CONFIRMED:
                submit(
                    RiskPointReviewSubmission(
                        risk_point_id=risk.risk_point_id,
                        expected_status=risk.status,
                        target_status=RiskPointStatus.ACCEPTED,
                        reason="脚本化采信。",
                        actor="scripted_runner",
                        fact_claim_reviews=(
                            supported_review(f"CLAIM-{risk.hypothesis_id}"),
                        ),
                        historical_cases=(historical_case(),),
                    ),
                )


class _ScriptedReportAgent:
    def __init__(self, name: str, toolkit: Any) -> None:
        self.name = name
        self._toolkit = toolkit
        self.state = SimpleNamespace(session_id="test-scripted-report")

    async def reply_stream(self, message: Any) -> Any:
        del message
        submit = await self._toolkit.get_tool("submit_comprehensive_judgment")
        await submit.call(
            reasoning="脚本化研判推理。",
            core_risk_point_ids=[],
            quantitative_consistency="量化评估与定性研判一致。",
        )
        yield ToolResultEndEvent(
            reply_id="reply-1",
            tool_call_id="tool-1",
            state=ToolResultState.SUCCESS,
        )


def _offline_run_assessment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> AssessmentTaskView:
    """用脚本化 runner/agent 替换真实模型，验证 scenario 的装配与持久化。"""

    config = RuntimeConfig(
        base_url="https://model.example/v1",
        api_key=SecretStr("test-only-secret"),
        model_name="test-model",
    )
    from xunjianagent.report_generation import LiveReportGenerationAgent as ReportAgent

    def fake_risk_agent(*args, **kwargs):  # noqa: ANN002, ANN003
        assert callable(kwargs["save_quantitative_assessment"])
        return _ScriptedRiskRunner(kwargs["save_quantitative_assessment"])

    def fake_evidence_agent(*args, **kwargs):  # noqa: ANN002, ANN003
        return _ScriptedEvidenceRunner()

    def fake_report_agent(*args, **kwargs):  # noqa: ANN002, ANN003
        assert "lgbm_model_dir" not in kwargs
        assert "lgbm_feature_csv_path" not in kwargs
        return ReportAgent(
            config=config,
            agent_factory=lambda **kw: _ScriptedReportAgent(
                kw["name"], kw["toolkit"],
            ),
        )

    monkeypatch.setattr(
        "xunjianagent.risk_verification.LiveRiskVerificationAgent",
        fake_risk_agent,
    )
    monkeypatch.setattr(
        "xunjianagent.evidence_tracing.LiveEvidenceTracingAgent",
        fake_evidence_agent,
    )
    monkeypatch.setattr(
        "xunjianagent.report_generation.LiveReportGenerationAgent",
        fake_report_agent,
    )

    return run_assessment(
        config,
        company_code="000038.SZ",
        company_name="测试公司",
        benchmark_year=2024,
        risk_hypotheses=[
            RiskHypothesisInput(
                hypothesis_id="RISK-SCENARIO-001",
                description="脚本化场景风险。",
            ),
        ],
        case_database_path=CASE_DATABASE,
        state_database=tmp_path / "workflow-state.sqlite3",
        reports_directory=tmp_path / "reports",
    )


def test_offline_run_assessment_defers_report_rendering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not CASE_DATABASE.is_file():
        pytest.skip("项目根目录的 results.sqlite3 不存在")

    task = _offline_run_assessment(tmp_path, monkeypatch)

    assert task.workflow_phase.value == "completed"
    assert task.comprehensive_judgment is not None
    assert not (tmp_path / "reports").exists()
    # 状态库持久保留。
    assert (tmp_path / "workflow-state.sqlite3").is_file()
    # 综合研判结论已随报告阶段落库。
    assert task.comprehensive_judgment is not None
    assert task.comprehensive_judgment.reasoning == "脚本化研判推理。"
    # 终态全部收敛。
    assert all(
        risk.status.value in {"accepted", "discarded"} for risk in task.risk_points
    )
