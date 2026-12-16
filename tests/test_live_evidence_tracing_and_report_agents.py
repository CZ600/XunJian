from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from agentscope.message import AssistantMsg
from agentscope.event import ToolResultEndEvent
from agentscope.message import ToolResultState
from agentscope.tool import Toolkit
from pydantic import SecretStr
import pytest

from tests.case_library_fixture import create_case_library_database
from xunjianagent.config import ConfigurationError, RuntimeConfig
from xunjianagent.evidence_tracing import LiveEvidenceTracingAgent
from xunjianagent.report_generation import LiveReportGenerationAgent
from xunjianagent.sources import CaseLibraryTool
from xunjianagent.workflow import (
    AssessmentTaskExecutor,
    AssessmentTaskView,
    SourceCitationDraft,
    EvidencePurpose,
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
from xunjianagent.workflow.storage import SQLiteWorkflowStorage
from tests.workflow_test_support import quantitative_assessment, source_citation


CASE_DATABASE = Path(__file__).parents[1] / "results.sqlite3"


class _InitialRiskRunner:
    def run(
        self,
        task: AssessmentTaskView,
        submit: Callable[[object], AssessmentTaskView],
    ) -> None:
        hypothesis = next(item for item in task.risk_hypotheses if item.status == "pending")
        submit(
            RiskPointSubmission(
                hypothesis_id=hypothesis.hypothesis_id,
                risk_point_id=None,
                target_status=RiskPointStatus.PROVISIONALLY_CONFIRMED,
                risk_type=None,
                actor="risk_test_runner",
                conclusion=VerificationConclusionDraft(
                    overview=hypothesis.description[:40],
                    conclusion="公司材料结论需要独立证据溯源。",
                    claims=(
                        FactClaimDraft(
                            claim_id=f"CLAIM-{hypothesis.hypothesis_id}",
                            statement="公司经营现金流表现需要结合历史案例复核。",
                        ),
                    ),
                    citations=(source_citation(f"CLAIM-{hypothesis.hypothesis_id}"),),
                ),
            ),
        )
        submit(RiskHypothesisCompletion(hypothesis.hypothesis_id, "risk_test_runner"))
        if len([item for item in task.risk_hypotheses if item.status == "pending"]) == 1:
            submit(RiskVerificationCompletion("risk_test_runner"))


def _evidence_submission_input(
    risk: dict[str, Any],
    case_ref: int,
) -> dict[str, Any]:
    return {
        "risk_point_id": risk["risk_point_id"],
        "expected_status": "provisionally_confirmed",
        "target_status": "accepted",
        "review": {
            "reasoning_review": "结论未超出当前事实主张。",
            "revision_requirements": [],
        },
        "fact_claim_reviews": [
            {
                "claim_id": claim["claim_id"],
                "result": "supported",
            }
            for claim in risk["current_conclusion"]["claims"]
        ],
        "case_citations": [
            {
                "case_ref": case_ref,
            },
        ],
    }


class _ScriptedEvidenceAgent:
    def __init__(self, name: str, toolkit: Toolkit) -> None:
        self.name = name
        self._toolkit = toolkit
        self.state = SimpleNamespace(session_id="test-evidence-tracing")

    async def reply(self, message: Any) -> Any:
        payload = json.loads(message.content[0].text)
        risk = payload["risks"][0]
        schemas = await self._toolkit.get_tool_schemas()
        schemas_by_name = {
            item["function"]["name"]: item["function"]
            for item in schemas
        }
        assert {item["function"]["name"] for item in schemas} == {
            "search_similar_cases",
            "list_case_primary_categories",
            "list_case_secondary_categories",
            "find_case_candidates",
            "read_historical_case",
            "read_database_source",
            "submit_evidence_tracing",
        }
        assert (
            schemas_by_name["read_historical_case"]["parameters"]
            ["properties"]["case_ref"]["type"]
            == "integer"
        )
        assert (
            schemas_by_name["read_historical_case"]["parameters"]
            ["properties"]["case_ref"]["exclusiveMinimum"]
            == 0
        )
        assert (
            schemas_by_name["submit_evidence_tracing"]["parameters"]
            ["$defs"]["CaseCitationToolInput"]["properties"]["case_ref"]
            ["exclusiveMinimum"]
            == 0
        )
        # 提交工具不得接受 source_id——公司来源绑定只发生在风险验证阶段；
        # 只读回源工具 read_database_source 的 source_id 参数不在此列。
        assert (
            "source_id"
            not in json.dumps(
                schemas_by_name["submit_evidence_tracing"],
                ensure_ascii=False,
            )
        )

        list_primary: Any = await self._toolkit.get_tool(
            "list_case_primary_categories",
        )
        list_secondary: Any = await self._toolkit.get_tool(
            "list_case_secondary_categories",
        )
        find_cases: Any = await self._toolkit.get_tool(
            "find_case_candidates",
        )
        read_case: Any = await self._toolkit.get_tool(
            "read_historical_case",
        )
        submit: Any = await self._toolkit.get_tool(
            "submit_evidence_tracing",
        )
        assert all(
            tool is not None
            for tool in (
                list_primary,
                list_secondary,
                find_cases,
                read_case,
                submit,
            )
        )
        assert all(
            tool.is_concurrency_safe is False
            for tool in (list_primary, list_secondary, find_cases, read_case)
        )
        with pytest.raises(
            WorkflowStateError,
            match="必须先调用 find_case_candidates",
        ):
            await read_case.call(case_ref=1)
        assert set(payload) == {"risks"}
        assert "version" not in risk["current_conclusion"]
        assert "citations" not in risk["current_conclusion"]
        assert all("is_key" not in claim for claim in risk["current_conclusion"]["claims"])
        await list_primary.call()
        await list_secondary.call(primary_category="财务舞弊风险")
        candidates = await find_cases.call(
            primary_category="财务舞弊风险",
            secondary_category="收入与现金流严重背离",
            company_code="000038.SZ",
            limit=5,
        )
        candidate_payload = json.loads(candidates.content[0].text)
        assert set(candidate_payload[0]) == {
            "case_ref",
            "title",
            "performance",
            "industry",
        }
        assert candidate_payload[0]["industry"] == "广告"
        case_ref = candidate_payload[0]["case_ref"]
        assert case_ref == 1
        repeated_candidates = await find_cases.call(
            primary_category="财务舞弊风险",
            secondary_category="收入与现金流严重背离",
            company_code="000038.SZ",
            limit=5,
        )
        assert json.loads(repeated_candidates.content[0].text)[0][
            "case_ref"
        ] == 1
        new_candidates = await find_cases.call(
            primary_category="财务舞弊风险",
            secondary_category="商誉减值计提不充分",
            company_code="000038.SZ",
            limit=5,
        )
        assert [
            candidate["case_ref"]
            for candidate in json.loads(new_candidates.content[0].text)
        ] == [2, 3]
        for invalid_case_ref in (True, 0, -1, "1", 1.5):
            with pytest.raises(
                WorkflowStateError,
                match="无效的候选案例句柄",
            ):
                await read_case.call(case_ref=invalid_case_ref)
        with pytest.raises(
            WorkflowStateError,
            match=r"当前有效范围为 1\.\.3",
        ):
            await read_case.call(case_ref=99)
        with pytest.raises(WorkflowStateError, match="尚未读取"):
            await submit.call(**_evidence_submission_input(risk, case_ref))
        read_result = await read_case.call(case_ref=case_ref)
        assert set(json.loads(read_result.content[0].text)) == {
            "case_ref",
            "quoted_text",
        }
        for visible_risk in payload["risks"]:
            await submit.call(
                **_evidence_submission_input(visible_risk, case_ref),
            )
        return AssistantMsg(name=self.name, content="证据溯源已逐项提交。")


class _ScriptedReportAgent:
    def __init__(
        self,
        name: str,
        toolkit: Toolkit,
        payloads: list[dict[str, Any]],
    ) -> None:
        self.name = name
        self._toolkit = toolkit
        self._payloads = payloads
        self.state = SimpleNamespace(session_id="test-report-generation")

    async def reply_stream(self, message: Any) -> Any:
        schemas = await self._toolkit.get_tool_schemas()
        assert [schema["function"]["name"] for schema in schemas] == [
            "submit_comprehensive_judgment",
        ]
        payload = json.loads(message.content[0].text)
        self._payloads.append(payload)
        submit = await self._toolkit.get_tool("submit_comprehensive_judgment")
        assert submit is not None
        await submit.call(
            reasoning="两项已采信风险共同支撑综合判断。",
            core_risk_point_ids=[risk["risk_point_id"] for risk in payload["risks"]],
            quantitative_consistency="量化评估与定性研判一致。",
        )
        yield ToolResultEndEvent(
            reply_id="reply-1",
            tool_call_id="tool-1",
            state=ToolResultState.SUCCESS,
        )


def test_live_evidence_agent_uses_bound_sources_and_report_agent_is_read_only(
    tmp_path: Path,
) -> None:
    events: list[Any] = []
    report_payloads: list[dict[str, Any]] = []
    report_instances: list[_ScriptedReportAgent] = []
    config = RuntimeConfig(
        base_url="https://model.example/v1",
        api_key=SecretStr("test-only-secret"),
        model_name="test-model",
        lgbm_model_dir="C:/fake/lightgbm",
        lgbm_feature_csv_path="C:/fake/features.csv",
    )
    case_database = create_case_library_database(tmp_path / "cases.sqlite3")
    evidence_agent = LiveEvidenceTracingAgent(
        config=config,
        case_library=CaseLibraryTool(case_database),
        observe=events.append,
        agent_factory=lambda **kwargs: _ScriptedEvidenceAgent(
            kwargs["name"],
            kwargs["toolkit"],
        ),
    )
    report_agent = LiveReportGenerationAgent(
        config=config,
        observe=events.append,
        agent_factory=lambda **kwargs: _record_report_agent(
            report_instances,
            _ScriptedReportAgent(
                kwargs["name"],
                kwargs["toolkit"],
                report_payloads,
            ),
        ),
    )
    executor = AssessmentTaskExecutor(
        state_database=tmp_path / "workflow.sqlite3",
        reports_directory=tmp_path / "reports",
        risk_verification_runner=_InitialRiskRunner(),
        evidence_tracing_runner=evidence_agent,
        report_generation_runner=report_agent,
    )
    created = executor.create_task(
        company_code="000038.SZ",
        company_name="深圳大通实业股份有限公司",
        risk_hypotheses=[
            RiskHypothesisInput(
                hypothesis_id="RISK-LIVE-TRACE-001",
                description="经营现金流与盈利表现可能背离。",
            ),
            RiskHypothesisInput(
                hypothesis_id="RISK-LIVE-TRACE-002",
                description="商誉减值信息需要复核。",
            ),
        ],
        benchmark_report_type="年报",
        benchmark_year=2024,
    )
    SQLiteWorkflowStorage(tmp_path / "workflow.sqlite3").save_quantitative_assessment(
        created.task_id,
        quantitative_assessment(),
    )

    completed = executor.run_to_completion(created.task_id)

    assert completed.workflow_phase == "completed"
    assert all(point.status == "accepted" for point in completed.risk_points)
    conclusion = completed.risk_points[0].conclusions[0]
    assert len(conclusion.citations) == 1
    assert conclusion.historical_cases[0].source_id.startswith("case:")
    assert conclusion.historical_cases[0].locator.page_numbers == (7,)
    assert conclusion.fact_claim_reviews[0].result == "supported"
    accepted_reasons = [
        record.reason
        for record in completed.audit_records
        if record.event_type == "risk_point_state_changed"
        and record.to_code == "accepted"
    ]
    assert accepted_reasons
    assert all("修订要求" not in reason for reason in accepted_reasons)
    assert completed.comprehensive_judgment is not None
    assert not (tmp_path / "reports").exists()
    assert len(report_instances) == 1
    assert len(report_payloads) == 1
    assert len({risk["risk_point_id"] for risk in report_payloads[0]["risks"]}) == 2
    assert {
        risk["overview"]
        for risk in report_payloads[0]["risks"]
    } == {
        "经营现金流与盈利表现可能背离。",
        "商誉减值信息需要复核。",
    }
    assert {(event.category, event.name) for event in events} >= {
        ("agent_lifecycle", "agent_run_started"),
        ("agent_lifecycle", "agent_run_finished"),
        ("tool", "list_case_primary_categories"),
        ("tool", "list_case_secondary_categories"),
        ("tool", "find_case_candidates"),
        ("agent", "报告生成 Agent"),
    }
    lifecycle_finishes = [
        event for event in events if event.name == "agent_run_finished"
    ]
    assert {event.details["agent_name"] for event in lifecycle_finishes} == {
        "证据溯源主 Agent",
        "报告生成 Agent",
    }
    assert all(event.details["duration_seconds"] >= 0 for event in lifecycle_finishes)
    read_event = next(
        event
        for event in events
        if event.category == "tool" and event.name == "read_historical_case"
    )
    assert read_event.details["case_ref"] == 1
    assert read_event.details["source_id"].startswith("case:")
    assert "候选案例 1" in read_event.summary


def _record_report_agent(
    instances: list[_ScriptedReportAgent],
    agent: _ScriptedReportAgent,
) -> _ScriptedReportAgent:
    instances.append(agent)
    return agent
