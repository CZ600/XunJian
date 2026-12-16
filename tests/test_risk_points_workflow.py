from __future__ import annotations

from collections.abc import Callable
import json
from pathlib import Path
from typing import Any, cast

import pytest

from xunjianagent.workflow import (
    AssessmentTaskExecutor,
    AssessmentTaskView,
    ComprehensiveJudgmentSubmission,
    FactClaimDraft,
    HypothesisStatus,
    RiskHypothesisCompletion,
    RiskHypothesisDiscard,
    RiskHypothesisInput,
    RiskPointReviewSubmission,
    RiskPointStatus,
    RiskPointSubmission,
    RiskVerificationCommand,
    RiskVerificationCompletion,
    VerificationConclusionDraft,
    WorkflowPhase,
    WorkflowStateError,
)
from tests.workflow_test_support import (
    historical_case,
    quantitative_assessment,
    source_citation,
    supported_review,
)
from xunjianagent.sources.toc_index import TocIndexTool
from xunjianagent.tools.context import RiskSourceAccess, tool_context
from xunjianagent.tools.risk_submission import submit_risk_point
from xunjianagent.api.serializers import serialize_task


def _make_toc_tool() -> "TocIndexTool":
    """构造含两个章节的内容项工具，覆盖已读与未读选择器。"""
    from xunjianagent.sources.toc_index import TocEntry, _IndexRecord
    from xunjianagent.sources.mineru_db import ContentBlock

    entry = TocEntry(
        entry_id="SRC-READ",
        level=1,
        title="测试来源",
        page_actual=1,
        page_nominal=None,
        item_index_start=0,
        item_index_end=2,
    )
    unread = TocEntry(
        entry_id="SRC-UNREAD",
        level=1,
        title="未读来源",
        page_actual=2,
        page_nominal=None,
        item_index_start=2,
        item_index_end=4,
    )
    return TocIndexTool([
        _IndexRecord(
            company_code="000001.SZ",
            fiscal_year=2024,
            document_ref="annual.pdf",
            toc_entries=(entry, unread),
            account_items=(),
            doc_type="annual_report",
            doc_id="annual",
            content_blocks=(
                ContentBlock(0, 0, "text", "测试来源", 1),
                ContentBlock(1, 0, "text", "公司材料原文", None),
                ContentBlock(2, 1, "text", "未读来源", 1),
                ContentBlock(3, 1, "text", "未读材料原文", None),
            ),
        ),
    ])


def _conclusion(overview: str, conclusion: str) -> VerificationConclusionDraft:
    claim_id = f"CLAIM-{overview}"
    return VerificationConclusionDraft(
        overview=overview,
        conclusion=conclusion,
        claims=(FactClaimDraft(claim_id, "公司材料支持该项判断。"),),
        citations=(source_citation(claim_id),),
    )


class _SplitHypothesisRunner:
    def run(
        self,
        task: AssessmentTaskView,
        submit: Callable[[RiskVerificationCommand], AssessmentTaskView],
    ) -> None:
        first, second = task.risk_hypotheses
        submit(
            RiskPointSubmission(
                hypothesis_id=first.hypothesis_id,
                risk_point_id=None,
                target_status=RiskPointStatus.PROVISIONALLY_CONFIRMED,
                risk_type=None,
                actor="risk_verification_test",
                conclusion=_conclusion("资金占用", "关联方往来形成资金占用风险。"),
            ),
        )
        submit(
            RiskPointSubmission(
                hypothesis_id=first.hypothesis_id,
                risk_point_id=None,
                target_status=RiskPointStatus.PROVISIONALLY_CONFIRMED,
                risk_type="治理风险",
                actor="risk_verification_test",
                conclusion=_conclusion("审批缺失", "关联交易审批程序存在缺口。"),
            ),
        )
        submit(RiskHypothesisCompletion(first.hypothesis_id, "risk_verification_test"))
        submit(
            RiskHypothesisDiscard(
                second.hypothesis_id,
                "公司原文与该假设相反。",
                "risk_verification_test",
            ),
        )
        submit(RiskVerificationCompletion("risk_verification_test"))


def test_risk_verification_separates_hypotheses_and_risk_points(
    tmp_path: Path,
) -> None:
    executor = AssessmentTaskExecutor(
        state_database=tmp_path / "workflow.sqlite3",
        reports_directory=tmp_path / "reports",
        risk_verification_runner=_SplitHypothesisRunner(),
    )
    created = executor.create_task(
        company_code="000001.SZ",
        company_name="测试公司",
        risk_hypotheses=[
            RiskHypothesisInput("HYP-001", "关联方往来是否异常", "资金风险", "待核验"),
            RiskHypothesisInput("HYP-002", "收入是否提前确认", "收入风险", "待核验"),
        ],
    )

    verified = executor.run_next(created.task_id)

    assert verified.workflow_phase == WorkflowPhase.EVIDENCE_TRACING
    assert [item.status for item in verified.risk_hypotheses] == [
        HypothesisStatus.PROCESSED,
        HypothesisStatus.DISCARDED,
    ]
    assert verified.risk_hypotheses[1].discard_reason == "公司原文与该假设相反。"
    assert len(verified.risk_points) == 2
    assert {item.hypothesis_id for item in verified.risk_points} == {"HYP-001"}
    assert [item.conclusions[-1].overview for item in verified.risk_points] == [
        "资金占用",
        "审批缺失",
    ]
    assert [item.conclusions[-1].conclusion for item in verified.risk_points] == [
        "关联方往来形成资金占用风险。",
        "关联交易审批程序存在缺口。",
    ]


class _ReturnAndReviseVerificationRunner:
    def run(
        self,
        task: AssessmentTaskView,
        submit: Callable[[RiskVerificationCommand], AssessmentTaskView],
    ) -> None:
        if not task.risk_points:
            hypothesis = task.risk_hypotheses[0]
            submit(
                RiskPointSubmission(
                    hypothesis.hypothesis_id,
                    None,
                    RiskPointStatus.PROVISIONALLY_CONFIRMED,
                    None,
                    "risk_verification_test",
                    _conclusion("初版概述", "初版验证结论。"),
                ),
            )
            submit(
                RiskHypothesisCompletion(
                    hypothesis.hypothesis_id,
                    "risk_verification_test",
                ),
            )
        else:
            point = task.risk_points[0]
            submit(
                RiskPointSubmission(
                    None,
                    point.risk_point_id,
                    RiskPointStatus.PROVISIONALLY_CONFIRMED,
                    None,
                    "risk_verification_test",
                    _conclusion("修订概述", "修订后的验证结论。"),
                ),
            )
        submit(RiskVerificationCompletion("risk_verification_test"))


class _ReturnThenAcceptEvidenceRunner:
    def run(self, task: AssessmentTaskView, submit: Callable[..., object]) -> None:
        point = next(
            item for item in task.risk_points
            if item.status == RiskPointStatus.PROVISIONALLY_CONFIRMED
        )
        if len(point.conclusions) == 1:
            submit(
                RiskPointReviewSubmission(
                    point.risk_point_id,
                    RiskPointStatus.PROVISIONALLY_CONFIRMED,
                    RiskPointStatus.RETURNED,
                    "推理链复核：概述不够确定；修订要求：改写概述。",
                    "evidence_test",
                ),
            )
        else:
            submit(
                RiskPointReviewSubmission(
                    point.risk_point_id,
                    RiskPointStatus.PROVISIONALLY_CONFIRMED,
                    RiskPointStatus.ACCEPTED,
                    "推理链复核：当前结论成立。",
                    "evidence_test",
                    fact_claim_reviews=tuple(
                        supported_review(claim.claim_id)
                        for claim in point.conclusions[-1].claims
                    ),
                    historical_cases=(historical_case(),),
                ),
            )


class _FinalReportRunner:
    def run(self, task: AssessmentTaskView, submit: Callable[..., object]) -> None:
        submit(
            ComprehensiveJudgmentSubmission(
                "风险点已完成独立复核。",
                (task.risk_points[0].risk_point_id,),
                "量化评估与定性研判一致。",
                "report_test",
            ),
        )


def test_returned_risk_point_appends_a_new_conclusion_version(
    tmp_path: Path,
) -> None:
    executor = AssessmentTaskExecutor(
        state_database=tmp_path / "workflow.sqlite3",
        reports_directory=tmp_path / "reports",
        risk_verification_runner=_ReturnAndReviseVerificationRunner(),
        evidence_tracing_runner=_ReturnThenAcceptEvidenceRunner(),
        report_generation_runner=_FinalReportRunner(),
    )
    created = executor.create_task(
        company_code="000001.SZ",
        company_name="测试公司",
        risk_hypotheses=[RiskHypothesisInput("HYP-001", "待核验题目", "治理风险")],
        benchmark_year=2024,
    )
    executor._storage.save_quantitative_assessment(  # type: ignore[attr-defined]
        created.task_id,
        quantitative_assessment(),
    )

    completed = executor.run_to_completion(created.task_id)

    point = completed.risk_points[0]
    assert completed.workflow_phase == WorkflowPhase.COMPLETED
    assert point.status == RiskPointStatus.ACCEPTED
    assert [item.overview for item in point.conclusions] == ["初版概述", "修订概述"]
    assert [item.conclusion for item in point.conclusions] == [
        "初版验证结论。",
        "修订后的验证结论。",
    ]


def test_submit_risk_point_returns_actionable_failure_for_invalid_mode(
    tmp_path: Path,
) -> None:
    executor = AssessmentTaskExecutor(
        state_database=tmp_path / "workflow.sqlite3",
        reports_directory=tmp_path / "reports",
    )
    task = executor.create_task(
        company_code="000001.SZ",
        company_name="测试公司",
        risk_hypotheses=[RiskHypothesisInput("HYP-001", "待核验题目")],
    )
    with tool_context(
        task=task,
        launch_had_required_work=True,
        actor="tool_test",
    ):
        result = submit_risk_point(
            overview="无效提交",
            conclusion="定位参数冲突。",
            claims=[],
            company_citations=[],
            hypothesis_id="HYP-001",
            risk_point_id="RP-OTHER-TASK",
        )

    assert result.state.value == "error"
    message = result.content[0].text
    assert "不能同时传入" in message
    assert "修正后重试" in message


def test_submit_risk_point_returns_all_independent_validation_errors_atomically(
    tmp_path: Path,
) -> None:
    """一次提交聚合可独立确定的错误，并且失败不写入任何业务对象。"""

    toc_index = _make_toc_tool()
    executor = AssessmentTaskExecutor(
        state_database=tmp_path / "workflow.sqlite3",
        reports_directory=tmp_path / "reports",
    )
    task = executor.create_task(
        company_code="000001.SZ",
        company_name="测试公司",
        risk_hypotheses=[
            RiskHypothesisInput("HYP-001", "待核验题目", "财务风险"),
        ],
    )
    access = RiskSourceAccess(risk_scoped=False)
    with tool_context(
        task=task,
        launch_had_required_work=True,
        actor="tool_test",
        toc_index=toc_index,
        risk_source_access=access,
    ):
        from xunjianagent.tools.toc_sources import read_section_text

        read_section_text(["SRC-READ"])
        result = submit_risk_point(
            overview="待提交风险点",
            conclusion="结论中包含两个独立事实主张。",
            claims=[
                {"claim_id": "CLAIM-1", "statement": "第一个事实。"},
                {"claim_id": "CLAIM-2", "statement": "第二个事实。"},
            ],
            company_citations=[
                {
                    "claim_id": "CLAIM-1",
                    "entry_id": "SRC-UNREAD",
                    "item_no": 1,
                    "purpose": "support",
                },
                {
                    "claim_id": "CLAIM-2",
                    "entry_id": "SRC-READ",
                    "item_no": 99,
                    "purpose": "support",
                },
            ],
            hypothesis_id="HYP-001",
            risk_type="不存在的二级标签",
        )

    payload = json.loads(result.content[0].text)
    assert result.state.value == "error"
    assert payload["ok"] is False
    assert [error["type"] for error in payload["errors"]] == [
        "invalid_risk_type",
        "source_not_read",
        "company_item_not_found",
    ]
    assert [error["path"] for error in payload["errors"]] == [
        "risk_type",
        "company_citations[0].entry_id",
        "company_citations[1].item_no",
    ]
    assert "请按提示修正后重试" in payload["message"]

    unchanged = executor.get_task(task.task_id)
    assert unchanged.revision == task.revision
    assert unchanged.risk_points == ()


def test_submit_risk_point_reports_invalid_citation_container_as_root_cause(
    tmp_path: Path,
) -> None:
    executor = AssessmentTaskExecutor(
        state_database=tmp_path / "workflow.sqlite3",
        reports_directory=tmp_path / "reports",
    )
    task = executor.create_task(
        company_code="000001.SZ",
        company_name="测试公司",
        risk_hypotheses=[
            RiskHypothesisInput("HYP-001", "待核验题目", "预置风险"),
        ],
    )

    with tool_context(
        task=task,
        launch_had_required_work=True,
        actor="tool_test",
    ):
        result = submit_risk_point(
            overview="待提交风险点",
            conclusion="结论中包含一个事实主张。",
            claims=[{"claim_id": "CLAIM-1", "statement": "事实。"}],
            company_citations=cast(Any, None),
            hypothesis_id="HYP-001",
        )

    payload = json.loads(result.content[0].text)
    assert result.state.value == "error"
    assert [error["type"] for error in payload["errors"]] == [
        "citations_invalid",
    ]

    unchanged = executor.get_task(task.task_id)
    assert unchanged.revision == task.revision
    assert unchanged.risk_points == ()


def test_submit_risk_point_suppresses_derived_errors_for_invalid_claims(
    tmp_path: Path,
) -> None:
    executor = AssessmentTaskExecutor(
        state_database=tmp_path / "workflow.sqlite3",
        reports_directory=tmp_path / "reports",
    )
    task = executor.create_task(
        company_code="000001.SZ",
        company_name="测试公司",
        risk_hypotheses=[
            RiskHypothesisInput("HYP-001", "待核验题目", "预置风险"),
        ],
    )

    with tool_context(
        task=task,
        launch_had_required_work=True,
        actor="tool_test",
    ):
        result = submit_risk_point(
            overview="待提交风险点",
            conclusion="结论中包含多个事实主张。",
            claims=[
                {"claim_id": "CLAIM-BROKEN", "statement": ""},
                {"claim_id": "CLAIM-VALID", "statement": "事实。"},
            ],
            company_citations=[
                {
                    "claim_id": "CLAIM-BROKEN",
                    "entry_id": "",
                    "item_no": 0,
                    "purpose": "support",
                },
            ],
            hypothesis_id="HYP-001",
        )

    payload = json.loads(result.content[0].text)
    assert result.state.value == "error"
    assert [error["type"] for error in payload["errors"]] == [
        "claim_statement_required",
        "citation_entry_id_required",
        "citation_item_no_invalid",
        "claim_without_citation",
    ]
    assert [error["path"] for error in payload["errors"]] == [
        "claims[0].statement",
        "company_citations[0].entry_id",
        "company_citations[0].item_no",
        "claims[1].claim_id",
    ]

    unchanged = executor.get_task(task.task_id)
    assert unchanged.revision == task.revision
    assert unchanged.risk_points == ()


def test_submit_risk_point_points_missing_citations_to_each_claim(
    tmp_path: Path,
) -> None:
    executor = AssessmentTaskExecutor(
        state_database=tmp_path / "workflow.sqlite3",
        reports_directory=tmp_path / "reports",
    )
    task = executor.create_task(
        company_code="000001.SZ",
        company_name="测试公司",
        risk_hypotheses=[
            RiskHypothesisInput("HYP-001", "待核验题目", "预置风险"),
        ],
    )

    with tool_context(
        task=task,
        launch_had_required_work=True,
        actor="tool_test",
    ):
        result = submit_risk_point(
            overview="待提交风险点",
            conclusion="结论中包含两个事实主张。",
            claims=[
                {"claim_id": "CLAIM-1", "statement": "事实一。"},
                {"claim_id": "CLAIM-2", "statement": "事实二。"},
            ],
            company_citations=[],
            hypothesis_id="HYP-001",
        )

    payload = json.loads(result.content[0].text)
    assert result.state.value == "error"
    assert [error["type"] for error in payload["errors"]] == [
        "claim_without_citation",
        "claim_without_citation",
    ]
    assert [error["path"] for error in payload["errors"]] == [
        "claims[0].claim_id",
        "claims[1].claim_id",
    ]


def test_submit_risk_point_suppresses_coverage_for_unattributed_citation(
    tmp_path: Path,
) -> None:
    executor = AssessmentTaskExecutor(
        state_database=tmp_path / "workflow.sqlite3",
        reports_directory=tmp_path / "reports",
    )
    task = executor.create_task(
        company_code="000001.SZ",
        company_name="测试公司",
        risk_hypotheses=[
            RiskHypothesisInput("HYP-001", "待核验题目", "预置风险"),
        ],
    )

    with tool_context(
        task=task,
        launch_had_required_work=True,
        actor="tool_test",
    ):
        result = submit_risk_point(
            overview="待提交风险点",
            conclusion="结论中包含两个事实主张。",
            claims=[
                {"claim_id": "CLAIM-1", "statement": "事实一。"},
                {"claim_id": "CLAIM-2", "statement": "事实二。"},
            ],
            company_citations=[
                {
                    "source_id": "SRC-UNKNOWN",
                    "quote": "无法归属的引文。",
                    "purpose": "support",
                },
            ],
            hypothesis_id="HYP-001",
        )

    payload = json.loads(result.content[0].text)
    assert result.state.value == "error"
    assert [error["type"] for error in payload["errors"]] == [
        "citation_claim_id_required",
    ]
    assert [error["path"] for error in payload["errors"]] == [
        "company_citations[0].claim_id",
    ]


def test_submit_risk_point_suppresses_missing_support_behind_failed_support_citation(
    tmp_path: Path,
) -> None:
    toc_index = _make_toc_tool()
    executor = AssessmentTaskExecutor(
        state_database=tmp_path / "workflow.sqlite3",
        reports_directory=tmp_path / "reports",
    )
    task = executor.create_task(
        company_code="000001.SZ",
        company_name="测试公司",
        risk_hypotheses=[
            RiskHypothesisInput("HYP-001", "待核验题目", "预置风险"),
        ],
    )
    access = RiskSourceAccess(risk_scoped=False)
    with tool_context(
        task=task,
        launch_had_required_work=True,
        actor="tool_test",
        toc_index=toc_index,
        risk_source_access=access,
    ):
        from xunjianagent.tools.toc_sources import read_section_text

        read_section_text(["SRC-READ"])
        result = submit_risk_point(
            overview="待提交风险点",
            conclusion="结论中包含一个事实主张。",
            claims=[{"claim_id": "CLAIM-1", "statement": "事实。"}],
            company_citations=[
                {
                    "claim_id": "CLAIM-1",
                    "entry_id": "",
                    "item_no": 0,
                    "purpose": "support",
                },
                {
                    "claim_id": "CLAIM-1",
                    "entry_id": "SRC-READ",
                    "item_no": 1,
                    "purpose": "background",
                },
            ],
            hypothesis_id="HYP-001",
        )

    payload = json.loads(result.content[0].text)
    assert result.state.value == "error"
    assert [error["type"] for error in payload["errors"]] == [
        "citation_entry_id_required",
        "citation_item_no_invalid",
    ]
    assert [error["path"] for error in payload["errors"]] == [
        "company_citations[0].entry_id",
        "company_citations[0].item_no",
    ]


def test_submit_risk_point_rejects_autonomous_submission_without_required_work(
    tmp_path: Path,
) -> None:
    executor = AssessmentTaskExecutor(
        state_database=tmp_path / "workflow.sqlite3",
        reports_directory=tmp_path / "reports",
    )
    task = executor.create_task(
        company_code="000001.SZ",
        company_name="测试公司",
        risk_hypotheses=[],
    )
    with tool_context(
        task=task,
        launch_had_required_work=False,
        actor="tool_test",
    ):
        result = submit_risk_point(
            overview="越界自主提交",
            conclusion="本次启动没有必处理对象。",
            claims=[],
            company_citations=[],
            risk_type="治理风险",
        )

    assert result.state.value == "error"
    message = result.content[0].text
    assert "本次启动时没有待处理假设或已打回风险点" in message
    assert "修正后重试" in message


def test_submit_risk_point_does_not_reveal_cross_task_hypothesis(
    tmp_path: Path,
) -> None:
    executor = AssessmentTaskExecutor(
        state_database=tmp_path / "workflow.sqlite3",
        reports_directory=tmp_path / "reports",
    )
    task = executor.create_task(
        company_code="000001.SZ",
        company_name="测试公司",
        risk_hypotheses=[RiskHypothesisInput("HYP-LOCAL", "本任务题目")],
    )
    executor.create_task(
        company_code="000002.SZ",
        company_name="另一公司",
        risk_hypotheses=[RiskHypothesisInput("HYP-OTHER", "其他任务题目")],
    )

    def submit_with(hypothesis_id: str) -> str:
        with tool_context(
            task=task,
            launch_had_required_work=True,
            actor="tool_test",
        ):
            result = submit_risk_point(
                overview="不可处理",
                conclusion="不应泄露对象是否存在。",
                claims=[],
                company_citations=[],
                hypothesis_id=hypothesis_id,
            )
        assert result.state.value == "error"
        return result.content[0].text

    assert submit_with("HYP-OTHER") == submit_with("HYP-NOT-EXISTS")


def test_task_api_contract_separates_hypotheses_and_risk_points(
    tmp_path: Path,
) -> None:
    executor = AssessmentTaskExecutor(
        state_database=tmp_path / "workflow.sqlite3",
        reports_directory=tmp_path / "reports",
        risk_verification_runner=_SplitHypothesisRunner(),
    )
    created = executor.create_task(
        company_code="000001.SZ",
        company_name="测试公司",
        risk_hypotheses=[
            RiskHypothesisInput("HYP-001", "题目一", "资金风险"),
            RiskHypothesisInput("HYP-002", "题目二", "收入风险"),
        ],
    )
    payload = serialize_task(executor.run_next(created.task_id)).model_dump(
        mode="json",
    )

    assert "risks" not in payload
    assert payload["risk_hypotheses"][0]["hypothesis_id"] == "HYP-001"
    assert payload["risk_points"][0]["risk_point_id"].startswith("RP-")
    conclusion = payload["risk_points"][0]["conclusions"][0]
    assert conclusion["overview"] == "资金占用"
    assert conclusion["conclusion"] == "关联方往来形成资金占用风险。"
    assert "summary" not in conclusion


def test_risk_point_type_defaults_overrides_and_cross_task_isolation(
    tmp_path: Path,
) -> None:
    executor = AssessmentTaskExecutor(
        state_database=tmp_path / "workflow.sqlite3",
        reports_directory=tmp_path / "reports",
    )
    first = executor.create_task(
        company_code="000001.SZ",
        company_name="测试公司",
        risk_hypotheses=[RiskHypothesisInput("HYP-001", "题目", "原类型")],
    )
    other = executor.create_task(
        company_code="000002.SZ",
        company_name="另一公司",
        risk_hypotheses=[RiskHypothesisInput("HYP-OTHER", "其他题目")],
    )

    executor._storage.commit_risk_point_submission(
        task=first,
        submission=RiskPointSubmission(
            "HYP-001", None, RiskPointStatus.PROVISIONALLY_CONFIRMED,
            None, "test", _conclusion("默认类型", "结论。"),
        ),
    )
    assert executor.get_task(first.task_id).risk_points[0].risk_type == "原类型"
    first = executor.get_task(first.task_id)
    with pytest.raises(WorkflowStateError, match="不可处理该风险假设"):
        executor._storage.commit_risk_point_submission(
            task=first,
            submission=RiskPointSubmission(
                "HYP-OTHER", None, RiskPointStatus.PROVISIONALLY_CONFIRMED,
                "覆盖类型", "test", _conclusion("越权", "结论。"),
            ),
        )
    assert other.risk_points == ()


def test_autonomous_submission_requires_type_and_returned_point_can_be_discarded(
    tmp_path: Path,
) -> None:
    executor = AssessmentTaskExecutor(
        state_database=tmp_path / "workflow.sqlite3",
        reports_directory=tmp_path / "reports",
    )
    task = executor.create_task(
        company_code="000001.SZ",
        company_name="测试公司",
        risk_hypotheses=[RiskHypothesisInput("HYP-001", "题目")],
    )
    with pytest.raises(WorkflowStateError, match="必须填写 risk_type"):
        executor._storage.commit_risk_point_submission(
            task=task,
            submission=RiskPointSubmission(
                None, None, RiskPointStatus.PROVISIONALLY_CONFIRMED,
                None, "test", _conclusion("自主风险", "结论。"),
            ),
        )
    executor._storage.commit_risk_point_submission(
        task=task,
        submission=RiskPointSubmission(
            "HYP-001", None, RiskPointStatus.PROVISIONALLY_CONFIRMED,
            "初始类型", "test", _conclusion("初版", "初版结论。"),
        ),
    )
    current = executor.get_task(task.task_id)
    point = current.risk_points[0]
    executor._storage.commit_risk_point_review(
        task=current,
        submission=RiskPointReviewSubmission(
            point.risk_point_id,
            RiskPointStatus.PROVISIONALLY_CONFIRMED,
            RiskPointStatus.RETURNED,
            "需要修订。",
            "test",
        ),
        target_phase=WorkflowPhase.RISK_VERIFICATION,
    )
    returned = executor.get_task(task.task_id)
    executor._storage.commit_risk_point_submission(
        task=returned,
        submission=RiskPointSubmission(
            None, point.risk_point_id, RiskPointStatus.DISCARDED,
            "覆盖类型", "test", _conclusion("终版", "不足以形成风险。"),
            expected_conclusion_version=1,
        ),
    )
    discarded = executor.get_task(task.task_id).risk_points[0]
    assert discarded.status is RiskPointStatus.DISCARDED
    assert discarded.risk_type == "覆盖类型"
    assert [item.version for item in discarded.conclusions] == [1, 2]
