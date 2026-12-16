"""研判工作流的 SQLite 持久化实现。"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from xunjianagent.workflow.types import (
    AgentStateRecovery,
    AgentStateRecoveryStatus,
    AssessmentTaskSummaryView,
    AssessmentTaskView,
    AuditRecord,
    ComprehensiveJudgmentSubmission,
    ComprehensiveJudgmentView,
    InquiryLikelihood,
    OverallRiskLevel,
    FactClaimReviewResult,
    FactClaimReviewView,
    HistoricalCaseView,
    HypothesisSubmissionAction,
    HypothesisSubmissionResult,
    SourceCitationView,
    SourceCitationDraft,
    EvidencePurpose,
    ExecutionCondition,
    FactClaimView,
    QuantitativeAssessmentView,
    QuantitativeFeatureContributionView,
    HypothesisSubmission,
    HypothesisStatus,
    RiskHypothesisCompletion,
    RiskHypothesisDiscard,
    RiskHypothesisSkip,
    RiskHypothesisView,
    RiskHypothesisInput,
    RiskPointReviewSubmission,
    RiskPointStatus,
    RiskPointSubmission,
    RiskPointSummaryView,
    RiskPointView,
    SourceKind,
    VerificationConclusionView,
    WorkflowPhase,
    WorkflowStateError,
)
from xunjianagent.sources import SourceLocator
from xunjianagent.risk_catalog import (
    entry_by_secondary_name,
    is_primary_category,
)
from xunjianagent.workflow.judgment import derive_comprehensive_judgment_levels


def _is_content_item_ledger_checkpoint(state_json: str) -> bool:
    """判断快照是否属于当前风险验证的内容项读取账本契约。

    并行风险验证作用域各自保存 AgentState，但业务修订号是任务级的：
    另一个作用域提交业务后，当前作用域的快照可能仍带有较早的全局修订号。
    内容项读取账本本身是作用域隔离且可安全恢复的，因此不能仅因全局修订号
    变化就丢弃这类快照；没有当前契约标记的旧快照仍按原规则视为过期。
    """

    try:
        payload = json.loads(state_json)
    except (TypeError, ValueError):
        return False
    return (
        isinstance(payload, dict)
        and payload.get("content_item_source_ledger_version") == 1
        and isinstance(payload.get("read_source_ids"), list)
        and isinstance(payload.get("company_entry_handle_registry"), dict)
        and payload["company_entry_handle_registry"].get(
            "runtime_handle_registry_version"
        ) == 1
    )


def _has_content_item_ledger_marker(state_json: str) -> bool:
    """识别风险验证账本快照，即使其新注册表字段缺失。"""

    try:
        payload = json.loads(state_json)
    except (TypeError, ValueError):
        return False
    return (
        isinstance(payload, dict)
        and payload.get("content_item_source_ledger_version") == 1
    )


def _resolve_risk_point_type(
    hypothesis_type: str,
    requested_type: str | None,
) -> str:
    """把一级假设形成的风险点归类到其下二级标签。"""

    requested = requested_type.strip() if requested_type else ""
    if not is_primary_category(hypothesis_type):
        # 存量二级/自由文本假设沿用历史默认行为。
        return requested or hypothesis_type

    # 兜底一级标签同时也是目录中的兜底二级标签。
    if hypothesis_type == "其他重大风险" and requested in {"", hypothesis_type}:
        return hypothesis_type
    if not requested:
        raise WorkflowStateError(
            "一级风险假设形成风险点时必须填写其下二级 risk_type",
        )
    entry = entry_by_secondary_name(requested)
    if entry is None or entry.get("primary_category") != hypothesis_type:
        raise WorkflowStateError(
            f"风险点 risk_type 必须是一级标签“{hypothesis_type}”下的有效二级标签",
        )
    return requested


class SQLiteWorkflowStorage:
    """隐藏工作流建表、读取和原子业务写入。"""

    def __init__(self, database: Path, *, read_only: bool = False) -> None:
        self._database = Path(database)
        self._read_only = read_only
        if read_only:
            if not self._database.is_file():
                raise FileNotFoundError(f"研判任务状态库不存在：{self._database}")
            with self._connection() as connection:
                self._ensure_compatible_schema(connection)
        else:
            self._database.parent.mkdir(parents=True, exist_ok=True)
            self._initialize()

    @classmethod
    def open_read_only(cls, database: Path) -> SQLiteWorkflowStorage:
        """打开只读状态库，不初始化、迁移或创建任何文件。"""

        return cls(database, read_only=True)

    def create_task(
        self,
        *,
        company_code: str,
        company_name: str,
        risk_hypotheses: list[RiskHypothesisInput],
        benchmark_report_type: str = "年报",
        benchmark_year: int | None = None,
    ) -> AssessmentTaskView:
        """创建新研判任务。

        risk_hypotheses 可以为空列表：空列表时起始阶段为 RISK_HYPOTHESIS，
        由风险假设 Agent 自主生成假设后进入 RISK_VERIFICATION。

        benchmark_report_type/benchmark_year：基准报告期（报告类型、披露年）。
        披露年与文档信息库索引年份同源；为 None 时任务不固化基准，
        由执行层读取时按文档库最新报告惰性回填。
        """
        task_id = f"TASK-{uuid4().hex.upper()}"
        # 空假设集合 → RISK_HYPOTHESIS 起步；非空 → 直接 RISK_VERIFICATION
        if not risk_hypotheses:
            initial_phase = WorkflowPhase.RISK_HYPOTHESIS
            reason_text = "创建研判任务（风险假设阶段空起步）。"
        else:
            initial_phase = WorkflowPhase.RISK_VERIFICATION
            reason_text = "为上市公司创建包含风险假设的研判任务。"

        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO assessment_tasks (
                    task_id, company_code, company_name, workflow_phase,
                    execution_condition, revision, report_path, created_at,
                    benchmark_report_type, benchmark_year
                ) VALUES (?, ?, ?, ?, ?, 0, NULL, ?, ?, ?)
                """,
                (
                    task_id,
                    company_code,
                    company_name,
                    initial_phase,
                    ExecutionCondition.READY,
                    _utc_now(),
                    benchmark_report_type,
                    benchmark_year,
                ),
            )
            connection.executemany(
                """
                INSERT INTO risk_hypotheses (
                    task_id, hypothesis_id, description, risk_type, reason,
                    status, discard_reason
                ) VALUES (?, ?, ?, ?, ?, ?, NULL)
                """,
                [
                    (
                        task_id,
                        risk.hypothesis_id,
                        risk.description,
                        risk.risk_type,
                        risk.reason,
                        HypothesisStatus.PENDING,
                    )
                    for risk in risk_hypotheses
                ],
            )
            self._append_audit(
                connection,
                task_id=task_id,
                event_type="task_created",
                object_id=task_id,
                from_code=None,
                to_code=initial_phase,
                reason=reason_text,
                actor="assessment_task_executor",
                revision=0,
            )
        return self.get_task(task_id)

    def create_projected_risk_point_task(
        self,
        *,
        source: AssessmentTaskView,
        workflow_phase: WorkflowPhase,
        risk_hypotheses: tuple[RiskHypothesisView, ...],
        risk_points: tuple[RiskPointView, ...],
        quantitative_assessments: tuple[QuantitativeAssessmentView, ...] = (),
    ) -> AssessmentTaskView:
        """以新任务身份复制风险假设、风险点及其结论，供开发阶段案例使用。"""

        task_id = f"TASK-{uuid4().hex.upper()}"
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO assessment_tasks (
                    task_id, company_code, company_name, workflow_phase,
                    execution_condition, revision, report_path, created_at,
                    benchmark_report_type, benchmark_year
                ) VALUES (?, ?, ?, ?, ?, 0, NULL, ?, ?, ?)
                """,
                (
                    task_id,
                    source.company_code,
                    source.company_name,
                    workflow_phase,
                    ExecutionCondition.READY,
                    _utc_now(),
                    source.benchmark_report_type,
                    source.benchmark_year,
                ),
            )
            connection.executemany(
                """
                INSERT INTO risk_hypotheses (
                    task_id, hypothesis_id, description, risk_type, reason,
                    status, discard_reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        task_id,
                        item.hypothesis_id,
                        item.description,
                        item.risk_type,
                        item.reason,
                        item.status,
                        item.discard_reason,
                    )
                    for item in risk_hypotheses
                ],
            )
            for point in risk_points:
                connection.execute(
                    """
                    INSERT INTO risk_points (
                        task_id, risk_point_id, hypothesis_id, risk_type, status
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        task_id,
                        point.risk_point_id,
                        point.hypothesis_id,
                        point.risk_type,
                        point.status,
                    ),
                )
                for conclusion in point.conclusions:
                    cursor = connection.execute(
                        """
                        INSERT INTO verification_conclusions (
                            task_id, risk_point_id, version, overview, conclusion,
                            created_at
                        ) VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            task_id,
                            point.risk_point_id,
                            conclusion.version,
                            conclusion.overview,
                            conclusion.conclusion,
                            _utc_now(),
                        ),
                    )
                    conclusion_id = cursor.lastrowid
                    assert conclusion_id is not None
                    connection.executemany(
                        """
                        INSERT INTO fact_claims (
                            task_id, conclusion_id, claim_id, statement
                        ) VALUES (?, ?, ?, ?)
                        """,
                        [
                            (task_id, conclusion_id, claim.claim_id, claim.statement)
                            for claim in conclusion.claims
                        ],
                    )
                    self._insert_citations(
                        connection,
                        task_id=task_id,
                        conclusion_id=conclusion_id,
                        citations=conclusion.citations,
                    )
                    connection.executemany(
                        """
                        INSERT INTO fact_claim_reviews (
                            task_id, conclusion_id, claim_id, result, explanation
                        ) VALUES (?, ?, ?, ?, ?)
                        """,
                        [
                            (
                                task_id,
                                conclusion_id,
                                review.claim_id,
                                review.result,
                                review.explanation,
                            )
                            for review in conclusion.fact_claim_reviews
                        ],
                    )
                    connection.executemany(
                        """
                        INSERT INTO historical_cases (
                            task_id, conclusion_id, source_id, title, locator,
                            quoted_text, content_fingerprint, similarity_note
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        [
                            (
                                task_id,
                                conclusion_id,
                                case.source_id,
                                case.title,
                                _encode_locator(case.locator),
                                case.quote,
                                case.content_fingerprint,
                                case.similarity_note,
                            )
                            for case in conclusion.historical_cases
                        ],
                    )
            for assessment in quantitative_assessments:
                connection.execute(
                    """
                    INSERT INTO quantitative_assessments (
                        task_id, report_type, probability, threshold, prediction,
                        top_features_json, benchmark_date, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        task_id,
                        assessment.report_type,
                        assessment.probability,
                        assessment.threshold,
                        assessment.prediction,
                        json.dumps(
                            [asdict(item) for item in assessment.top_features],
                            ensure_ascii=False,
                        ),
                        assessment.benchmark_date,
                        _utc_now(),
                    ),
                )
            self._append_audit(
                connection,
                task_id=task_id,
                event_type="stage_case_projected",
                object_id=task_id,
                from_code=source.task_id,
                to_code=workflow_phase,
                reason="从源任务投影隔离开发阶段案例。",
                actor="development_cli",
                revision=0,
            )
        return self.get_task(task_id)

    def get_task(self, task_id: str) -> AssessmentTaskView:
        with self._connection() as connection:
            task = connection.execute(
                """
                SELECT task_id, company_code, company_name, workflow_phase,
                       execution_condition, revision, archived_at, report_path,
                       benchmark_report_type, benchmark_year
                FROM assessment_tasks
                WHERE task_id = ?
                """,
                (task_id,),
            ).fetchone()
            if task is None:
                raise KeyError(f"未找到研判任务：{task_id}")
            hypotheses = connection.execute(
                """
                SELECT hypothesis_id, description, risk_type, reason, status,
                       discard_reason
                FROM risk_hypotheses
                WHERE task_id = ?
                ORDER BY rowid
                """,
                (task_id,),
            ).fetchall()
            conclusion_rows = connection.execute(
                """
                SELECT conclusion_id, risk_point_id, version, overview, conclusion
                FROM verification_conclusions
                WHERE task_id = ?
                ORDER BY risk_point_id, version
                """,
                (task_id,),
            ).fetchall()
            risk_points = connection.execute(
                """
                SELECT risk_point_id, hypothesis_id, risk_type, status
                FROM risk_points
                WHERE task_id = ?
                ORDER BY rowid
                """,
                (task_id,),
            ).fetchall()
            claim_rows = connection.execute(
                """
                SELECT conclusion_id, claim_id, statement
                FROM fact_claims
                WHERE task_id = ?
                ORDER BY claim_key
                """,
                (task_id,),
            ).fetchall()
            citation_rows = connection.execute(
                """
                SELECT citation.conclusion_id, citation.claim_id,
                       citation.source_id,
                       citation.purpose, source.title, source.locator,
                       citation.quoted_text, citation.content_fingerprint
                FROM source_citations AS citation
                JOIN sources AS source
                  ON source.source_id = citation.source_id
                WHERE citation.task_id = ?
                ORDER BY citation.citation_id
                """,
                (task_id,),
            ).fetchall()
            review_rows = connection.execute(
                """
                SELECT conclusion_id, claim_id, result, explanation
                FROM fact_claim_reviews
                WHERE task_id = ?
                ORDER BY review_id
                """,
                (task_id,),
            ).fetchall()
            case_rows = connection.execute(
                """
                SELECT conclusion_id, source_id, title, locator, quoted_text,
                       content_fingerprint, similarity_note
                FROM historical_cases
                WHERE task_id = ?
                ORDER BY historical_case_id
                """,
                (task_id,),
            ).fetchall()
            audits = connection.execute(
                """
                SELECT event_type, object_id, from_code, to_code, reason,
                       actor, revision, conclusion_id
                FROM business_audit_records
                WHERE task_id = ?
                ORDER BY audit_id
                """,
                (task_id,),
            ).fetchall()
            quantitative_assessment_rows = connection.execute(
                """
                SELECT report_type, probability, threshold, prediction,
                       top_features_json, benchmark_date
                FROM quantitative_assessments
                WHERE task_id = ?
                ORDER BY created_at, report_type
                """,
                (task_id,),
            ).fetchall()
            judgment_row = connection.execute(
                """
                SELECT inquiry_likelihood, overall_risk_level, reasoning,
                       quantitative_consistency
                FROM comprehensive_judgments
                WHERE task_id = ?
                """,
                (task_id,),
            ).fetchone()
            core_risk_rows = connection.execute(
                """
                SELECT core.risk_point_id
                FROM comprehensive_judgment_core_risks AS core
                JOIN risk_points AS risk
                  ON risk.task_id = core.task_id
                 AND risk.risk_point_id = core.risk_point_id
                WHERE core.task_id = ?
                ORDER BY risk.rowid
                """,
                (task_id,),
            ).fetchall()
        conclusions_by_risk_point: dict[
            str,
            list[VerificationConclusionView],
        ] = {}
        for conclusion in conclusion_rows:
            conclusion_id = conclusion["conclusion_id"]
            conclusions_by_risk_point.setdefault(
                conclusion["risk_point_id"], [],
            ).append(
                VerificationConclusionView(
                    version=conclusion["version"],
                    overview=conclusion["overview"],
                    conclusion=conclusion["conclusion"],
                    claims=tuple(
                        FactClaimView(
                            claim_id=claim["claim_id"],
                            statement=claim["statement"],
                        )
                        for claim in claim_rows
                        if claim["conclusion_id"] == conclusion_id
                    ),
                    citations=tuple(
                        SourceCitationView(
                            claim_id=citation["claim_id"],
                            source_id=citation["source_id"],
                            purpose=EvidencePurpose(citation["purpose"]),
                            title=citation["title"],
                            locator=_decode_locator(citation["locator"]),
                            quote=citation["quoted_text"],
                            content_fingerprint=citation[
                                "content_fingerprint"
                            ],
                        )
                        for citation in citation_rows
                        if citation["conclusion_id"] == conclusion_id
                    ),
                    fact_claim_reviews=tuple(
                        FactClaimReviewView(
                            claim_id=review["claim_id"],
                            result=FactClaimReviewResult(review["result"]),
                            explanation=review["explanation"],
                        )
                        for review in review_rows
                        if review["conclusion_id"] == conclusion_id
                    ),
                    historical_cases=tuple(
                        HistoricalCaseView(
                            source_id=case["source_id"],
                            title=case["title"],
                            locator=_decode_locator(case["locator"]),
                            quote=case["quoted_text"],
                            content_fingerprint=case["content_fingerprint"],
                            similarity_note=case["similarity_note"],
                        )
                        for case in case_rows
                        if case["conclusion_id"] == conclusion_id
                    ),
                ),
            )
        return AssessmentTaskView(
            task_id=task["task_id"],
            company_code=task["company_code"],
            company_name=task["company_name"],
            workflow_phase=WorkflowPhase(task["workflow_phase"]),
            execution_condition=ExecutionCondition(
                task["execution_condition"],
            ),
            revision=task["revision"],
            archived_at=task["archived_at"],
            risk_hypotheses=tuple(
                RiskHypothesisView(
                    hypothesis_id=hypothesis["hypothesis_id"],
                    description=hypothesis["description"],
                    risk_type=hypothesis["risk_type"],
                    reason=hypothesis["reason"],
                    status=HypothesisStatus(hypothesis["status"]),
                    discard_reason=hypothesis["discard_reason"],
                )
                for hypothesis in hypotheses
            ),
            risk_points=tuple(
                RiskPointView(
                    risk_point_id=risk_point["risk_point_id"],
                    hypothesis_id=risk_point["hypothesis_id"],
                    risk_type=risk_point["risk_type"],
                    status=RiskPointStatus(risk_point["status"]),
                    conclusions=tuple(
                        conclusions_by_risk_point.get(
                            risk_point["risk_point_id"], [],
                        ),
                    ),
                )
                for risk_point in risk_points
            ),
            audit_records=tuple(
                AuditRecord(
                    event_type=audit["event_type"],
                    object_id=audit["object_id"],
                    from_code=audit["from_code"],
                    to_code=audit["to_code"],
                    reason=audit["reason"],
                    actor=audit["actor"],
                    revision=audit["revision"],
                    conclusion_id=audit["conclusion_id"],
                )
                for audit in audits
            ),
            report_path=task["report_path"],
            benchmark_report_type=task["benchmark_report_type"],
            benchmark_year=task["benchmark_year"],
            quantitative_assessments=tuple(
                QuantitativeAssessmentView(
                    report_type=row["report_type"],
                    probability=row["probability"],
                    threshold=row["threshold"],
                    prediction=row["prediction"],
                    top_features=tuple(
                        QuantitativeFeatureContributionView(**feature)
                        for feature in json.loads(row["top_features_json"])
                    ),
                    benchmark_date=row["benchmark_date"],
                )
                for row in quantitative_assessment_rows
            ),
            comprehensive_judgment=(
                ComprehensiveJudgmentView(
                    inquiry_likelihood=InquiryLikelihood(
                        judgment_row["inquiry_likelihood"],
                    ),
                    overall_risk_level=OverallRiskLevel(
                        judgment_row["overall_risk_level"],
                    ),
                    reasoning=judgment_row["reasoning"],
                    core_risk_point_ids=tuple(
                        row["risk_point_id"] for row in core_risk_rows
                    ),
                    quantitative_consistency=judgment_row[
                        "quantitative_consistency"
                    ],
                )
                if judgment_row is not None
                else None
            ),
        )

    def list_tasks(
        self,
        *,
        archived: bool = False,
    ) -> tuple[AssessmentTaskView, ...]:
        """分别按时间倒序返回未归档或已归档的研判任务。"""

        with self._connection() as connection:
            archive_filter = (
                "archived_at IS NOT NULL"
                if archived
                else "archived_at IS NULL"
            )
            order_by = (
                "archived_at DESC, created_at DESC, rowid DESC"
                if archived
                else "created_at DESC, rowid DESC"
            )
            task_ids = [
                row["task_id"]
                for row in connection.execute(
                    f"""
                    SELECT task_id
                    FROM assessment_tasks
                    WHERE {archive_filter}
                    ORDER BY {order_by}
                    """,
                )
            ]
        return tuple(self.get_task(task_id) for task_id in task_ids)

    def list_task_summaries(
        self,
        *,
        archived: bool = False,
    ) -> tuple[AssessmentTaskSummaryView, ...]:
        """分别按时间倒序返回未归档或已归档研判任务的极简概要。

        只取任务主字段 + 各风险点状态 + 是否已生成综合研判，避免列表页加载
        结论、证据引用、审计等重嵌套（它们只在使用详情接口时才需要）。
        """

        with self._connection() as connection:
            archive_filter = (
                "archived_at IS NOT NULL"
                if archived
                else "archived_at IS NULL"
            )
            order_by = (
                "t.archived_at DESC, t.created_at DESC, t.rowid DESC"
                if archived
                else "t.created_at DESC, t.rowid DESC"
            )
            task_rows = connection.execute(
                f"""
                SELECT t.task_id, t.company_code, t.company_name,
                       t.workflow_phase, t.execution_condition, t.revision,
                       t.archived_at, t.benchmark_report_type, t.benchmark_year,
                       (j.task_id IS NOT NULL) AS has_comprehensive_judgment
                FROM assessment_tasks AS t
                LEFT JOIN comprehensive_judgments AS j
                  ON j.task_id = t.task_id
                WHERE {archive_filter}
                ORDER BY {order_by}
                """,
            ).fetchall()
            risk_rows = (
                connection.execute(
                    f"""
                    SELECT task_id, risk_point_id, risk_type, status
                    FROM risk_points
                    WHERE task_id IN ({", ".join("?" for _ in task_rows)})
                    ORDER BY rowid
                    """,
                    [row["task_id"] for row in task_rows],
                ).fetchall()
                if task_rows
                else []
            )
        risks_by_task: dict[str, tuple[RiskPointSummaryView, ...]] = {}
        for row in risk_rows:
            risks_by_task.setdefault(row["task_id"], []).append(
                RiskPointSummaryView(
                    risk_point_id=row["risk_point_id"],
                    status=RiskPointStatus(row["status"]),
                    risk_type=row["risk_type"],
                ),
            )
        return tuple(
            AssessmentTaskSummaryView(
                task_id=row["task_id"],
                company_code=row["company_code"],
                company_name=row["company_name"],
                workflow_phase=WorkflowPhase(row["workflow_phase"]),
                execution_condition=ExecutionCondition(
                    row["execution_condition"],
                ),
                revision=row["revision"],
                archived_at=row["archived_at"],
                report_available=(
                    row["workflow_phase"] == WorkflowPhase.COMPLETED
                    and bool(row["has_comprehensive_judgment"])
                ),
                risk_points=risks_by_task.get(row["task_id"], ()),
                benchmark_report_type=row["benchmark_report_type"],
                benchmark_year=row["benchmark_year"],
            )
            for row in task_rows
        )

    def archive_task(
        self,
        task_id: str,
        *,
        reason: str,
        actor: str,
    ) -> AssessmentTaskView:
        """软归档任务；业务数据、审计记录和报告保持可读取。"""

        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            task = connection.execute(
                """
                SELECT execution_condition, revision, archived_at
                FROM assessment_tasks
                WHERE task_id = ?
                """,
                (task_id,),
            ).fetchone()
            if task is None:
                raise KeyError(f"未找到研判任务：{task_id}")
            if task["archived_at"] is not None:
                raise WorkflowStateError("研判任务已经归档")
            if task["execution_condition"] == ExecutionCondition.RUNNING:
                raise WorkflowStateError("正在运行的研判任务不能归档")

            archived_at = _utc_now()
            connection.execute(
                """
                UPDATE assessment_tasks
                SET archived_at = ?
                WHERE task_id = ?
                """,
                (archived_at, task_id),
            )
            self._append_audit(
                connection,
                task_id=task_id,
                event_type="task_archived",
                object_id=task_id,
                from_code=None,
                to_code="archived",
                reason=reason,
                actor=actor,
                revision=task["revision"],
            )
        return self.get_task(task_id)

    def save_quantitative_assessment(
        self,
        task_id: str,
        assessment: QuantitativeAssessmentView,
    ) -> None:
        """保存任务级量化评估。"""

        with self._connection() as connection:
            task = connection.execute(
                "SELECT task_id FROM assessment_tasks WHERE task_id = ?",
                (task_id,),
            ).fetchone()
            if task is None:
                raise KeyError(f"未找到研判任务：{task_id}")
            connection.execute(
                """
                INSERT INTO quantitative_assessments (
                    task_id, report_type, probability, threshold, prediction,
                    top_features_json, benchmark_date, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(task_id, report_type) DO UPDATE SET
                    probability = excluded.probability,
                    threshold = excluded.threshold,
                    prediction = excluded.prediction,
                    top_features_json = excluded.top_features_json,
                    benchmark_date = excluded.benchmark_date,
                    created_at = excluded.created_at
                """,
                (
                    task_id,
                    assessment.report_type,
                    assessment.probability,
                    assessment.threshold,
                    assessment.prediction,
                    json.dumps(
                        [
                            asdict(feature)
                            for feature in assessment.top_features
                        ],
                        ensure_ascii=False,
                    ),
                    assessment.benchmark_date,
                    _utc_now(),
                ),
            )

    def commit_comprehensive_judgment(
        self,
        *,
        task: AssessmentTaskView,
        submission: ComprehensiveJudgmentSubmission,
    ) -> None:
        """原子提交完整综合研判、核心风险关联、审计和业务修订。"""

        reasoning = submission.reasoning.strip()
        quantitative_consistency = submission.quantitative_consistency.strip()
        if not reasoning:
            raise WorkflowStateError("研判理由不能为空")
        if not quantitative_consistency:
            raise WorkflowStateError("定量印证分析不能为空")
        core_risk_point_ids = submission.core_risk_point_ids
        if len(core_risk_point_ids) != len(set(core_risk_point_ids)):
            raise WorkflowStateError("核心风险点编号不能重复")
        accepted_ids = {
            risk.risk_point_id
            for risk in task.risk_points
            if risk.status is RiskPointStatus.ACCEPTED
        }
        invalid_ids = set(core_risk_point_ids) - accepted_ids
        if invalid_ids:
            raise WorkflowStateError(
                "核心风险只能引用当前任务中已采信的风险",
            )
        inquiry_likelihood, overall_risk_level = (
            derive_comprehensive_judgment_levels(task)
        )

        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            persisted = connection.execute(
                """
                SELECT workflow_phase, revision
                FROM assessment_tasks WHERE task_id = ?
                """,
                (task.task_id,),
            ).fetchone()
            if persisted is None:
                raise KeyError(f"未找到研判任务：{task.task_id}")
            if (
                persisted["workflow_phase"] != WorkflowPhase.REPORT_GENERATION
                or persisted["revision"] != task.revision
            ):
                raise WorkflowStateError("综合研判提交期间业务状态已变化")
            existing = connection.execute(
                "SELECT 1 FROM comprehensive_judgments WHERE task_id = ?",
                (task.task_id,),
            ).fetchone()
            if existing is not None:
                raise WorkflowStateError("综合研判结论已经成功提交")
            new_revision = task.revision + 1
            connection.execute(
                """
                INSERT INTO comprehensive_judgments (
                    task_id, inquiry_likelihood, overall_risk_level,
                    reasoning, quantitative_consistency, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    task.task_id,
                    inquiry_likelihood.value,
                    overall_risk_level.value,
                    reasoning,
                    quantitative_consistency,
                    _utc_now(),
                ),
            )
            connection.executemany(
                """
                INSERT INTO comprehensive_judgment_core_risks (
                    task_id, risk_point_id
                ) VALUES (?, ?)
                """,
                [
                    (task.task_id, risk_point_id)
                    for risk_point_id in core_risk_point_ids
                ],
            )
            connection.execute(
                "UPDATE assessment_tasks SET revision = ? WHERE task_id = ?",
                (new_revision, task.task_id),
            )
            self._append_audit(
                connection,
                task_id=task.task_id,
                event_type="comprehensive_judgment_submitted",
                object_id=task.task_id,
                from_code=None,
                to_code=overall_risk_level.value,
                reason=reasoning,
                actor=submission.actor,
                revision=new_revision,
            )

    def save_llm_metrics(
        self,
        task_id: str,
        env_label: str,
        agent_metrics: dict[str, dict[str, float]],
        *,
        wall_clock_seconds: float | None = None,
        workflow_phases: dict[str, str] | None = None,
    ) -> None:
        """保存任务级 LLM 指标（每个 agent 一行）。

        整任务结束一次性写入：先清除该任务既有指标行，再按 agent 维度逐行插入。
        同一任务重试时以最后一次运行的指标为准，避免跨运行累积混淆。

        Args:
            task_id: 研判任务编号。
            env_label: ``derive_env_label`` 派生的环境标识。
            agent_metrics: ``LlmMetricsCollector.snapshot()`` 结果，
                形如 ``{agent_name: {model_calls, input_tokens, ...}}``。
            wall_clock_seconds: 本次运行的墙钟耗时（秒），可缺失。
            workflow_phases: 指标桶对应的显式工作流阶段，形如
                ``{agent_name: phase}``。正式运行由执行上下文提供；省略时
                阶段写为 ``unknown``，不从 Agent 展示名称推断。
        """

        recorded_at = _utc_now()
        with self._connection() as connection:
            task = connection.execute(
                "SELECT task_id FROM assessment_tasks WHERE task_id = ?",
                (task_id,),
            ).fetchone()
            if task is None:
                raise KeyError(f"未找到研判任务：{task_id}")
            connection.execute(
                "DELETE FROM llm_run_metrics WHERE task_id = ?",
                (task_id,),
            )
            rows = [
                (
                    task_id,
                    env_label,
                    workflow_phases.get(agent, "unknown")
                    if workflow_phases is not None
                    else "unknown",
                    agent,
                    int(metrics.get("model_calls", 0)),
                    int(metrics.get("input_tokens", 0)),
                    int(metrics.get("output_tokens", 0)),
                    int(metrics.get("cache_creation_tokens", 0)),
                    int(metrics.get("cache_read_tokens", 0)),
                    float(metrics.get("model_seconds", 0.0)),
                    wall_clock_seconds,
                    recorded_at,
                )
                for agent, metrics in agent_metrics.items()
            ]
            connection.executemany(
                """
                INSERT INTO llm_run_metrics (
                    task_id, env_label, workflow_phase, agent_name,
                    model_calls, input_tokens, output_tokens,
                    cache_creation_tokens, cache_read_tokens,
                    model_seconds, wall_clock_seconds, recorded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

    def save_run_retries(
        self,
        task_id: str,
        env_label: str,
        retry_records: list[dict[str, Any]],
    ) -> None:
        """保存任务级重试/错误记录（整任务结束一次性写入，覆盖旧值）。

        与 ``save_llm_metrics`` 同构：先清除该任务既有重试行，再逐条插入。
        重跑同一任务时以最后一次运行的记录为准。

        Args:
            task_id: 研判任务编号。
            env_label: ``derive_env_label`` 派生的环境标识。
            retry_records: ``LlmMetricsCollector.retry_snapshot()`` 结果，
                形如 ``[{agent_name, reason_type, occurrence, last_detail}]``。
        """

        recorded_at = _utc_now()
        with self._connection() as connection:
            task = connection.execute(
                "SELECT task_id FROM assessment_tasks WHERE task_id = ?",
                (task_id,),
            ).fetchone()
            if task is None:
                raise KeyError(f"未找到研判任务：{task_id}")
            connection.execute(
                "DELETE FROM agent_run_retries WHERE task_id = ?",
                (task_id,),
            )
            rows = [
                (
                    task_id,
                    env_label,
                    record.get("agent_name", "<unknown>"),
                    record.get("reason_type", "unknown"),
                    int(record.get("occurrence", 1)),
                    record.get("last_detail"),
                    recorded_at,
                )
                for record in retry_records
            ]
            if rows:
                connection.executemany(
                    """
                    INSERT INTO agent_run_retries (
                        task_id, env_label, agent_name, reason_type,
                        occurrence, last_detail, recorded_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )

    def list_llm_metrics(self, task_id: str) -> list[dict[str, Any]]:
        """读取任务的 LLM 指标记录（按 agent 排序）。

        供历史记录页面展示 token 消耗、调用次数、耗时。无记录时返回空列表。
        """

        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT env_label, workflow_phase, agent_name, model_calls,
                       input_tokens, output_tokens, cache_creation_tokens,
                       cache_read_tokens, model_seconds, wall_clock_seconds
                FROM llm_run_metrics
                WHERE task_id = ?
                ORDER BY agent_name
                """,
                (task_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def list_run_retries(self, task_id: str) -> list[dict[str, Any]]:
        """读取任务的重试/错误记录（按 agent、reason_type 排序）。

        供历史记录页面展示阶段重试、API 错误、任务失败。无记录时返回空列表。
        """

        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT env_label, agent_name, reason_type, occurrence,
                       last_detail
                FROM agent_run_retries
                WHERE task_id = ?
                ORDER BY agent_name, reason_type
                """,
                (task_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def commit_risk_point_submission(
        self,
        *,
        task: AssessmentTaskView,
        submission: RiskPointSubmission,
    ) -> str:
        """创建风险点或为已打回风险点追加一版验证结论。"""

        if (submission.hypothesis_id is None) == (submission.risk_point_id is None):
            if submission.hypothesis_id is not None:
                raise WorkflowStateError("hypothesis_id 与 risk_point_id 不能同时传入")
        if submission.target_status not in {
            RiskPointStatus.PROVISIONALLY_CONFIRMED,
            RiskPointStatus.DISCARDED,
        }:
            raise WorkflowStateError("风险验证只能提交初步确认或已丢弃风险点")
        self._validate_verification_conclusion(
            submission.conclusion,
            require_support=(
                submission.target_status
                == RiskPointStatus.PROVISIONALLY_CONFIRMED
            ),
        )

        new_revision = task.revision + 1
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            self._assert_current_task(connection, task)
            risk_point_id = submission.risk_point_id
            from_status: str | None = None
            if risk_point_id is None:
                if submission.target_status != RiskPointStatus.PROVISIONALLY_CONFIRMED:
                    raise WorkflowStateError("新风险点只能提交为 provisionally_confirmed")
                risk_type = submission.risk_type
                if submission.hypothesis_id is not None:
                    hypothesis = connection.execute(
                        """
                        SELECT status, risk_type FROM risk_hypotheses
                        WHERE task_id = ? AND hypothesis_id = ?
                        """,
                        (task.task_id, submission.hypothesis_id),
                    ).fetchone()
                    if hypothesis is None:
                        raise WorkflowStateError("本次执行不可处理该风险假设")
                    if hypothesis["status"] != HypothesisStatus.PENDING:
                        raise WorkflowStateError("只能从 pending 风险假设形成风险点")
                    risk_type = _resolve_risk_point_type(
                        hypothesis["risk_type"],
                        risk_type,
                    )
                elif not (risk_type and risk_type.strip()):
                    raise WorkflowStateError("自主提交风险点时必须填写 risk_type")
                risk_point_id = f"RP-{uuid4().hex.upper()}"
                connection.execute(
                    """
                    INSERT INTO risk_points (
                        task_id, risk_point_id, hypothesis_id, risk_type, status
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        task.task_id,
                        risk_point_id,
                        submission.hypothesis_id,
                        risk_type or "",
                        submission.target_status,
                    ),
                )
            else:
                point = connection.execute(
                    """
                    SELECT status, risk_type FROM risk_points
                    WHERE task_id = ? AND risk_point_id = ?
                    """,
                    (task.task_id, risk_point_id),
                ).fetchone()
                if point is None:
                    raise WorkflowStateError("本次执行不可处理该风险点")
                if point["status"] != RiskPointStatus.RETURNED:
                    raise WorkflowStateError("只能重新提交 returned 风险点")
                from_status = point["status"]
                expected_version = len(
                    next(
                        item.conclusions
                        for item in task.risk_points
                        if item.risk_point_id == risk_point_id
                    ),
                )
                if (
                    submission.expected_conclusion_version is not None
                    and submission.expected_conclusion_version != expected_version
                ):
                    raise WorkflowStateError("风险点验证结论版本已变化，拒绝过期提交")
                connection.execute(
                    """
                    UPDATE risk_points SET status = ?, risk_type = ?
                    WHERE task_id = ? AND risk_point_id = ?
                    """,
                    (
                        submission.target_status,
                        submission.risk_type or point["risk_type"],
                        task.task_id,
                        risk_point_id,
                    ),
                )

            version = connection.execute(
                """
                SELECT COUNT(*) + 1 FROM verification_conclusions
                WHERE task_id = ? AND risk_point_id = ?
                """,
                (task.task_id, risk_point_id),
            ).fetchone()[0]
            cursor = connection.execute(
                """
                INSERT INTO verification_conclusions (
                    task_id, risk_point_id, version, overview, conclusion, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    task.task_id,
                    risk_point_id,
                    version,
                    submission.conclusion.overview,
                    submission.conclusion.conclusion,
                    _utc_now(),
                ),
            )
            conclusion_id = cursor.lastrowid
            assert conclusion_id is not None
            connection.executemany(
                """
                INSERT INTO fact_claims (task_id, conclusion_id, claim_id, statement)
                VALUES (?, ?, ?, ?)
                """,
                [
                    (task.task_id, conclusion_id, claim.claim_id, claim.statement)
                    for claim in submission.conclusion.claims
                ],
            )
            self._insert_citations(
                connection,
                task_id=task.task_id,
                conclusion_id=conclusion_id,
                citations=submission.conclusion.citations,
            )
            connection.execute(
                "UPDATE assessment_tasks SET revision = ? WHERE task_id = ?",
                (new_revision, task.task_id),
            )
            self._append_audit(
                connection,
                task_id=task.task_id,
                event_type="risk_point_state_changed",
                object_id=risk_point_id,
                from_code=from_status,
                to_code=submission.target_status,
                reason=f"风险点验证结论已提交（v{version}）。",
                actor=submission.actor,
                revision=new_revision,
                conclusion_id=conclusion_id,
            )
        return risk_point_id

    def complete_risk_hypothesis(
        self,
        *,
        task: AssessmentTaskView,
        command: RiskHypothesisCompletion,
    ) -> None:
        new_revision = task.revision + 1
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            self._assert_current_task(connection, task)
            hypothesis = connection.execute(
                """
                SELECT status FROM risk_hypotheses
                WHERE task_id = ? AND hypothesis_id = ?
                """,
                (task.task_id, command.hypothesis_id),
            ).fetchone()
            if hypothesis is None:
                raise WorkflowStateError("本次执行不可处理该风险假设")
            if hypothesis["status"] != HypothesisStatus.PENDING:
                raise WorkflowStateError("只能完成 pending 风险假设")
            count = connection.execute(
                """
                SELECT COUNT(*) FROM risk_points
                WHERE task_id = ? AND hypothesis_id = ?
                """,
                (task.task_id, command.hypothesis_id),
            ).fetchone()[0]
            if count == 0:
                raise WorkflowStateError("风险假设尚未形成风险点，不能完成")
            connection.execute(
                """
                UPDATE risk_hypotheses SET status = ?
                WHERE task_id = ? AND hypothesis_id = ?
                """,
                (HypothesisStatus.PROCESSED, task.task_id, command.hypothesis_id),
            )
            connection.execute(
                "UPDATE assessment_tasks SET revision = ? WHERE task_id = ?",
                (new_revision, task.task_id),
            )
            self._append_audit(
                connection,
                task_id=task.task_id,
                event_type="risk_hypothesis_processed",
                object_id=command.hypothesis_id,
                from_code=HypothesisStatus.PENDING,
                to_code=HypothesisStatus.PROCESSED,
                reason="风险假设已形成风险点并完成处理。",
                actor=command.actor,
                revision=new_revision,
            )

    def discard_risk_hypothesis(
        self,
        *,
        task: AssessmentTaskView,
        command: RiskHypothesisDiscard,
    ) -> None:
        discard_reason = command.discard_reason.strip()
        if not discard_reason:
            raise WorkflowStateError("丢弃风险假设必须填写 discard_reason")
        new_revision = task.revision + 1
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            self._assert_current_task(connection, task)
            hypothesis = connection.execute(
                """
                SELECT status FROM risk_hypotheses
                WHERE task_id = ? AND hypothesis_id = ?
                """,
                (task.task_id, command.hypothesis_id),
            ).fetchone()
            if hypothesis is None:
                raise WorkflowStateError("本次执行不可处理该风险假设")
            if hypothesis["status"] != HypothesisStatus.PENDING:
                raise WorkflowStateError("只能丢弃 pending 风险假设")
            count = connection.execute(
                """
                SELECT COUNT(*) FROM risk_points
                WHERE task_id = ? AND hypothesis_id = ?
                """,
                (task.task_id, command.hypothesis_id),
            ).fetchone()[0]
            if count:
                raise WorkflowStateError("已经形成风险点的假设不能丢弃，请完成该假设")
            connection.execute(
                """
                UPDATE risk_hypotheses SET status = ?, discard_reason = ?
                WHERE task_id = ? AND hypothesis_id = ?
                """,
                (
                    HypothesisStatus.DISCARDED,
                    discard_reason,
                    task.task_id,
                    command.hypothesis_id,
                ),
            )
            connection.execute(
                "UPDATE assessment_tasks SET revision = ? WHERE task_id = ?",
                (new_revision, task.task_id),
            )
            self._append_audit(
                connection,
                task_id=task.task_id,
                event_type="risk_hypothesis_discarded",
                object_id=command.hypothesis_id,
                from_code=HypothesisStatus.PENDING,
                to_code=HypothesisStatus.DISCARDED,
                reason=discard_reason,
                actor=command.actor,
                revision=new_revision,
            )

    def skip_risk_hypothesis(
        self,
        *,
        task: AssessmentTaskView,
        command: RiskHypothesisSkip,
    ) -> None:
        """未执行核查而直接关闭 pending 风险假设（须附跳过理由）。

        跳过理由复用 discard_reason 列存储；审计事件与 DISCARDED 区分，
        跳过不表达该方向无风险。
        """
        skip_reason = command.skip_reason.strip()
        if not skip_reason:
            raise WorkflowStateError("跳过风险假设必须填写 skip_reason")
        new_revision = task.revision + 1
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            self._assert_current_task(connection, task)
            hypothesis = connection.execute(
                """
                SELECT status FROM risk_hypotheses
                WHERE task_id = ? AND hypothesis_id = ?
                """,
                (task.task_id, command.hypothesis_id),
            ).fetchone()
            if hypothesis is None:
                raise WorkflowStateError("本次执行不可处理该风险假设")
            if hypothesis["status"] != HypothesisStatus.PENDING:
                raise WorkflowStateError("只能跳过 pending 风险假设")
            count = connection.execute(
                """
                SELECT COUNT(*) FROM risk_points
                WHERE task_id = ? AND hypothesis_id = ?
                """,
                (task.task_id, command.hypothesis_id),
            ).fetchone()[0]
            if count:
                raise WorkflowStateError(
                    "已经形成风险点的假设不能跳过，请完成该假设",
                )
            connection.execute(
                """
                UPDATE risk_hypotheses SET status = ?, discard_reason = ?
                WHERE task_id = ? AND hypothesis_id = ?
                """,
                (
                    HypothesisStatus.SKIPPED,
                    skip_reason,
                    task.task_id,
                    command.hypothesis_id,
                ),
            )
            connection.execute(
                "UPDATE assessment_tasks SET revision = ? WHERE task_id = ?",
                (new_revision, task.task_id),
            )
            self._append_audit(
                connection,
                task_id=task.task_id,
                event_type="risk_hypothesis_skipped",
                object_id=command.hypothesis_id,
                from_code=HypothesisStatus.PENDING,
                to_code=HypothesisStatus.SKIPPED,
                reason=skip_reason,
                actor=command.actor,
                revision=new_revision,
            )

    def advance_risk_verification(
        self,
        *,
        task: AssessmentTaskView,
        actor: str,
    ) -> WorkflowPhase:
        if any(
            item.status == HypothesisStatus.PENDING
            for item in task.risk_hypotheses
        ):
            raise WorkflowStateError("仍有 pending 风险假设，不能完成风险验证")
        if any(
            item.status == RiskPointStatus.RETURNED
            for item in task.risk_points
        ):
            raise WorkflowStateError("仍有 returned 风险点，不能完成风险验证")
        target = (
            WorkflowPhase.EVIDENCE_TRACING
            if any(
                item.status == RiskPointStatus.PROVISIONALLY_CONFIRMED
                for item in task.risk_points
            )
            else WorkflowPhase.REPORT_GENERATION
        )
        new_revision = task.revision + 1
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            self._assert_current_task(connection, task)
            connection.execute(
                """
                UPDATE assessment_tasks SET workflow_phase = ?, revision = ?
                WHERE task_id = ?
                """,
                (target, new_revision, task.task_id),
            )
            self._append_audit(
                connection,
                task_id=task.task_id,
                event_type="workflow_phase_changed",
                object_id=task.task_id,
                from_code=task.workflow_phase,
                to_code=target,
                reason="风险验证必处理对象均已处理。",
                actor=actor,
                revision=new_revision,
            )
        return target

    def commit_risk_point_review(
        self,
        *,
        task: AssessmentTaskView,
        submission: RiskPointReviewSubmission,
        target_phase: WorkflowPhase | None,
    ) -> None:
        """把证据溯源结果关联到风险点当前验证结论。"""

        if submission.target_status not in {
            RiskPointStatus.ACCEPTED,
            RiskPointStatus.RETURNED,
        }:
            raise WorkflowStateError("证据溯源只能采信或打回风险点")
        new_revision = task.revision + 1
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            self._assert_current_task(connection, task)
            point = connection.execute(
                """
                SELECT status FROM risk_points
                WHERE task_id = ? AND risk_point_id = ?
                """,
                (task.task_id, submission.risk_point_id),
            ).fetchone()
            if point is None or point["status"] != submission.expected_status:
                raise WorkflowStateError("风险点原状态不匹配，拒绝提交")
            current = connection.execute(
                """
                SELECT conclusion_id FROM verification_conclusions
                WHERE task_id = ? AND risk_point_id = ?
                ORDER BY version DESC LIMIT 1
                """,
                (task.task_id, submission.risk_point_id),
            ).fetchone()
            if current is None:
                raise WorkflowStateError("复核结果缺少可关联的验证结论")
            conclusion_id = current["conclusion_id"]
            claim_ids = {
                row["claim_id"]
                for row in connection.execute(
                    "SELECT claim_id FROM fact_claims WHERE conclusion_id = ?",
                    (conclusion_id,),
                )
            }
            review_ids = [item.claim_id for item in submission.fact_claim_reviews]
            if len(review_ids) != len(set(review_ids)) or set(review_ids) - claim_ids:
                raise WorkflowStateError("事实主张复核必须唯一关联当前结论的主张")
            if submission.target_status == RiskPointStatus.ACCEPTED:
                if set(review_ids) != claim_ids or any(
                    item.result != FactClaimReviewResult.SUPPORTED
                    for item in submission.fact_claim_reviews
                ):
                    raise WorkflowStateError("采信必须完整复核全部事实主张且均为 supported")
                if not submission.historical_cases:
                    raise WorkflowStateError("采信风险点必须引用已读取的历史案例")
            connection.executemany(
                """
                INSERT INTO fact_claim_reviews (
                    task_id, conclusion_id, claim_id, result, explanation
                ) VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (
                        task.task_id,
                        conclusion_id,
                        item.claim_id,
                        item.result,
                        item.explanation,
                    )
                    for item in submission.fact_claim_reviews
                ],
            )
            connection.executemany(
                """
                INSERT INTO historical_cases (
                    task_id, conclusion_id, source_id, title, locator,
                    quoted_text, content_fingerprint, similarity_note
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        task.task_id,
                        conclusion_id,
                        item.source_id,
                        item.title,
                        _encode_locator(item.locator),
                        item.quote,
                        item.content_fingerprint,
                        item.similarity_note,
                    )
                    for item in submission.historical_cases
                ],
            )
            connection.execute(
                """
                UPDATE risk_points SET status = ?
                WHERE task_id = ? AND risk_point_id = ?
                """,
                (submission.target_status, task.task_id, submission.risk_point_id),
            )
            connection.execute(
                "UPDATE assessment_tasks SET revision = ? WHERE task_id = ?",
                (new_revision, task.task_id),
            )
            self._append_audit(
                connection,
                task_id=task.task_id,
                event_type="risk_point_state_changed",
                object_id=submission.risk_point_id,
                from_code=submission.expected_status,
                to_code=submission.target_status,
                reason=submission.reason,
                actor=submission.actor,
                revision=new_revision,
                conclusion_id=conclusion_id,
            )
            if target_phase is not None:
                connection.execute(
                    "UPDATE assessment_tasks SET workflow_phase = ? WHERE task_id = ?",
                    (target_phase, task.task_id),
                )
                self._append_audit(
                    connection,
                    task_id=task.task_id,
                    event_type="workflow_phase_changed",
                    object_id=task.task_id,
                    from_code=task.workflow_phase,
                    to_code=target_phase,
                    reason="风险点聚合状态满足任务级阶段门。",
                    actor="assessment_task_executor",
                    revision=new_revision,
                )

    @staticmethod
    def _assert_current_task(
        connection: sqlite3.Connection,
        task: AssessmentTaskView,
    ) -> None:
        persisted = connection.execute(
            """
            SELECT workflow_phase, revision FROM assessment_tasks WHERE task_id = ?
            """,
            (task.task_id,),
        ).fetchone()
        if (
            persisted is None
            or persisted["revision"] != task.revision
            or persisted["workflow_phase"] != task.workflow_phase
        ):
            raise WorkflowStateError("研判任务状态已变化，拒绝过期提交")

    @staticmethod
    def _validate_verification_conclusion(
        conclusion: Any,
        *,
        require_support: bool,
    ) -> None:
        if any(
            not isinstance(citation, SourceCitationDraft)
            for citation in conclusion.citations
        ):
            raise WorkflowStateError("来源引用必须来自工具明确选择的原文")
        if not conclusion.overview.strip():
            raise WorkflowStateError("风险点概述不能为空")
        if not conclusion.conclusion.strip() or not conclusion.claims:
            raise WorkflowStateError("验证结论必须包含结论和事实主张")
        claim_ids = [claim.claim_id for claim in conclusion.claims]
        if len(claim_ids) != len(set(claim_ids)):
            raise WorkflowStateError("同一验证结论中的事实主张编号不能重复")
        cited = {citation.claim_id for citation in conclusion.citations}
        if set(claim_ids) - cited:
            raise WorkflowStateError("每项事实主张必须至少关联一条来源引用")
        supported = {
            citation.claim_id
            for citation in conclusion.citations
            if citation.purpose == EvidencePurpose.SUPPORT
        }
        if require_support and set(claim_ids) - supported:
            raise WorkflowStateError("风险点的每项事实主张必须至少有一条支持来源引用")

    def commit_hypothesis_submission(
        self,
        *,
        task: AssessmentTaskView,
        submission: "HypothesisSubmission",
    ) -> HypothesisSubmissionResult:
        """创建或覆盖一条一级风险假设（status=PENDING）。

        同一任务和一级标签只保留一条假设。覆盖会保留原假设身份并
        追加审计记录。
        """
        from xunjianagent.workflow.types import HypothesisSubmission

        if not is_primary_category(submission.risk_type):
            raise WorkflowStateError(
                "新风险假设的 risk_type 必须是目录中的有效一级标签",
            )
        if submission.expected_status != HypothesisStatus.PENDING:
            raise WorkflowStateError(
                "新风险假设的状态必须为 pending",
            )

        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")

            # 检查任务状态一致
            persisted = connection.execute(
                """
                SELECT workflow_phase, revision FROM assessment_tasks
                WHERE task_id = ?
                """,
                (task.task_id,),
            ).fetchone()
            if persisted is None:
                raise WorkflowStateError(f"任务不存在：{task.task_id}")
            if persisted["revision"] != task.revision:
                raise WorkflowStateError(
                    f"业务版本冲突：内存 {task.revision} vs 持久化 {persisted['revision']}"
                )

            existing = connection.execute(
                """
                SELECT hypothesis_id, status, description, reason
                FROM risk_hypotheses
                WHERE task_id = ? AND risk_type = ?
                ORDER BY rowid
                LIMIT 1
                """,
                (task.task_id, submission.risk_type),
            )
            existing_row = existing.fetchone()
            new_revision = task.revision + 1
            if existing_row is None:
                effective_hypothesis_id = submission.hypothesis_id
                action = HypothesisSubmissionAction.CREATED
                connection.execute(
                    """
                    INSERT INTO risk_hypotheses (
                        task_id, hypothesis_id, description, risk_type, reason,
                        status, discard_reason
                    ) VALUES (?, ?, ?, ?, ?, ?, NULL)
                    """,
                    (
                        task.task_id,
                        effective_hypothesis_id,
                        submission.description,
                        submission.risk_type,
                        submission.reason,
                        HypothesisStatus.PENDING,
                    ),
                )
                audit_event = "hypothesis_submitted"
                audit_from = None
                audit_reason = (
                    f"[{submission.risk_type}] {submission.reason}"
                )
            else:
                effective_hypothesis_id = existing_row["hypothesis_id"]
                action = HypothesisSubmissionAction.UPDATED
                if existing_row["status"] != HypothesisStatus.PENDING:
                    raise WorkflowStateError(
                        "同一一级标签的既有风险假设不可覆盖",
                    )
                connection.execute(
                    """
                    UPDATE risk_hypotheses
                    SET description = ?, reason = ?, status = ?, discard_reason = NULL
                    WHERE task_id = ? AND hypothesis_id = ?
                    """,
                    (
                        submission.description,
                        submission.reason,
                        HypothesisStatus.PENDING,
                        task.task_id,
                        effective_hypothesis_id,
                    ),
                )
                audit_event = "hypothesis_overwritten"
                audit_from = HypothesisStatus.PENDING
                audit_content = {
                    "old": {
                        "description": existing_row["description"],
                        "reason": existing_row["reason"],
                    },
                    "new": {
                        "description": submission.description,
                        "reason": submission.reason,
                    },
                }
                audit_reason = (
                    f"[{submission.risk_type}] 已覆盖旧假设；内容变更："
                    f"{json.dumps(audit_content, ensure_ascii=False)}"
                )

            # 更新 revision
            connection.execute(
                "UPDATE assessment_tasks SET revision = ? WHERE task_id = ?",
                (new_revision, task.task_id),
            )

            # 审计记录
            self._append_audit(
                connection,
                task_id=task.task_id,
                event_type=audit_event,
                object_id=effective_hypothesis_id,
                from_code=audit_from,
                to_code=HypothesisStatus.PENDING,
                reason=audit_reason,
                actor=submission.actor,
                revision=new_revision,
            )
        return HypothesisSubmissionResult(
            hypothesis_id=effective_hypothesis_id,
            risk_type=submission.risk_type,
            action=action,
        )

    def advance_risk_hypothesis_phase(
        self,
        *,
        task: AssessmentTaskView,
        actor: str,
    ) -> WorkflowPhase:
        """显式完成风险假设阶段并推进到风险验证（仿 advance_risk_verification）。

        阶段唯一出口：单条假设提交不推进阶段；零条假设也可以合法收口。
        """

        pending_count = sum(
            1
            for item in task.risk_hypotheses
            if item.status == HypothesisStatus.PENDING
        )
        target = WorkflowPhase.RISK_VERIFICATION
        new_revision = task.revision + 1
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            self._assert_current_task(connection, task)
            connection.execute(
                """
                UPDATE assessment_tasks SET workflow_phase = ?, revision = ?
                WHERE task_id = ?
                """,
                (target, new_revision, task.task_id),
            )
            self._append_audit(
                connection,
                task_id=task.task_id,
                event_type="workflow_phase_changed",
                object_id=task.task_id,
                from_code=task.workflow_phase,
                to_code=target,
                reason=(
                    f"风险假设阶段已显式完成，共 {pending_count} 条待验证假设。"
                ),
                actor=actor,
                revision=new_revision,
            )
        return target

    def complete_report(
        self,
        *,
        task: AssessmentTaskView,
        report_path: Path | None = None,
        actor: str,
        reason: str,
    ) -> None:
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            persisted = connection.execute(
                """
                SELECT workflow_phase, revision FROM assessment_tasks
                WHERE task_id = ?
                """,
                (task.task_id,),
            ).fetchone()
            if (
                persisted is None
                or persisted["workflow_phase"]
                != WorkflowPhase.REPORT_GENERATION
                or persisted["revision"] != task.revision
            ):
                raise WorkflowStateError("报告生成期间业务状态已变化")
            connection.execute(
                """
                UPDATE assessment_tasks
                SET workflow_phase = ?, report_path = COALESCE(?, report_path)
                WHERE task_id = ?
                """,
                (
                    WorkflowPhase.COMPLETED,
                    str(report_path) if report_path is not None else None,
                    task.task_id,
                ),
            )
            self._append_audit(
                connection,
                task_id=task.task_id,
                event_type="workflow_phase_changed",
                object_id=task.task_id,
                from_code=WorkflowPhase.REPORT_GENERATION,
                to_code=WorkflowPhase.COMPLETED,
                reason=reason,
                actor=actor,
                revision=task.revision,
            )

    def set_execution_condition(
        self,
        task_id: str,
        condition: ExecutionCondition,
    ) -> None:
        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            task = connection.execute(
                """
                SELECT execution_condition, revision
                FROM assessment_tasks WHERE task_id = ?
                """,
                (task_id,),
            ).fetchone()
            if task is None:
                raise KeyError(f"未找到研判任务：{task_id}")
            previous = ExecutionCondition(task["execution_condition"])
            if previous == condition:
                return
            connection.execute(
                """
                UPDATE assessment_tasks SET execution_condition = ?
                WHERE task_id = ?
                """,
                (condition, task_id),
            )
            self._append_audit(
                connection,
                task_id=task_id,
                event_type="execution_condition_changed",
                object_id=task_id,
                from_code=previous,
                to_code=condition,
                reason="记录本次研判任务执行的运行健康度变化。",
                actor="assessment_task_executor",
                revision=task["revision"],
            )

    def record_interruption(
        self,
        task_id: str,
        *,
        reason: str,
        actor: str,
    ) -> None:
        """持久化用户中断，并把任务置为可从现有进度重试。"""

        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            task = connection.execute(
                """
                SELECT workflow_phase, execution_condition, revision
                FROM assessment_tasks WHERE task_id = ?
                """,
                (task_id,),
            ).fetchone()
            if task is None:
                raise KeyError(f"未找到研判任务：{task_id}")
            if task["workflow_phase"] == WorkflowPhase.COMPLETED:
                raise WorkflowStateError("已经完成的研判任务不能中断")
            previous = ExecutionCondition(task["execution_condition"])
            connection.execute(
                """
                UPDATE assessment_tasks SET execution_condition = ?
                WHERE task_id = ?
                """,
                (ExecutionCondition.RETRYABLE_FAILURE, task_id),
            )
            self._append_audit(
                connection,
                task_id=task_id,
                event_type="execution_interrupted",
                object_id=task_id,
                from_code=previous,
                to_code=ExecutionCondition.RETRYABLE_FAILURE,
                reason=reason,
                actor=actor,
                revision=task["revision"],
            )

    def prepare_agent_state_recovery(
        self,
        *,
        task_id: str,
        agent_state_key: str,
    ) -> AgentStateRecovery:
        """先读取权威业务修订号，再判定 AgentState 快照是否兼容。"""

        with self._connection() as connection:
            task = connection.execute(
                "SELECT revision FROM assessment_tasks WHERE task_id = ?",
                (task_id,),
            ).fetchone()
            if task is None:
                raise KeyError(f"未找到研判任务：{task_id}")
            checkpoint = connection.execute(
                """
                SELECT business_revision, state_json
                FROM agent_state_checkpoints
                WHERE task_id = ? AND agent_state_key = ?
                """,
                (task_id, agent_state_key),
            ).fetchone()
        business_revision = int(task["revision"])
        if checkpoint is None:
            status = AgentStateRecoveryStatus.MISSING
            checkpoint_revision = None
            state_json = None
        else:
            checkpoint_revision = int(checkpoint["business_revision"])
            checkpoint_state_json = str(checkpoint["state_json"])
            # 并行作用域共用任务级 revision，但各作用域的内容项读取账本
            # 彼此隔离。只要快照带有当前账本契约，即使另一作用域已经提交
            # 业务导致全局 revision 前进，也必须保留该作用域的可恢复现场。
            ledger_checkpoint = _is_content_item_ledger_checkpoint(
                checkpoint_state_json,
            )
            ledger_marker = _has_content_item_ledger_marker(
                checkpoint_state_json,
            )
            compatible = (
                ledger_checkpoint
                or (
                    checkpoint_revision == business_revision
                    and not ledger_marker
                )
            )
            status = (
                AgentStateRecoveryStatus.COMPATIBLE
                if compatible
                else AgentStateRecoveryStatus.STALE
            )
            state_json = (
                checkpoint_state_json
                if status == AgentStateRecoveryStatus.COMPATIBLE
                else None
            )
        return AgentStateRecovery(
            status=status,
            business_revision=business_revision,
            checkpoint_revision=checkpoint_revision,
            state_json=state_json,
            save=lambda payload, safe_point: self.save_agent_state_checkpoint(
                task_id=task_id,
                agent_state_key=agent_state_key,
                state_json=payload,
                safe_point=safe_point,
            ),
        )

    def save_agent_state_checkpoint(
        self,
        *,
        task_id: str,
        agent_state_key: str,
        state_json: str,
        safe_point: str,
    ) -> int:
        """把快照与保存瞬间的权威业务修订号原子关联。"""

        with self._connection() as connection:
            connection.execute("BEGIN IMMEDIATE")
            task = connection.execute(
                "SELECT revision FROM assessment_tasks WHERE task_id = ?",
                (task_id,),
            ).fetchone()
            if task is None:
                raise KeyError(f"未找到研判任务：{task_id}")
            revision = int(task["revision"])
            connection.execute(
                """
                INSERT INTO agent_state_checkpoints (
                    task_id, agent_state_key, business_revision,
                    state_json, safe_point, saved_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(task_id, agent_state_key) DO UPDATE SET
                    business_revision = excluded.business_revision,
                    state_json = excluded.state_json,
                    safe_point = excluded.safe_point,
                    saved_at = excluded.saved_at
                """,
                (
                    task_id,
                    agent_state_key,
                    revision,
                    state_json,
                    safe_point,
                    _utc_now(),
                ),
            )
        return revision

    def _initialize(self) -> None:
        with self._connection() as connection:
            self._ensure_compatible_schema(connection)
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS assessment_tasks (
                    task_id TEXT PRIMARY KEY,
                    company_code TEXT NOT NULL,
                    company_name TEXT NOT NULL,
                    workflow_phase TEXT NOT NULL,
                    execution_condition TEXT NOT NULL,
                    revision INTEGER NOT NULL,
                    archived_at TEXT,
                    report_path TEXT,
                    benchmark_report_type TEXT NOT NULL DEFAULT '年报',
                    benchmark_year INTEGER,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS risk_hypotheses (
                    task_id TEXT NOT NULL,
                    hypothesis_id TEXT NOT NULL,
                    description TEXT NOT NULL,
                    risk_type TEXT NOT NULL DEFAULT '',
                    reason TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL,
                    discard_reason TEXT,
                    PRIMARY KEY (task_id, hypothesis_id),
                    FOREIGN KEY (task_id)
                        REFERENCES assessment_tasks(task_id)
                );

                CREATE TABLE IF NOT EXISTS risk_points (
                    task_id TEXT NOT NULL,
                    risk_point_id TEXT NOT NULL,
                    hypothesis_id TEXT,
                    risk_type TEXT NOT NULL,
                    status TEXT NOT NULL,
                    PRIMARY KEY (task_id, risk_point_id),
                    FOREIGN KEY (task_id)
                        REFERENCES assessment_tasks(task_id),
                    FOREIGN KEY (task_id, hypothesis_id)
                        REFERENCES risk_hypotheses(task_id, hypothesis_id)
                );

                CREATE TABLE IF NOT EXISTS business_audit_records (
                    audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    object_id TEXT NOT NULL,
                    from_code TEXT,
                    to_code TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    revision INTEGER NOT NULL,
                    conclusion_id INTEGER,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (task_id)
                        REFERENCES assessment_tasks(task_id)
                );

                CREATE TABLE IF NOT EXISTS verification_conclusions (
                    conclusion_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT NOT NULL,
                    risk_point_id TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    overview TEXT NOT NULL,
                    conclusion TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE (task_id, risk_point_id, version),
                    FOREIGN KEY (task_id, risk_point_id)
                        REFERENCES risk_points(task_id, risk_point_id)
                );

                CREATE TABLE IF NOT EXISTS fact_claims (
                    claim_key INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT NOT NULL,
                    conclusion_id INTEGER NOT NULL,
                    claim_id TEXT NOT NULL,
                    statement TEXT NOT NULL,
                    UNIQUE (conclusion_id, claim_id),
                    FOREIGN KEY (conclusion_id)
                        REFERENCES verification_conclusions(conclusion_id)
                );

                CREATE TABLE IF NOT EXISTS sources (
                    source_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    locator TEXT NOT NULL,
                    content_fingerprint TEXT NOT NULL,
                    PRIMARY KEY (source_id)
                );

                CREATE TABLE IF NOT EXISTS source_citations (
                    citation_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT NOT NULL,
                    conclusion_id INTEGER NOT NULL,
                    claim_id TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    purpose TEXT NOT NULL,
                    quoted_text TEXT NOT NULL,
                    content_fingerprint TEXT NOT NULL,
                    UNIQUE (
                        conclusion_id, claim_id, source_id, purpose,
                        content_fingerprint
                    ),
                    FOREIGN KEY (conclusion_id, claim_id)
                        REFERENCES fact_claims(conclusion_id, claim_id),
                    FOREIGN KEY (source_id)
                        REFERENCES sources(source_id)
                );

                CREATE TABLE IF NOT EXISTS fact_claim_reviews (
                    review_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT NOT NULL,
                    conclusion_id INTEGER NOT NULL,
                    claim_id TEXT NOT NULL,
                    result TEXT NOT NULL,
                    explanation TEXT,
                    UNIQUE (conclusion_id, claim_id),
                    FOREIGN KEY (conclusion_id, claim_id)
                        REFERENCES fact_claims(conclusion_id, claim_id)
                );

                CREATE TABLE IF NOT EXISTS historical_cases (
                    historical_case_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT NOT NULL,
                    conclusion_id INTEGER NOT NULL,
                    source_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    locator TEXT NOT NULL,
                    quoted_text TEXT NOT NULL,
                    content_fingerprint TEXT NOT NULL,
                    similarity_note TEXT,
                    UNIQUE (conclusion_id, source_id),
                    FOREIGN KEY (conclusion_id)
                        REFERENCES verification_conclusions(conclusion_id)
                );

                CREATE TABLE IF NOT EXISTS agent_state_checkpoints (
                    task_id TEXT NOT NULL,
                    agent_state_key TEXT NOT NULL,
                    business_revision INTEGER NOT NULL,
                    state_json TEXT NOT NULL,
                    safe_point TEXT NOT NULL,
                    saved_at TEXT NOT NULL,
                    PRIMARY KEY (task_id, agent_state_key),
                    FOREIGN KEY (task_id)
                        REFERENCES assessment_tasks(task_id)
                );

                CREATE TABLE IF NOT EXISTS quantitative_assessments (
                    task_id TEXT NOT NULL,
                    report_type TEXT NOT NULL,
                    probability REAL NOT NULL,
                    threshold REAL NOT NULL,
                    prediction INTEGER NOT NULL,
                    top_features_json TEXT NOT NULL,
                    benchmark_date TEXT,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (task_id, report_type),
                    FOREIGN KEY (task_id)
                        REFERENCES assessment_tasks(task_id)
                );

                CREATE TABLE IF NOT EXISTS comprehensive_judgments (
                    task_id TEXT PRIMARY KEY,
                    inquiry_likelihood TEXT NOT NULL,
                    overall_risk_level TEXT NOT NULL,
                    reasoning TEXT NOT NULL,
                    quantitative_consistency TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (task_id)
                        REFERENCES assessment_tasks(task_id)
                );

                CREATE TABLE IF NOT EXISTS comprehensive_judgment_core_risks (
                    task_id TEXT NOT NULL,
                    risk_point_id TEXT NOT NULL,
                    PRIMARY KEY (task_id, risk_point_id),
                    FOREIGN KEY (task_id)
                        REFERENCES comprehensive_judgments(task_id),
                    FOREIGN KEY (task_id, risk_point_id)
                        REFERENCES risk_points(task_id, risk_point_id)
                );

                CREATE TABLE IF NOT EXISTS business_submission_receipts (
                    task_id TEXT NOT NULL,
                    submission_key TEXT NOT NULL,
                    risk_point_id TEXT NOT NULL,
                    payload_fingerprint TEXT NOT NULL,
                    committed_revision INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (task_id, submission_key),
                    FOREIGN KEY (task_id, risk_point_id)
                        REFERENCES risk_points(task_id, risk_point_id)
                );

                CREATE TABLE IF NOT EXISTS llm_run_metrics (
                    metric_id    INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id      TEXT NOT NULL,
                    env_label    TEXT NOT NULL,
                    workflow_phase TEXT NOT NULL,
                    agent_name   TEXT NOT NULL,
                    model_calls  INTEGER NOT NULL DEFAULT 0,
                    input_tokens          INTEGER NOT NULL DEFAULT 0,
                    output_tokens         INTEGER NOT NULL DEFAULT 0,
                    cache_creation_tokens INTEGER NOT NULL DEFAULT 0,
                    cache_read_tokens     INTEGER NOT NULL DEFAULT 0,
                    model_seconds         REAL    NOT NULL DEFAULT 0,
                    wall_clock_seconds    REAL,
                    recorded_at  TEXT NOT NULL,
                    FOREIGN KEY (task_id)
                        REFERENCES assessment_tasks(task_id)
                );
                CREATE INDEX IF NOT EXISTS idx_llm_metrics_task
                    ON llm_run_metrics(task_id);
                CREATE INDEX IF NOT EXISTS idx_llm_metrics_env
                    ON llm_run_metrics(env_label);
                CREATE INDEX IF NOT EXISTS idx_fact_claims_task
                    ON fact_claims(task_id);
                CREATE INDEX IF NOT EXISTS idx_source_citations_task
                    ON source_citations(task_id);
                CREATE INDEX IF NOT EXISTS idx_fact_claim_reviews_task
                    ON fact_claim_reviews(task_id);
                CREATE INDEX IF NOT EXISTS idx_historical_cases_task
                    ON historical_cases(task_id);
                CREATE INDEX IF NOT EXISTS idx_business_audit_task
                    ON business_audit_records(task_id);

                CREATE TABLE IF NOT EXISTS agent_run_retries (
                    retry_id      INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id       TEXT NOT NULL,
                    env_label     TEXT NOT NULL,
                    agent_name    TEXT NOT NULL,
                    reason_type   TEXT NOT NULL,
                    occurrence    INTEGER NOT NULL DEFAULT 1,
                    last_detail   TEXT,
                    recorded_at   TEXT NOT NULL,
                    FOREIGN KEY (task_id)
                        REFERENCES assessment_tasks(task_id)
                );
                CREATE UNIQUE INDEX IF NOT EXISTS ux_agent_retries_dim
                    ON agent_run_retries(task_id, agent_name, reason_type);
                """,
            )
    @staticmethod
    def _ensure_compatible_schema(
        connection: sqlite3.Connection,
    ) -> None:
        existing_tables = {
            row["name"]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'",
            )
        }
        if not existing_tables - {"sqlite_sequence"}:
            return
        required_columns = {
            "assessment_tasks": {
                "task_id", "company_code", "company_name", "workflow_phase",
                "execution_condition", "revision",
            },
            "risk_hypotheses": {
                "task_id", "hypothesis_id", "description", "risk_type",
                "reason", "status", "discard_reason",
            },
            "risk_points": {
                "task_id", "risk_point_id", "hypothesis_id", "risk_type",
                "status",
            },
            "verification_conclusions": {
                "conclusion_id", "task_id", "risk_point_id", "version",
                "overview", "conclusion", "created_at",
            },
        }
        incompatible = [
            table
            for table, required in required_columns.items()
            if table not in existing_tables
            or not required.issubset(
                {
                    row["name"]
                    for row in connection.execute(f"PRAGMA table_info({table})")
                },
            )
        ]
        if incompatible:
            raise WorkflowStateError(
                "状态库版本不兼容：请重新初始化状态库（不支持自动迁移）；"
                f"不符合当前格式：{', '.join(incompatible)}",
            )

    @staticmethod
    def _insert_citations(
        connection: sqlite3.Connection,
        *,
        task_id: str,
        conclusion_id: int,
        citations: tuple[SourceCitationDraft | SourceCitationView, ...],
    ) -> None:
        for citation in citations:
            locator = _encode_locator(citation.locator)
            persisted_source = connection.execute(
                """
                SELECT title, locator
                FROM sources
                WHERE source_id = ?
                """,
                (citation.source_id,),
            ).fetchone()
            source_values = (
                citation.title,
                locator,
            )
            if persisted_source is None:
                connection.execute(
                    """
                    INSERT INTO sources (
                        source_id, title, locator,
                        content_fingerprint
                    ) VALUES (?, ?, ?, ?)
                    """,
                    (
                        citation.source_id,
                        *source_values,
                        citation.content_fingerprint,
                    ),
                )
            elif tuple(persisted_source) != source_values:
                raise WorkflowStateError("同一来源身份的元数据不一致")
            connection.execute(
                """
                INSERT INTO source_citations (
                    task_id, conclusion_id, claim_id, source_id,
                    purpose, quoted_text, content_fingerprint
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    task_id,
                    conclusion_id,
                    citation.claim_id,
                    citation.source_id,
                    citation.purpose,
                    citation.quote,
                    citation.content_fingerprint,
                ),
            )

    def _connect(self) -> sqlite3.Connection:
        if self._read_only:
            connection = sqlite3.connect(
                f"{self._database.resolve().as_uri()}?mode=ro",
                uri=True,
            )
        else:
            connection = sqlite3.connect(self._database)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = self._connect()
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    @staticmethod
    def _append_audit(
        connection: sqlite3.Connection,
        *,
        task_id: str,
        event_type: str,
        object_id: str,
        from_code: str | None,
        to_code: str,
        reason: str,
        actor: str,
        revision: int,
        conclusion_id: int | None = None,
    ) -> None:
        connection.execute(
            """
            INSERT INTO business_audit_records (
                task_id, event_type, object_id, from_code, to_code,
                reason, actor, revision, conclusion_id, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                task_id,
                event_type,
                object_id,
                from_code,
                to_code,
                reason,
                actor,
                revision,
                conclusion_id,
                _utc_now(),
            ),
        )


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _encode_locator(locator: SourceLocator) -> str:
    return json.dumps(
        {
            "document_reference": locator.document_reference,
            "page_numbers": locator.page_numbers,
            "printed_pages": locator.printed_pages,
            "section": locator.section,
            "passage_reference": locator.passage_reference,
        },
        ensure_ascii=False,
        sort_keys=True,
    )


def _decode_locator(value: str) -> SourceLocator:
    payload = json.loads(value)
    return SourceLocator(
        document_reference=payload["document_reference"],
        page_numbers=tuple(payload["page_numbers"]),
        printed_pages=tuple(payload["printed_pages"]),
        section=payload["section"],
        passage_reference=payload["passage_reference"],
    )
