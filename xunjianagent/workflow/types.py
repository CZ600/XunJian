"""研判工作流的稳定状态代码与阶段行为契约。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol, runtime_checkable

from xunjianagent.sources import EvidenceSelection, SourceKind, SourceLocator

class WorkflowPhase(StrEnum):
    RISK_HYPOTHESIS = "risk_hypothesis"
    RISK_VERIFICATION = "risk_verification"
    EVIDENCE_TRACING = "evidence_tracing"
    REPORT_GENERATION = "report_generation"
    COMPLETED = "completed"


class ExecutionCondition(StrEnum):
    READY = "ready"
    RUNNING = "running"
    RETRYABLE_FAILURE = "retryable_failure"
    HUMAN_INTERVENTION = "human_intervention"


class TaskInterruptedError(RuntimeError):
    """任务在合作式安全点响应了用户中断。"""

    def __init__(self, reason: str) -> None:
        super().__init__("研判任务已由用户中断")
        self.reason = reason


class AgentStateRecoveryStatus(StrEnum):
    COMPATIBLE = "compatible"
    STALE = "stale"
    MISSING = "missing"


class HypothesisStatus(StrEnum):
    PENDING = "pending"
    PROCESSED = "processed"
    DISCARDED = "discarded"
    SKIPPED = "skipped"


class HypothesisSubmissionAction(StrEnum):
    CREATED = "created"
    UPDATED = "updated"


class RiskPointStatus(StrEnum):
    PROVISIONALLY_CONFIRMED = "provisionally_confirmed"
    ACCEPTED = "accepted"
    RETURNED = "returned"
    DISCARDED = "discarded"


class EvidencePurpose(StrEnum):
    SUPPORT = "support"
    CONTRADICT = "contradict"
    BACKGROUND = "background"


class FactClaimReviewResult(StrEnum):
    SUPPORTED = "supported"
    CONTRADICTED = "contradicted"
    INSUFFICIENT = "insufficient"


@dataclass(frozen=True, slots=True)
class RiskHypothesisInput:
    hypothesis_id: str
    description: str
    risk_type: str = ""
    reason: str = ""


@dataclass(frozen=True, slots=True)
class FactClaimDraft:
    claim_id: str
    statement: str


@dataclass(frozen=True, slots=True)
class FactClaimReviewDraft:
    claim_id: str
    result: FactClaimReviewResult
    explanation: str | None = None

    def __post_init__(self) -> None:
        explanation = (
            self.explanation.strip()
            if self.explanation is not None
            else None
        )
        object.__setattr__(self, "explanation", explanation or None)
        if (
            self.result != FactClaimReviewResult.SUPPORTED
            and not explanation
        ):
            raise WorkflowStateError("已反驳或证据不足必须填写复核说明")


@dataclass(frozen=True, slots=True)
class FactClaimReviewView:
    claim_id: str
    result: FactClaimReviewResult
    explanation: str | None = None


@dataclass(frozen=True, slots=True, init=False)
class SourceCitationDraft:
    claim_id: str
    source_id: str
    purpose: EvidencePurpose
    title: str
    locator: SourceLocator
    quote: str
    content_fingerprint: str

    def __init__(
        self,
        selection: EvidenceSelection,
        *,
        claim_id: str,
        purpose: EvidencePurpose,
    ) -> None:
        if selection.source_identity.kind not in (
            SourceKind.COMPANY,
            SourceKind.DATABASE,
        ):
            raise WorkflowStateError("来源引用只能使用公司材料或数据库快照")
        object.__setattr__(self, "claim_id", claim_id)
        object.__setattr__(self, "source_id", selection.source_identity.source_id)
        object.__setattr__(self, "purpose", purpose)
        object.__setattr__(self, "title", selection.title)
        object.__setattr__(self, "locator", selection.locator)
        object.__setattr__(self, "quote", selection.quoted_text)
        object.__setattr__(self, "content_fingerprint", selection.content_fingerprint)

    @classmethod
    def from_selection(
        cls,
        selection: EvidenceSelection,
        *,
        claim_id: str,
        purpose: EvidencePurpose,
    ) -> SourceCitationDraft:
        return cls(selection, claim_id=claim_id, purpose=purpose)


@dataclass(frozen=True, slots=True, init=False)
class SourceCitationView:
    claim_id: str
    source_id: str
    purpose: EvidencePurpose
    title: str
    locator: SourceLocator
    quote: str
    content_fingerprint: str

    def __init__(
        self,
        *,
        claim_id: str,
        source_id: str,
        purpose: EvidencePurpose,
        title: str,
        locator: SourceLocator,
        quote: str,
        content_fingerprint: str,
    ) -> None:
        object.__setattr__(self, "claim_id", claim_id)
        object.__setattr__(self, "source_id", source_id)
        object.__setattr__(self, "purpose", purpose)
        object.__setattr__(self, "title", title)
        object.__setattr__(self, "locator", locator)
        object.__setattr__(self, "quote", quote)
        object.__setattr__(self, "content_fingerprint", content_fingerprint)


@dataclass(frozen=True, slots=True, init=False)
class HistoricalCaseDraft:
    source_id: str
    title: str
    locator: SourceLocator
    quote: str
    content_fingerprint: str
    similarity_note: str | None

    def __init__(
        self,
        selection: EvidenceSelection,
        *,
        similarity_note: str | None = None,
    ) -> None:
        if selection.source_identity.kind != SourceKind.HISTORICAL_CASE:
            raise WorkflowStateError("历史案例只能使用已读取的案例材料")
        object.__setattr__(self, "source_id", selection.source_identity.source_id)
        object.__setattr__(self, "title", selection.title)
        object.__setattr__(self, "locator", selection.locator)
        object.__setattr__(self, "quote", selection.quoted_text)
        object.__setattr__(self, "content_fingerprint", selection.content_fingerprint)
        note = similarity_note.strip() if similarity_note is not None else None
        object.__setattr__(self, "similarity_note", note or None)

    @classmethod
    def from_selection(
        cls,
        selection: EvidenceSelection,
        *,
        similarity_note: str | None = None,
    ) -> HistoricalCaseDraft:
        return cls(selection, similarity_note=similarity_note)


@dataclass(frozen=True, slots=True)
class HistoricalCaseView:
    source_id: str
    title: str
    locator: SourceLocator
    quote: str
    content_fingerprint: str
    similarity_note: str | None = None


@dataclass(frozen=True, slots=True)
class VerificationConclusionDraft:
    overview: str
    conclusion: str
    claims: tuple[FactClaimDraft, ...]
    citations: tuple[SourceCitationDraft, ...]


@dataclass(frozen=True, slots=True)
class FactClaimView:
    claim_id: str
    statement: str


@dataclass(frozen=True, slots=True)
class VerificationConclusionView:
    version: int
    overview: str
    conclusion: str
    claims: tuple[FactClaimView, ...]
    citations: tuple[SourceCitationView, ...]
    fact_claim_reviews: tuple[FactClaimReviewView, ...] = ()
    historical_cases: tuple[HistoricalCaseView, ...] = ()


@dataclass(frozen=True, slots=True)
class RiskHypothesisView:
    hypothesis_id: str
    description: str
    status: HypothesisStatus
    risk_type: str = ""
    """风险类型，对应风险标签目录中的标签名。

    由风险假设阶段填入；预置风险（未经假设阶段）为空字符串。验证阶段将其作为
    定位相关章节、组织针对性核验的线索，但不作为结论依据。"""

    reason: str = ""
    """风险假设阶段的形成理由（待核验命题）。

    由风险假设阶段填入；预置风险为空字符串。验证阶段应将其视为待核验命题，
    通过独立阅读公司原文判断其是否成立，不可直接采信。"""

    discard_reason: str | None = None


@dataclass(frozen=True, slots=True)
class RiskPointView:
    risk_point_id: str
    hypothesis_id: str | None
    status: RiskPointStatus
    risk_type: str
    conclusions: tuple[VerificationConclusionView, ...]

    @property
    def overview(self) -> str:
        return self.conclusions[-1].overview


@dataclass(frozen=True, slots=True)
class RiskPointSummaryView:
    """列表页所需的极简风险点概要（不含结论嵌套）。"""

    risk_point_id: str
    status: RiskPointStatus
    risk_type: str = ""


@dataclass(frozen=True, slots=True)
class AuditRecord:
    event_type: str
    object_id: str
    from_code: str | None
    to_code: str
    reason: str
    actor: str
    revision: int
    conclusion_id: int | None = None


@dataclass(frozen=True, slots=True)
class QuantitativeFeatureContributionView:
    """LightGBM 返回的一项特征贡献度。"""

    rank: int
    feature: str
    gain: float
    split: float
    cn_name: str
    meaning: str


@dataclass(frozen=True, slots=True)
class QuantitativeAssessmentView:
    """风险验证阶段保存、报告阶段只读消费的任务级量化评估。"""

    report_type: str
    probability: float
    threshold: float
    prediction: int
    top_features: tuple[QuantitativeFeatureContributionView, ...]
    benchmark_date: str | None = None
    """量化预测实际取用的样本披露日（特征表 t），用于报告展示基准时间。"""


class InquiryLikelihood(StrEnum):
    """模型风险等级的内部枚举值。"""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class OverallRiskLevel(StrEnum):
    """综合风险等级的标准定级。"""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


@dataclass(frozen=True, slots=True)
class ComprehensiveJudgmentView:
    """报告生成阶段形成的任务级综合研判结论。

    等级由系统根据量化评估确定，文字研判由报告生成 Agent 提交；它是报告阶段
    的只读产物，不修改风险/结论/证据等业务状态。
    """

    inquiry_likelihood: InquiryLikelihood
    """模型风险等级（兼容现有内部字段名）。"""

    overall_risk_level: OverallRiskLevel
    """融合问询概率后的综合风险等级。"""

    reasoning: str
    """研判推理：综合定性证据如何得出该判定（权衡轻重、相互印证）。"""

    core_risk_point_ids: tuple[str, ...]
    """从当前任务已采信风险中选出的核心风险身份集合。"""

    quantitative_consistency: str
    """定量印证分析：与量化模型是否一致；多模型分歧时如何取舍。"""


@dataclass(frozen=True, slots=True)
class ComprehensiveJudgmentSubmission:
    """报告生成 Agent 经受控工具提交的文字综合研判内容。"""

    reasoning: str
    core_risk_point_ids: tuple[str, ...]
    quantitative_consistency: str
    actor: str


@dataclass(frozen=True, slots=True)
class AssessmentTaskView:
    task_id: str
    company_code: str
    company_name: str
    workflow_phase: WorkflowPhase
    execution_condition: ExecutionCondition
    revision: int
    archived_at: str | None
    risk_hypotheses: tuple[RiskHypothesisView, ...]
    risk_points: tuple[RiskPointView, ...]
    audit_records: tuple[AuditRecord, ...]
    report_path: str | None
    quantitative_assessments: tuple[QuantitativeAssessmentView, ...] = ()
    comprehensive_judgment: ComprehensiveJudgmentView | None = None
    benchmark_report_type: str = "年报"
    """基准报告期：任务针对的报告类型（年报/一季报/半年报/三季报）。"""

    benchmark_year: int | None = None
    """基准报告期：披露年（与文档信息库索引年份、特征表样本披露日年份同源）。
    None 表示任务未固化基准，由执行层按文档库最新报告惰性回填。"""


@dataclass(frozen=True, slots=True)
class AssessmentTaskSummaryView:
    """列表页所需的极简任务概要，避免加载结论/证据/审计等重嵌套。"""

    task_id: str
    company_code: str
    company_name: str
    workflow_phase: WorkflowPhase
    execution_condition: ExecutionCondition
    revision: int
    archived_at: str | None
    report_available: bool
    risk_points: tuple[RiskPointSummaryView, ...]
    benchmark_report_type: str = "年报"
    benchmark_year: int | None = None


@dataclass(frozen=True, slots=True)
class RiskPointSubmission:
    hypothesis_id: str | None
    risk_point_id: str | None
    target_status: RiskPointStatus
    risk_type: str | None
    actor: str
    conclusion: VerificationConclusionDraft
    expected_conclusion_version: int | None = None


@dataclass(frozen=True, slots=True)
class RiskHypothesisCompletion:
    hypothesis_id: str
    actor: str


@dataclass(frozen=True, slots=True)
class RiskHypothesisDiscard:
    hypothesis_id: str
    discard_reason: str
    actor: str


@dataclass(frozen=True, slots=True)
class RiskHypothesisSkip:
    """未执行核查而直接关闭待处置风险假设，须附跳过理由。

    跳过不表达该方向无风险；与 DISCARDED（核查后未形成风险点）严格区分。
    """

    hypothesis_id: str
    skip_reason: str
    actor: str


@dataclass(frozen=True, slots=True)
class RiskVerificationCompletion:
    actor: str


RiskVerificationCommand = (
    RiskPointSubmission
    | RiskHypothesisCompletion
    | RiskHypothesisDiscard
    | RiskHypothesisSkip
    | RiskVerificationCompletion
)


@dataclass(frozen=True, slots=True)
class StageOutcome:
    """仅供脚本化测试描述无业务语义的阶段叙述。"""

    narrative: str
    submission: RiskPointReviewSubmission | None = None


@dataclass(frozen=True, slots=True)
class RiskPointReviewSubmission:
    risk_point_id: str
    expected_status: RiskPointStatus
    target_status: RiskPointStatus
    reason: str
    actor: str
    fact_claim_reviews: tuple[FactClaimReviewDraft, ...] = ()
    historical_cases: tuple[HistoricalCaseDraft, ...] = ()
    expected_conclusion_version: int | None = None


@dataclass(frozen=True, slots=True)
class HypothesisSubmission:
    """风险假设阶段的受控提交。"""

    hypothesis_id: str
    """新生成的假设 ID。"""

    description: str
    """风险描述。"""

    risk_type: str
    """对应风险标签目录中的一级标签。"""

    expected_status: HypothesisStatus
    """此阶段固定为 PENDING。"""

    reason: str
    """形成该假设的理由。"""

    actor: str


@dataclass(frozen=True, slots=True)
class HypothesisSubmissionResult:
    """风险假设提交的持久化结果。"""

    hypothesis_id: str
    risk_type: str
    action: HypothesisSubmissionAction


@dataclass(frozen=True, slots=True)
class RiskHypothesisPhaseCompletion:
    """显式完成风险假设阶段（仿 RiskVerificationCompletion）。

    单条假设提交不推进阶段；本命令是阶段唯一出口，允许零条假设收口。
    """

    actor: str


RiskHypothesisCommand = HypothesisSubmission | RiskHypothesisPhaseCompletion


@dataclass(frozen=True, slots=True)
class ReportOutcome:
    """报告阶段行为返回的可持久化报告内容。"""

    narrative: str
    content: str
    actor: str


RiskPointReviewCommitter = Callable[
    [RiskPointReviewSubmission],
    AssessmentTaskView,
]
RiskVerificationCommitter = Callable[[RiskVerificationCommand], AssessmentTaskView]
QuantitativeAssessmentCommitter = Callable[
    [str, QuantitativeAssessmentView],
    None,
]
ComprehensiveJudgmentCommitter = Callable[
    [ComprehensiveJudgmentSubmission],
    AssessmentTaskView,
]

HypothesisSubmissionCommitter = Callable[
    ["HypothesisSubmission"],
    AssessmentTaskView,
]
RiskHypothesisCommandCommitter = Callable[
    [RiskHypothesisCommand],
    AssessmentTaskView,
]


class RiskHypothesisRunner(Protocol):
    """一次接收当前风险假设阶段的主 Agent 接缝。"""

    def run(
        self,
        task: AssessmentTaskView,
        submit: RiskHypothesisCommandCommitter,
    ) -> None: ...


class RiskVerificationRunner(Protocol):
    """一次接收当前风险验证阶段全部可处理风险的主 Agent 接缝。"""

    def run(
        self,
        task: AssessmentTaskView,
        submit: RiskVerificationCommitter,
    ) -> None: ...


class EvidenceTracingRunner(Protocol):
    """一次接收当前证据溯源阶段全部可复核风险的主 Agent 接缝。"""

    def run(
        self,
        task: AssessmentTaskView,
        submit: RiskPointReviewCommitter,
    ) -> None: ...


class ReportGenerationRunner(Protocol):
    """读取收敛状态并通过受控入口提交综合研判的 Agent 接缝。"""

    def run(
        self,
        task: AssessmentTaskView,
        submit: ComprehensiveJudgmentCommitter,
    ) -> None: ...


AgentStateCheckpointSaver = Callable[[str, str], int]


@dataclass(frozen=True, slots=True)
class AgentStateRecovery:
    """一次 AgentState 恢复判定及其后续安全点保存入口。"""

    status: AgentStateRecoveryStatus
    business_revision: int
    checkpoint_revision: int | None
    state_json: str | None
    save: AgentStateCheckpointSaver


@runtime_checkable
class RecoverableRiskHypothesisRunner(RiskHypothesisRunner, Protocol):
    """支持按业务修订号恢复 AgentState 的风险假设主 Agent。"""

    agent_state_key: str

    def run_with_recovery(
        self,
        task: AssessmentTaskView,
        submit: RiskHypothesisCommandCommitter,
        recovery: AgentStateRecovery,
    ) -> None: ...


@runtime_checkable
class RecoverableRiskVerificationRunner(Protocol):
    """支持按业务修订号恢复 AgentState 的风险验证主 Agent。"""

    agent_state_key: str

    def run_with_recovery(
        self,
        task: AssessmentTaskView,
        submit: RiskVerificationCommitter,
        recovery: AgentStateRecovery,
    ) -> None: ...


class WorkflowStateError(RuntimeError):
    """持久状态不满足受控提交或运行条件。"""
