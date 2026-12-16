"""API 层稳定请求与响应模型。"""

from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints, model_validator

from xunjianagent.workflow import (
    EvidencePurpose,
    ExecutionCondition,
    InquiryLikelihood,
    OverallRiskLevel,
    HypothesisStatus,
    RiskPointStatus,
    WorkflowPhase,
)

class RiskHypothesisCreate(BaseModel):
    """创建任务时提交的一项风险假设。"""

    hypothesis_id: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=128),
    ]
    description: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=5000),
    ]


class CreateAssessmentTaskRequest(BaseModel):
    """创建研判任务的请求。

    risks 为空时从风险假设阶段起步，由风险假设 Agent 根据公司信息库
    自主生成待验证风险。
    """

    company_code: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=64),
    ]
    company_name: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=256),
    ]
    risk_hypotheses: list[RiskHypothesisCreate] = Field(
        default_factory=list,
        max_length=100,
    )
    benchmark_report_type: Literal["年报", "一季报", "半年报", "三季报"] = "年报"
    """基准报告期：报告类型（默认年报）。"""

    benchmark_year: int | None = Field(default=None, ge=2000, le=2100)
    """基准报告期：披露年；缺省时由文档信息库按最新一期报告解析。"""

    @model_validator(mode="after")
    def validate_unique_hypothesis_ids(self) -> "CreateAssessmentTaskRequest":
        hypothesis_ids = [item.hypothesis_id for item in self.risk_hypotheses]
        if len(hypothesis_ids) != len(set(hypothesis_ids)):
            raise ValueError("同一研判任务中的风险假设编号不能重复")
        return self


class InterruptAssessmentTaskRequest(BaseModel):
    """用户请求合作式中断时提交的审计原因。"""

    reason: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=1000),
    ]


class SourceLocatorResponse(BaseModel):
    """证据在原始文档中的稳定定位。"""

    document_reference: str
    page_numbers: list[int]
    printed_pages: list[int]
    section: str | None
    passage_reference: str | None


class SourceCitationResponse(BaseModel):
    """绑定到事实主张的一项来源引用。"""

    source_id: str
    purpose: EvidencePurpose
    title: str
    locator: SourceLocatorResponse
    quote: str
    content_fingerprint: str


class FactClaimResponse(BaseModel):
    """结论中的一项可独立核验事实主张。"""

    claim_id: str
    statement: str
    citations: list[SourceCitationResponse]


class HistoricalCaseResponse(BaseModel):
    """直接支持一版验证结论的历史案例。"""

    source_id: str
    title: str
    locator: SourceLocatorResponse
    quote: str
    content_fingerprint: str
    similarity_note: str | None


class VerificationConclusionResponse(BaseModel):
    """风险验证结论的一个不可覆盖版本。"""

    version: int
    overview: str
    conclusion: str
    claims: list[FactClaimResponse]
    historical_cases: list[HistoricalCaseResponse]


class RiskHypothesisResponse(BaseModel):
    """风险验证需要处理的题目。"""

    hypothesis_id: str
    description: str
    risk_type: str
    reason: str
    status: HypothesisStatus
    discard_reason: str | None


class RiskPointResponse(BaseModel):
    """经过风险验证形成的独立风险点。"""

    risk_point_id: str
    hypothesis_id: str | None
    risk_type: str
    status: RiskPointStatus
    conclusions: list[VerificationConclusionResponse]


class RiskPointSummaryResponse(BaseModel):
    """列表页所需的极简风险点概要（不含结论）。"""

    risk_point_id: str
    risk_type: str
    status: RiskPointStatus


class QuantitativeFeatureContributionResponse(BaseModel):
    """LightGBM 返回的一项特征贡献度。"""

    rank: int
    feature: str
    gain: float
    split: float
    cn_name: str
    meaning: str


class QuantitativeAssessmentResponse(BaseModel):
    """风险验证阶段保存、报告阶段只读消费的任务级量化评估。"""

    report_type: str
    probability: float
    threshold: float
    prediction: int
    top_features: list[QuantitativeFeatureContributionResponse]
    benchmark_date: str | None = None
    """量化预测实际取用的样本披露日，用于报告展示基准时间。"""


class ComprehensiveJudgmentResponse(BaseModel):
    """报告阶段只读产出的任务级综合研判结论。

    综合「已采信/已丢弃风险的定性证据」与「LightGBM 量化评估」，回答目标
    公司是否可能被监管问询、整体风险有多大，并给出研判推理与定量印证分析。
    """

    inquiry_likelihood: InquiryLikelihood
    overall_risk_level: OverallRiskLevel
    reasoning: str
    core_risk_point_ids: list[str]
    quantitative_consistency: str


class AuditRecordResponse(BaseModel):
    """业务状态变更审计记录。"""

    event_type: str
    object_id: str
    from_code: str | None
    to_code: str
    reason: str
    actor: str
    revision: int
    conclusion_id: int | None


class AssessmentTaskResponse(BaseModel):
    """不泄露服务器文件路径的完整研判任务视图。"""

    task_id: str
    company_code: str
    company_name: str
    workflow_phase: WorkflowPhase
    execution_condition: ExecutionCondition
    revision: int
    archived_at: str | None
    risk_hypotheses: list[RiskHypothesisResponse]
    risk_points: list[RiskPointResponse]
    audit_records: list[AuditRecordResponse]
    quantitative_assessments: list[QuantitativeAssessmentResponse] = Field(
        default_factory=list,
    )
    comprehensive_judgment: ComprehensiveJudgmentResponse | None = None
    benchmark_report_type: str = "年报"
    """基准报告期：任务针对的报告类型（年报/一季报/半年报/三季报）。"""

    benchmark_year: int | None = None
    """基准报告期：披露年（与文档信息库索引年份同源）。"""

    report_available: bool


class AssessmentTaskSummaryResponse(BaseModel):
    """列表页所需的极简任务概要（不含结论/证据/审计等重嵌套）。"""

    task_id: str
    company_code: str
    company_name: str
    workflow_phase: WorkflowPhase
    execution_condition: ExecutionCondition
    revision: int
    archived_at: str | None
    risk_points: list[RiskPointSummaryResponse]
    report_available: bool
    benchmark_report_type: str = "年报"
    benchmark_year: int | None = None


class AssessmentTaskListResponse(BaseModel):
    """任务列表响应。"""

    items: list[AssessmentTaskSummaryResponse]
    total: int


class TaskRunResponse(BaseModel):
    """一次后台执行记录。"""

    run_id: str
    task_id: str
    state: Literal[
        "queued",
        "running",
        "interrupting",
        "interrupted",
        "succeeded",
        "failed",
    ]
    requested_at: str
    started_at: str | None
    finished_at: str | None
    error_type: str | None
    error_message: str | None
    interruption_requested_at: str | None
    interruption_reason: str | None


class AssessmentTaskStatusResponse(BaseModel):
    """业务状态与最近一次进程内运行状态。"""

    task_id: str
    workflow_phase: WorkflowPhase
    execution_condition: ExecutionCondition
    revision: int
    run: TaskRunResponse | None


class HealthResponse(BaseModel):
    """服务健康状态。"""

    status: str = Field(description="服务状态；健康时固定为 ok。")
    service: str = Field(description="服务名称。")
    version: str = Field(description="询鉴服务版本。")
    model_configured: bool = Field(
        description="当前进程是否具备完整的模型环境配置。",
    )


class ErrorResponse(BaseModel):
    """统一错误响应。"""

    detail: str = Field(description="不包含敏感信息的错误说明。")


# ------------------------------------------------------------------ #
# 历史记录浏览：LLM 指标 / 重试错误 / 对话明细
# ------------------------------------------------------------------ #


class LlmMetricItem(BaseModel):
    """单个 agent 的 LLM 指标记录。"""

    env_label: str = Field(description="运行环境标识（base_url+model 派生）。")
    workflow_phase: str = Field(description="工作流阶段。")
    agent_name: str = Field(description="阶段主 Agent 名称。")
    model_calls: int = Field(description="模型调用次数。")
    input_tokens: int = Field(description="输入 token 总量。")
    output_tokens: int = Field(description="输出 token 总量。")
    cache_creation_tokens: int = Field(description="缓存创建 token。")
    cache_read_tokens: int = Field(description="缓存读取 token。")
    model_seconds: float = Field(description="模型调用累计耗时（秒）。")
    wall_clock_seconds: float | None = Field(
        description="任务墙钟耗时（秒），各 agent 行相同。",
    )


class LlmMetricsResponse(BaseModel):
    """任务级 LLM 指标响应。"""

    task_id: str
    metrics: list[LlmMetricItem]


class RetryItem(BaseModel):
    """单个维度的重试/错误记录。"""

    env_label: str
    agent_name: str = Field(description="归属：agent 名 / <executor> / <task>。")
    reason_type: str = Field(
        description="phase_idle_retry / model_call_error / task_failure 等。",
    )
    occurrence: int = Field(description="本任务此维度累计次数。")
    last_detail: str | None = Field(description="最近一次的摘要或错误类型。")


class RunRetriesResponse(BaseModel):
    """任务级重试/错误响应。"""

    task_id: str
    retries: list[RetryItem]


class ConversationEventResponse(BaseModel):
    """单条对话事件的精简视图。"""

    line: int = Field(description="JSONL 行号（0 基）。")
    ts: str | None = None
    kind: str | None = Field(description="事件类型。")
    record: object | None = Field(
        description="事件载荷（model/tool 完整对象）。",
    )


class ConversationPageResponse(BaseModel):
    """对话明细分页响应。"""

    task_id: str
    total: int = Field(description="文件总行数。")
    offset: int
    limit: int
    has_more: bool
    events: list[ConversationEventResponse]


class ConversationCallDetailResponse(BaseModel):
    """单次调用的对话明细响应（input/output/error 按文件序）。"""

    task_id: str
    agent: str = Field(description="Agent 名。")
    call: int = Field(description="Agent 实例内的调用编号。")
    kind: Literal["model", "tool"] = Field(description="调用类型。")
    occurrence: int = Field(description="同类型、同编号调用的出现次数。")
    events: list[ConversationEventResponse] = Field(
        default_factory=list,
        description="该次调用匹配到的全部对话记录。",
    )


class EvolutionTaskOutcomeItem(BaseModel):
    """自进化：单条任务结局核验记录。"""

    task_id: str
    run_kind: str = Field(description="backtest / backtest-rehearsal / live。")
    company_code: str
    benchmark_report_type: str
    benchmark_year: int
    actual_inquired: bool
    window_check: str = Field(description="consistent / mismatch / unchecked。")
    outcome_evidence: dict[str, object] = Field(default_factory=dict)
    window_letters: list[dict[str, object]] = Field(default_factory=list)
    created_at: str


class EvolutionOutcomeListResponse(BaseModel):
    """自进化：任务结局清单。"""

    outcomes: list[EvolutionTaskOutcomeItem]


class EvolutionRunKindStats(BaseModel):
    """自进化：按 run_kind 的记录条数。"""

    run_kind: str
    task_outcomes: int = 0
    reason_diffs: int = 0
    postmortems: int = 0
    experience_patterns: int = 0


class EvolutionOverviewResponse(BaseModel):
    """自进化：看板概览（结局/复盘统计 + 模式/提案计数）。"""

    stats: list[EvolutionRunKindStats]
    pattern_counts: dict[str, int] = Field(
        description="按维度（coverage/calibration/quality）的模式条数。",
    )
    proposal_counts: dict[str, int] = Field(description="按状态的提案条数。")


class ExperiencePatternItem(BaseModel):
    """自进化：单条经验模式。"""

    pattern_id: int
    pattern_key: str = Field(description="{dimension}/{direction}/{stage}/{scope}。")
    dimension: str
    stage: str
    run_kind: str
    occurrence_count: int
    evidence_task_ids: list[str]
    stats: dict[str, object] = Field(default_factory=dict)
    created_at: str


class EvolutionPatternListResponse(BaseModel):
    """自进化：经验模式清单。"""

    patterns: list[ExperiencePatternItem]


class ImprovementProposalItem(BaseModel):
    """自进化：单条改进提案。"""

    proposal_id: int
    proposal_type: str = Field(description="data / catalog / semantic。")
    content: dict[str, object] = Field(description="标题/问题/建议/受影响阶段。")
    evidence: dict[str, object] = Field(description="模式引用与证据任务。")
    proposal_key: str
    status: str = Field(
        description="draft / submitted / approved / rejected / applied。",
    )
    review_note: str
    created_at: str
    updated_at: str


class LoginRequest(BaseModel):
    """登录请求。"""

    username: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=64),
    ]
    password: Annotated[
        str,
        StringConstraints(min_length=1, max_length=128),
    ]


class LoginResponse(BaseModel):
    """登录成功响应；明文令牌只在此处出现一次。"""

    token: str
    token_type: str = "bearer"
    username: str
    expires_at: str


class AuthenticatedUserResponse(BaseModel):
    """当前会话用户信息。"""

    username: str
    created_at: str
    updated_at: str


class EvolutionProposalListResponse(BaseModel):
    """自进化：提案清单。"""

    proposals: list[ImprovementProposalItem]


class ProposalEvidenceTaskSummary(BaseModel):
    """自进化：提案证据链中的任务摘要（结局 + 三维评分）。"""

    task_id: str
    run_kind: str | None = None
    company_code: str | None = None
    benchmark_year: int | None = None
    actual_inquired: bool | None = None
    window_check: str | None = None
    calibration: dict[str, object] | None = None
    coverage: dict[str, object] | None = None
    quality: dict[str, object] | None = None


class ProposalDetailResponse(BaseModel):
    """自进化：提案详情 + 证据链（关联模式与证据任务摘要）。"""

    proposal: ImprovementProposalItem
    patterns: list[ExperiencePatternItem] = Field(
        description="提案引用的经验模式行。",
    )
    evidence_tasks: list[ProposalEvidenceTaskSummary] = Field(
        description="证据任务的结局与三维评分摘要（上限 50）。",
    )


class ProposalReviewRequest(BaseModel):
    """自进化：提案审查请求。"""

    approved: bool = Field(description="true=批准，false=驳回。")
    note: str = Field(min_length=1, description="审查意见（必填）。")


class PipelineRunResponse(BaseModel):
    """自进化：总结管线运行结果摘要（手动触发响应）。"""

    run_id: int
    status: str = Field(description="completed / failed。")
    triggered_by: str = Field(description="manual / daily。")
    started_at: str
    finished_at: str
    live_recorded: int = Field(description="本次入账的 live 结局条数。")
    live_pending: int = Field(description="观察窗口未关闭而跳过的任务数。")
    patterns_total: int = Field(description="聚合产出的经验模式条数。")
    proposals_created: int = Field(description="本次新建提案条数。")
    lessons_created: int = Field(
        default=0,
        description="本次起草的记忆条目（lesson）条数。",
    )
    error: str | None = Field(default=None, description="失败原因（成功为空）。")


class PipelineLastRunResponse(BaseModel):
    """自进化：最近一次总结管线运行摘要（从未运行为全空字段）。"""

    run_id: int | None = None
    status: str | None = None
    triggered_by: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    live_recorded: int | None = None
    live_pending: int | None = None
    patterns_total: int | None = None
    proposals_created: int | None = None
    lessons_created: int | None = None
    error: str | None = None


class LessonItem(BaseModel):
    """自进化：单条记忆条目（lesson）。"""

    lesson_id: int
    pattern_key: str = Field(description="来源经验模式键（去重键）。")
    dimension: str = Field(description="coverage / calibration / quality。")
    stage: str = Field(description="注入目标研判阶段。")
    tag_key: str = Field(description="适用目录标签；* 为通配。")
    statement: str = Field(description="一句式教训表述。")
    evidence: dict[str, object] = Field(
        description="证据：任务清单、计数、来源性质、批准基准等。",
    )
    run_kind: str = Field(description="backtest / live。")
    status: str = Field(
        description="draft / active / rejected / retired。",
    )
    live_allowed: bool = Field(
        description="回测来源是否已放行注入真实任务。",
    )
    review_note: str
    retire_reason: str
    retire_candidate: bool = Field(
        description="关联模式计数持续增长（教训未起效）的提示标记。",
    )
    approved_at: str
    retired_at: str
    created_at: str
    updated_at: str


class LessonListResponse(BaseModel):
    """自进化：记忆条目清单。"""

    lessons: list[LessonItem]


class LessonApproveRequest(BaseModel):
    """自进化：批准记忆条目请求。"""

    note: str = Field(default="", description="批准意见（可选）。")
    live_allowed: bool | None = Field(
        default=None,
        description="回测来源条目批准时是否同时放行 live；缺省保持分档默认。",
    )


class LessonRejectRequest(BaseModel):
    """自进化：驳回记忆条目草稿请求。"""

    note: str = Field(min_length=1, description="审查意见（必填）。")


class LessonRetireRequest(BaseModel):
    """自进化：退休生效中记忆条目请求。"""

    reason: str = Field(min_length=1, description="退休原因（必填）。")


class LessonLiveAllowedRequest(BaseModel):
    """自进化：回测来源条目 live 放行/收回请求。"""

    allowed: bool = Field(description="true=放行注入，false=收回。")


class UserListResponse(BaseModel):
    """用户列表响应；不包含任何口令材料。"""

    items: list[AuthenticatedUserResponse]
    total: int


class ChangePasswordRequest(BaseModel):
    """修改本人密码的请求。"""

    old_password: Annotated[
        str,
        StringConstraints(min_length=1, max_length=128),
    ]
    new_password: Annotated[
        str,
        StringConstraints(min_length=1, max_length=128),
    ]


# ------------------------------------------------------------------ #
# Skill 库：内置核查 Skill 的只读浏览
# ------------------------------------------------------------------ #


class SkillGroupSummary(BaseModel):
    """未绑定 Skill 的验证组摘要。"""

    key: str = Field(description="验证组稳定标识。")
    label: str = Field(description="验证组中文名。")
    primary_categories: list[str] = Field(description="该组负责的一级风险类型。")


class SkillListItem(BaseModel):
    """Skill 库列表条目：单个内置 Skill 的元数据与绑定关系。"""

    name: str = Field(description="Skill 目录名（即 frontmatter name）。")
    display_name: str = Field(description="界面显示名（agents/openai.yaml，缺省回退验证组名）。")
    description: str = Field(description="SKILL.md frontmatter 的用途描述。")
    group_key: str = Field(description="绑定验证组的稳定标识。")
    group_label: str = Field(description="绑定验证组的中文名。")
    primary_categories: list[str] = Field(description="该 Skill 覆盖的一级风险类型。")
    reference_names: list[str] = Field(description="references/ 下指导文件名清单。")


class SkillLibraryResponse(BaseModel):
    """Skill 库列表响应，附未绑定 Skill 的验证组，保证映射完整可见。"""

    skills: list[SkillListItem]
    groups_without_skill: list[SkillGroupSummary]


class SkillReferenceItem(BaseModel):
    """单个 references 指导文件的全文。"""

    filename: str = Field(description="references/ 下的文件名。")
    markdown: str = Field(description="文件全文（Markdown）。")


class SkillDetailResponse(BaseModel):
    """单个 Skill 的详情：SKILL.md 全文与全部 references 指导文件。"""

    name: str = Field(description="Skill 目录名（即 frontmatter name）。")
    display_name: str = Field(description="界面显示名（agents/openai.yaml，缺省回退验证组名）。")
    description: str = Field(description="SKILL.md frontmatter 的用途描述。")
    group_key: str = Field(description="绑定验证组的稳定标识。")
    group_label: str = Field(description="绑定验证组的中文名。")
    primary_categories: list[str] = Field(description="该 Skill 覆盖的一级风险类型。")
    skill_markdown: str = Field(description="SKILL.md 全文（含 frontmatter 后的正文）。")
    references: list[SkillReferenceItem] = Field(description="references/ 指导文件全文清单。")
