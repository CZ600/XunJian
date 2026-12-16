/** 与 XunJianAgent OpenAPI 保持一致的询鉴任务 DTO。 */

export type WorkflowPhase =
	| 'risk_hypothesis'
	| 'risk_verification'
	| 'evidence_tracing'
	| 'report_generation'
	| 'completed';

export type ExecutionCondition =
	| 'ready'
	| 'running'
	| 'retryable_failure'
	| 'human_intervention';

export type HypothesisStatus = 'pending' | 'processed' | 'discarded';

export type RiskPointStatus =
	| 'provisionally_confirmed'
	| 'accepted'
	| 'returned'
	| 'discarded';

export type EvidencePurpose = 'support' | 'contradict' | 'background';
export type TaskRunState =
	| 'queued'
	| 'running'
	| 'interrupting'
	| 'interrupted'
	| 'succeeded'
	| 'failed';

export interface RiskHypothesisCreate {
	hypothesis_id: string;
	description: string;
}

export interface CreateAssessmentTaskRequest {
	company_code: string;
	company_name: string;
	risk_hypotheses: RiskHypothesisCreate[];
	/** 基准披露年：以该年年报为主锚、该年及前一年公告为资料窗口；缺省取最新年报。 */
	benchmark_year?: number | null;
}

export interface InterruptAssessmentTaskRequest {
	reason: string;
}

export interface SourceLocatorResponse {
	document_reference: string;
	page_numbers: number[];
	printed_pages: number[];
	section: string | null;
	passage_reference: string | null;
}

export interface SourceCitationResponse {
	source_id: string;
	purpose: EvidencePurpose;
	title: string;
	locator: SourceLocatorResponse;
	quote: string;
	content_fingerprint: string;
}

export interface FactClaimResponse {
	claim_id: string;
	statement: string;
	citations: SourceCitationResponse[];
}

export interface HistoricalCaseResponse {
	source_id: string;
	title: string;
	locator: SourceLocatorResponse;
	quote: string;
	content_fingerprint: string;
	similarity_note: string | null;
}

export interface VerificationConclusionResponse {
	version: number;
	overview: string;
	conclusion: string;
	claims: FactClaimResponse[];
	historical_cases: HistoricalCaseResponse[];
}

export interface RiskHypothesisResponse {
	hypothesis_id: string;
	description: string;
	risk_type: string;
	reason: string;
	status: HypothesisStatus;
	discard_reason: string | null;
}

export interface RiskPointResponse {
	risk_point_id: string;
	hypothesis_id: string | null;
	risk_type: string;
	status: RiskPointStatus;
	conclusions: VerificationConclusionResponse[];
}

/** 列表页所需的极简风险点概要（不含结论）。 */
export interface RiskPointSummary {
	risk_point_id: string;
	risk_type: string;
	status: RiskPointStatus;
}

export interface QuantitativeFeatureContributionResponse {
	rank: number;
	feature: string;
	gain: number;
	split: number;
	cn_name: string;
	meaning: string;
}

export interface QuantitativeAssessmentResponse {
	report_type: string;
	probability: number;
	threshold: number;
	prediction: number;
	top_features: QuantitativeFeatureContributionResponse[];
}

export type InquiryLikelihood = 'high' | 'medium' | 'low';
export type OverallRiskLevel = 'high' | 'medium' | 'low';

export interface ComprehensiveJudgmentResponse {
	inquiry_likelihood: InquiryLikelihood;
	overall_risk_level: OverallRiskLevel;
	reasoning: string;
	core_risk_point_ids: string[];
	quantitative_consistency: string;
}

export interface AuditRecordResponse {
	event_type: string;
	object_id: string;
	from_code: string | null;
	to_code: string;
	reason: string;
	actor: string;
	revision: number;
	conclusion_id: number | null;
}

export interface AssessmentTaskResponse {
	task_id: string;
	company_code: string;
	company_name: string;
	workflow_phase: WorkflowPhase;
	execution_condition: ExecutionCondition;
	revision: number;
	archived_at: string | null;
	risk_hypotheses: RiskHypothesisResponse[];
	risk_points: RiskPointResponse[];
	audit_records: AuditRecordResponse[];
	quantitative_assessments: QuantitativeAssessmentResponse[];
	comprehensive_judgment: ComprehensiveJudgmentResponse | null;
	report_available: boolean;
}

/** 列表页所需的极简任务概要（不含结论/证据/审计等重嵌套）。 */
export interface AssessmentTaskSummary {
	task_id: string;
	company_code: string;
	company_name: string;
	workflow_phase: WorkflowPhase;
	execution_condition: ExecutionCondition;
	revision: number;
	archived_at: string | null;
	risk_points: RiskPointSummary[];
	report_available: boolean;
	benchmark_report_type: string;
	benchmark_year: number | null;
}

export interface AssessmentTaskListResponse {
	items: AssessmentTaskSummary[];
	total: number;
}

export interface TaskRunResponse {
	run_id: string;
	task_id: string;
	state: TaskRunState;
	requested_at: string;
	started_at: string | null;
	finished_at: string | null;
	error_type: string | null;
	error_message: string | null;
	interruption_requested_at: string | null;
	interruption_reason: string | null;
}

export interface AssessmentTaskStatusResponse {
	task_id: string;
	workflow_phase: WorkflowPhase;
	execution_condition: ExecutionCondition;
	revision: number;
	run: TaskRunResponse | null;
}

export type KnownAssessmentEventType =
	| 'run.queued'
	| 'run.started'
	| 'run.interrupt_requested'
	| 'run.interrupted'
	| 'run.succeeded'
	| 'run.failed'
	| 'business.risk_changed'
	| 'business.phase_changed'
	| 'business.report_completed'
	| 'workflow.stage_started'
	| 'workflow.stage_failed'
	| 'workflow.retry'
	| 'execution.condition_changed'
	| 'runtime.observation'
	| 'trace.call_started'
	| 'trace.call_finished';

/**
 * 后端可以增加新的观察事件；已知事件仍保留自动补全。
 */
export type AssessmentEventType = KnownAssessmentEventType | (string & {});

export interface AssessmentTaskEvent {
	event_id: string;
	task_id: string;
	run_id: string;
	sequence: number;
	timestamp: string;
	type: AssessmentEventType;
	data: Record<string, unknown>;
}

export const TERMINAL_ASSESSMENT_EVENT_TYPES = [
	'run.interrupted',
	'run.succeeded',
	'run.failed',
] as const satisfies readonly KnownAssessmentEventType[];

export function isTerminalAssessmentEvent(event: AssessmentTaskEvent): boolean {
	return TERMINAL_ASSESSMENT_EVENT_TYPES.some((type) => type === event.type);
}

/** trace.call_* 事件 data 的宽松解析结果（后端字段可能缺失）。 */
export interface TraceCallEventData {
	kind: 'model' | 'tool' | null;
	agent: string | null;
	session: string | null;
	name: string | null;
	call: number | null;
	durationSeconds: number | null;
	status: 'success' | 'failure' | 'unknown' | null;
}

/** 解析 trace.call_started / trace.call_finished 的 data；非调用事件返回 null。 */
export function parseTraceCallEvent(
	event: AssessmentTaskEvent,
): (TraceCallEventData & { phase: 'started' | 'finished' }) | null {
	if (event.type !== 'trace.call_started' && event.type !== 'trace.call_finished') {
		return null;
	}
	const data = event.data;
	const kind = data.kind === 'model' || data.kind === 'tool' ? data.kind : null;
	const status =
		data.status === 'success' || data.status === 'failure' || data.status === 'unknown'
			? data.status
			: null;
	return {
		phase: event.type === 'trace.call_started' ? 'started' : 'finished',
		kind,
		agent: typeof data.agent === 'string' ? data.agent : null,
		session: typeof data.session === 'string' ? data.session : null,
		name: typeof data.name === 'string' && data.name ? data.name : null,
		call: typeof data.call === 'number' ? data.call : null,
		durationSeconds:
			typeof data.duration_seconds === 'number' ? data.duration_seconds : null,
		status,
	};
}
