/**
 * 历史记录浏览相关的响应类型，与后端 schemas.py 一一对应。
 */

/** 单条对话事件（JSONL 一行的精简视图）。 */
export interface ConversationEvent {
	line: number;
	ts: string | null;
	kind: string | null;
	record: unknown;
}

/** 对话明细分页响应。 */
export interface ConversationPage {
	task_id: string;
	total: number;
	offset: number;
	limit: number;
	has_more: boolean;
	events: ConversationEvent[];
}

/** 单次调用（input/output/error）的对话明细响应。 */
export interface ConversationCallDetail {
	task_id: string;
	agent: string;
	call: number;
	kind: 'model' | 'tool';
	occurrence: number;
	events: ConversationEvent[];
}

/** 单个 agent 的 LLM 指标。 */
export interface LlmMetricItem {
	env_label: string;
	workflow_phase: string;
	agent_name: string;
	model_calls: number;
	input_tokens: number;
	output_tokens: number;
	cache_creation_tokens: number;
	cache_read_tokens: number;
	model_seconds: number;
	wall_clock_seconds: number | null;
}

/** 任务级 LLM 指标响应。 */
export interface LlmMetricsResponse {
	task_id: string;
	metrics: LlmMetricItem[];
}

/** 单条重试/错误记录。 */
export interface RetryItem {
	env_label: string;
	agent_name: string;
	reason_type: string;
	occurrence: number;
	last_detail: string | null;
}

/** 任务级重试/错误响应。 */
export interface RunRetriesResponse {
	task_id: string;
	retries: RetryItem[];
}
