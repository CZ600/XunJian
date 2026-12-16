import { client } from './client';
import type {
	ConversationCallDetail,
	ConversationPage,
	LlmMetricsResponse,
	RunRetriesResponse,
} from '@/types/history';

const TASKS_PATH = '/api/assessment-tasks';

function taskPath(taskId: string, suffix: string): string {
	return `${TASKS_PATH}/${encodeURIComponent(taskId)}${suffix}`;
}

export interface ConversationQuery {
	offset?: number;
	limit?: number;
	kind?: string;
}

/** 分页读取任务对话明细（JSONL 切片）。 */
async function getConversation(
	taskId: string,
	query: ConversationQuery = {},
): Promise<ConversationPage> {
	const params: Record<string, string> = {};
	if (query.offset !== undefined) params.offset = String(query.offset);
	if (query.limit !== undefined) params.limit = String(query.limit);
	if (query.kind) params.kind = query.kind;
	return client.get<ConversationPage>(taskPath(taskId, '/conversation'), params);
}

/** 读取任务 LLM 指标（token 消耗、调用次数、耗时）。 */
async function getMetrics(taskId: string): Promise<LlmMetricsResponse> {
	return client.get<LlmMetricsResponse>(taskPath(taskId, '/metrics'));
}

/** 读取任务重试/错误记录（阶段重试、API 错误、任务失败）。 */
async function getRetries(taskId: string): Promise<RunRetriesResponse> {
	return client.get<RunRetriesResponse>(taskPath(taskId, '/retries'));
}

/** 按调用编号读取单次调用明细（运行追踪展开详情用）。 */
async function getConversationCall(
	taskId: string,
	query: {
		agent: string;
		call: number;
		kind: 'model' | 'tool';
		occurrence: number;
		session?: string | null;
	},
): Promise<ConversationCallDetail> {
	const params: Record<string, string> = {
		agent: query.agent,
		call: String(query.call),
		kind: query.kind,
		occurrence: String(query.occurrence),
	};
	if (query.session) params.session = query.session;
	return client.get<ConversationCallDetail>(
		taskPath(taskId, '/conversation/call'),
		params,
	);
}

export const historyApi = {
	getConversation,
	getMetrics,
	getRetries,
	getConversationCall,
};
