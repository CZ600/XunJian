import { client } from './client';
import type {
	EvolutionOverview,
	EvolutionTaskOutcome,
	ExperiencePattern,
	ImprovementProposal,
	Lesson,
	PipelineRunSummary,
	ProposalDetail,
} from '@/types/evolution';

const EVOLUTION_PATH = '/api/evolution';

/** 自进化看板概览（结局/复盘统计 + 模式/提案计数）。 */
async function getOverview(): Promise<EvolutionOverview> {
	return client.get<EvolutionOverview>(`${EVOLUTION_PATH}/overview`);
}

/** 任务结局清单（可按 run_kind 过滤）。 */
async function getOutcomes(runKind?: string): Promise<EvolutionTaskOutcome[]> {
	const params: Record<string, string> = {};
	if (runKind) params.run_kind = runKind;
	const resp = await client.get<{ outcomes: EvolutionTaskOutcome[] }>(
		`${EVOLUTION_PATH}/outcomes`,
		params,
	);
	return resp.outcomes;
}

/** 经验模式清单（可按维度/run_kind 过滤）。 */
async function getPatterns(query: {
	dimension?: string;
	runKind?: string;
} = {}): Promise<ExperiencePattern[]> {
	const params: Record<string, string> = {};
	if (query.dimension) params.dimension = query.dimension;
	if (query.runKind) params.run_kind = query.runKind;
	const resp = await client.get<{ patterns: ExperiencePattern[] }>(
		`${EVOLUTION_PATH}/patterns`,
		params,
	);
	return resp.patterns;
}

/** 改进提案清单（可按状态/类型过滤）。 */
async function getProposals(query: {
	status?: string;
	proposalType?: string;
} = {}): Promise<ImprovementProposal[]> {
	const params: Record<string, string> = {};
	if (query.status) params.status = query.status;
	if (query.proposalType) params.proposal_type = query.proposalType;
	const resp = await client.get<{ proposals: ImprovementProposal[] }>(
		`${EVOLUTION_PATH}/proposals`,
		params,
	);
	return resp.proposals;
}

/** 提案详情 + 证据链（关联模式与证据任务摘要）。 */
async function getProposalDetail(proposalId: number): Promise<ProposalDetail> {
	return client.get<ProposalDetail>(
		`${EVOLUTION_PATH}/proposals/${encodeURIComponent(String(proposalId))}`,
	);
}

/** 提交提案进入审查队列（draft → submitted）。 */
async function submitProposal(proposalId: number): Promise<ImprovementProposal> {
	return client.post<ImprovementProposal>(
		`${EVOLUTION_PATH}/proposals/${encodeURIComponent(String(proposalId))}/submit`,
	);
}

/** 审查提案（submitted → approved/rejected），审查意见必填。 */
async function reviewProposal(
	proposalId: number,
	body: { approved: boolean; note: string },
): Promise<ImprovementProposal> {
	return client.post<ImprovementProposal>(
		`${EVOLUTION_PATH}/proposals/${encodeURIComponent(String(proposalId))}/review`,
		body,
	);
}

/** 立即运行总结管线（live 结局采集 → 聚合 → 提案生成并提交审查）。 */
async function runPipeline(): Promise<PipelineRunSummary> {
	return client.post<PipelineRunSummary>(`${EVOLUTION_PATH}/pipeline/run`);
}

/** 最近一次总结管线运行摘要（从未运行为全空字段）。 */
async function getLastPipelineRun(): Promise<PipelineRunSummary> {
	return client.get<PipelineRunSummary>(`${EVOLUTION_PATH}/pipeline/last`);
}

/** 记忆条目清单（可按状态过滤）。 */
async function getLessons(status?: string): Promise<Lesson[]> {
	const params: Record<string, string> = {};
	if (status) params.status = status;
	const resp = await client.get<{ lessons: Lesson[] }>(
		`${EVOLUTION_PATH}/lessons`,
		params,
	);
	return resp.lessons;
}

/** 批准记忆条目（draft → active），可在批准时顺带放行回测来源注入 live。 */
async function approveLesson(
	lessonId: number,
	body: { note?: string; live_allowed?: boolean } = {},
): Promise<Lesson> {
	return client.post<Lesson>(
		`${EVOLUTION_PATH}/lessons/${encodeURIComponent(String(lessonId))}/approve`,
		body,
	);
}

/** 驳回记忆条目草稿（draft → rejected），审查意见必填。 */
async function rejectLesson(
	lessonId: number,
	body: { note: string },
): Promise<Lesson> {
	return client.post<Lesson>(
		`${EVOLUTION_PATH}/lessons/${encodeURIComponent(String(lessonId))}/reject`,
		body,
	);
}

/** 退休记忆条目（active → retired），原因必填。 */
async function retireLesson(
	lessonId: number,
	body: { reason: string },
): Promise<Lesson> {
	return client.post<Lesson>(
		`${EVOLUTION_PATH}/lessons/${encodeURIComponent(String(lessonId))}/retire`,
		body,
	);
}

/** 回测来源条目的 live 放行/收回（仅 active）。 */
async function setLessonLiveAllowed(
	lessonId: number,
	body: { allowed: boolean },
): Promise<Lesson> {
	return client.post<Lesson>(
		`${EVOLUTION_PATH}/lessons/${encodeURIComponent(String(lessonId))}/live-allowed`,
		body,
	);
}

export const evolutionApi = {
	getOverview,
	getOutcomes,
	getPatterns,
	getProposals,
	getProposalDetail,
	submitProposal,
	reviewProposal,
	runPipeline,
	getLastPipelineRun,
	getLessons,
	approveLesson,
	rejectLesson,
	retireLesson,
	setLessonLiveAllowed,
};
