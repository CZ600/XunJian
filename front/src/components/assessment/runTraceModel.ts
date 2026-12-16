/**
 * 运行追踪投影：把任务事件流（SSE）装配为台账与泳道的视图模型。
 *
 * 领域约定（CONTEXT.md"运行追踪"）：这里只是展示投影，不推导业务状态；
 * 业务状态始终以 REST 重拉的 AssessmentTaskView 为准。
 *
 * 台账分层：工作流阶段分组 → Agent 运行实例（同名同会话的一次连续执行，
 * 可折叠）→ 调用/事件行。运行实例以 (agent, session) 为身份：Agent 重试
 * 每次都是新执行实例（不复用会话），因此同名 Agent 的多次执行能各自成组，
 * 不会因为同名而归并到同一标题下（本任务原始诉求）。
 */

import { workflowPhaseLabel } from './labels';
import {
	isTerminalAssessmentEvent,
	parseTraceCallEvent,
	type AssessmentTaskEvent,
	type TraceCallEventData,
	type WorkflowPhase,
} from '@/types/assessment';

/** 一次模型或工具调用（started 与 finished 配对后的完整视图）。 */
export interface TraceCall {
	key: string;
	kind: 'model' | 'tool';
	agent: string;
	session: string | null;
	name: string | null;
	call: number;
	/** 同一 kind/agent/session/call 基础键在事件流中的出现次数。 */
	occurrence: number;
	started: AssessmentTaskEvent;
	finished: AssessmentTaskEvent | null;
}

/** 台账行（Agent 运行实例内）：调用行 / 其他事件行。 */
export type LedgerRow =
	| { rowKind: 'call'; key: string; call: TraceCall }
	| { rowKind: 'event'; key: string; event: AssessmentTaskEvent };

/** 一个 Agent 运行实例：一次 Agent 重试级执行（agent.run_started 起、
 * agent.run_finished 止），可能包含多次模型/工具消息。 */
export interface AgentRun {
	key: string;
	/** 展示名（trace 事件里的 agent）。 */
	agent: string;
	/** 执行序号（agent.run_started 的 run_attempt，1-based）；无生命周期事件时为 null。 */
	runAttempt: number | null;
	/** 同一阶段内同名 Agent 的运行实例序号（1-based），用于区分同名多实例。 */
	instanceIndex: number;
	/** 同一阶段内同名 Agent 的运行实例总数（>1 时标题加后缀）。 */
	instanceCount: number;
	startedAt: string;
	/** 该实例仍在执行（已收到 agent.run_started 且未收到 agent.run_finished，
	 * 且阶段仍在运行且其为当前活动实例）。 */
	running: boolean;
	rows: LedgerRow[];
	stats: { model: number; tool: number; failed: number };
}

/** 观察事件命名是否为"开始但未收尾"的进行中信号（如 quantitative_prefetch_started）。 */
function collectRunningObservationKeys(sorted: AssessmentTaskEvent[]): Set<string> {
	const startedByBase = new Map<string, string[]>();
	const otherNames: string[] = [];
	for (const event of sorted) {
		if (event.type !== 'runtime.observation') continue;
		const name = event.data.name;
		if (typeof name !== 'string' || name.length === 0) continue;
		if (name.endsWith('_started')) {
			const base = name.slice(0, -'_started'.length);
			if (!startedByBase.has(base)) startedByBase.set(base, []);
			startedByBase.get(base)!.push(event.event_id);
		} else {
			otherNames.push(name);
		}
	}
	const running = new Set<string>();
	for (const [base, keys] of startedByBase) {
		// 存在同名前缀的收尾观测（_done/_fail/_skip/_no_data/...）即视为已完成。
		const hasTerminal = otherNames.some((name) => name.startsWith(`${base}_`));
		if (!hasTerminal) for (const key of keys) running.add(key);
	}
	return running;
}

/** 阶段内有序内容块：锚点事件 或 Agent 运行实例。 */
export type PhaseGroupItem =
	| { kind: 'event'; row: LedgerRow }
	| { kind: 'run'; run: AgentRun };

/** 台账第一层：工作流阶段分组。 */
export interface PhaseGroup {
	key: string;
	phase: WorkflowPhase | 'startup';
	title: string;
	/** 风险验证、证据溯源按各自阶段分别累计的轮次。 */
	round: number | null;
	startedAt: string;
	endedAt: string | null;
	/** 组内仍可能有进行中的调用（finished 为空）。 */
	running: boolean;
	/** 有序内容块：先出现的锚点事件（阶段切换/生命周期等），其后按时间序排列 Agent 运行块。 */
	items: PhaseGroupItem[];
	stats: { model: number; tool: number; failed: number };
}

/** 泳道条目：一次调用或一个离散事件在时间轴上的块。 */
export interface LaneItem {
	key: string;
	lane: 'model' | 'tool' | 'event';
	startMs: number;
	endMs: number | null;
	label: string;
	status: 'running' | 'success' | 'failure' | 'unknown' | 'info';
}

export interface RunTraceModel {
	groups: PhaseGroup[];
	laneItems: LaneItem[];
	timeline: { startMs: number; endMs: number };
	/** 进行中的观测事件键：以 *_started 命名且尚无对应收尾观测。 */
	runningObservationKeys: Set<string>;
}

/** 事件类型的中文标题（台账与泳道共用）。 */
export const traceEventTitles: Record<string, string> = {
	'run.queued': '任务已进入队列',
	'run.started': '后台研判开始',
	'run.interrupt_requested': '已请求中断',
	'run.interrupted': '后台研判已中断',
	'run.succeeded': '本次运行完成',
	'run.failed': '本次运行失败',
	'business.risk_changed': '风险状态已更新',
	'business.phase_changed': '工作流阶段已更新',
	'business.report_completed': '报告已生成',
	'workflow.stage_started': '工作流阶段开始',
	'workflow.stage_failed': '工作流阶段失败',
	'workflow.retry': '自动重试',
	'execution.condition_changed': '执行状况变化',
	'runtime.observation': '运行观察',
	'trace.call_started': '调用开始',
	'trace.call_finished': '调用完成',
	'agent.run_started': 'Agent 运行开始',
	'agent.run_finished': 'Agent 运行结束',
	'agent.retry': 'Agent 重试',
	'agent.retry_exhausted': 'Agent 重试耗尽',
};

export function traceEventTitle(type: string): string {
	return traceEventTitles[type] ?? type;
}

function epochMs(timestamp: string): number {
	const value = Date.parse(timestamp);
	return Number.isNaN(value) ? 0 : value;
}

function callKey(kind: string, agent: string, session: string | null, call: number): string {
	return `${kind}|${agent}|${session ?? ''}|${call}`;
}

function isFailureStatus(status: TraceCallEventData['status']): boolean {
	return status === 'failure';
}

function statsForRows(rows: LedgerRow[]): { model: number; tool: number; failed: number } {
	const stats = { model: 0, tool: 0, failed: 0 };
	for (const row of rows) {
		if (row.rowKind !== 'call') continue;
		if (row.call.kind === 'model') stats.model += 1;
		else stats.tool += 1;
		const status = row.call.finished
			? parseTraceCallEvent(row.call.finished)?.status ?? null
			: null;
		if (isFailureStatus(status)) stats.failed += 1;
	}
	return stats;
}

/** 组标题：阶段事件取 details.phase 的领域标签，兜底用事件摘要。 */
function phaseTitleFromEvent(event: AssessmentTaskEvent): {
	phase: WorkflowPhase | 'startup';
	title: string;
} {
	const details = event.data.details as Record<string, unknown> | undefined;
	const phase = typeof details?.phase === 'string' ? details.phase : null;
	if (
		phase === 'risk_hypothesis' ||
		phase === 'risk_verification' ||
		phase === 'evidence_tracing' ||
		phase === 'report_generation'
	) {
		return { phase, title: workflowPhaseLabel(phase) };
	}
	const summary = event.data.summary;
	return {
		phase: 'startup',
		title: typeof summary === 'string' ? summary : traceEventTitle(event.type),
	};
}

/** 解析 agent.run_started：一次 Agent 重试级执行（运行实例）开始。 */
function parseAgentRunStart(event: AssessmentTaskEvent): {
	runId: string;
	agent: string;
	runAttempt: number | null;
} | null {
	if (event.type !== 'agent.run_started') return null;
	const details = event.data.details as Record<string, unknown> | undefined;
	if (typeof details?.agent_run_id !== 'string') return null;
	return {
		runId: details.agent_run_id,
		agent: typeof details.agent_name === 'string' ? details.agent_name : '未知 Agent',
		runAttempt: typeof details.run_attempt === 'number' ? details.run_attempt : null,
	};
}

/** 解析 agent.run_finished：一次 Agent 重试级执行（运行实例）结束。 */
function parseAgentRunFinished(event: AssessmentTaskEvent): { runId: string } | null {
	if (event.type !== 'agent.run_finished') return null;
	const details = event.data.details as Record<string, unknown> | undefined;
	if (typeof details?.agent_run_id !== 'string') return null;
	return { runId: details.agent_run_id };
}

/**
 * 装配运行追踪视图模型。
 *
 * 分组规则：workflow.stage_started 开新阶段组；之前的 run.* 事件归"启动"组。
 * Agent 运行实例（重试级执行）以 agent.run_started / agent.run_finished 的
 * agent_run_id 为边界，一次实例包含多个模型/工具消息；trace.call_* 按
 * (kind, agent, session, call) 配对成调用行并归入所属运行实例。观察/业务
 * 事件归入最近执行的运行实例；阶段切换/终止/无实例锚点事件归入阶段组。
 *
 * 同名 Agent 连续重试时 agent_run_id 各不相同，因此多次执行各自成组，
 * 不会因同名或 session 延续而归并到同一标题下。
 *
 * options.finalized：事件流已终止（连接 closed）。此时仍未配对 finished
 * 的调用（如中断时正在执行的调用）按"未知终局"呈现，不再显示进行中。
 */
export function buildRunTrace(
	events: AssessmentTaskEvent[],
	options: { finalized?: boolean } = {},
): RunTraceModel {
	const sorted = events.slice().sort((a, b) => a.sequence - b.sequence);
	const groups: PhaseGroup[] = [];
	const laneItems: LaneItem[] = [];
	const openCalls = new Map<string, TraceCall>();
	// 基础键的出现序号（生成唯一键）与在途未配对键队列（started/finished
	// 按 FIFO 精确配对，串行下同键同时至多一个在途）。
	const callOccurrences = new Map<string, number>();
	const pendingCallKeys = new Map<string, string[]>();
	const phaseRounds = new Map<WorkflowPhase, number>();
	// agent_run_id -> 进行中的运行实例（已 start 未 finish）。Map 保序用于取最近实例。
	const openRuns = new Map<string, AgentRun>();
	let lastCallRun: AgentRun | null = null;
	let implicitRunCounter = 0;
	let agentRunIndexes = new Map<string, number>();

	const ensureGroup = (event: AssessmentTaskEvent): PhaseGroup => {
		if (current === null) {
			current = {
				key: `phase:start:${event.event_id}`,
				phase: 'startup',
				title: '启动',
				round: null,
				startedAt: event.timestamp,
				endedAt: null,
				running: true,
				items: [],
				stats: { model: 0, tool: 0, failed: 0 },
			};
			groups.push(current);
		}
		return current;
	};

	const mostRecentOpenRun = (): AgentRun | null => {
		if (openRuns.size === 0) return null;
		let last: AgentRun | null = null;
		for (const run of openRuns.values()) last = run;
		return last;
	};

	const findOpenRunByAgent = (agent: string | null): AgentRun | null => {
		if (agent === null) return null;
		for (const run of openRuns.values()) {
			if (run.agent === agent) return run;
		}
		return null;
	};

	const attachRunRow = (run: AgentRun, row: LedgerRow): void => {
		run.rows.push(row);
	};

	const createRun = (
		group: PhaseGroup,
		args: { key: string; agent: string; runAttempt: number | null },
	): AgentRun => {
		const instanceIndex = (agentRunIndexes.get(args.agent) ?? 0) + 1;
		agentRunIndexes.set(args.agent, instanceIndex);
		const run: AgentRun = {
			key: args.key,
			agent: args.agent,
			runAttempt: args.runAttempt,
			instanceIndex,
			instanceCount: 0,
			startedAt: '',
			running: true,
			rows: [],
			stats: { model: 0, tool: 0, failed: 0 },
		};
		group.items.push({ kind: 'run', run });
		openRuns.set(run.key, run);
		return run;
	};

	let current: PhaseGroup | null = null;

	for (const event of sorted) {
		if (event.type === 'workflow.stage_started') {
			if (current !== null) {
				current.endedAt = event.timestamp;
				current.running = false;
			}
			const { phase, title } = phaseTitleFromEvent(event);
			let round: number | null = null;
			if (phase === 'risk_verification' || phase === 'evidence_tracing') {
				round = (phaseRounds.get(phase) ?? 0) + 1;
				phaseRounds.set(phase, round);
			}
			current = {
				key: `phase:${event.event_id}`,
				phase,
				title,
				round,
				startedAt: event.timestamp,
				endedAt: null,
				running: true,
				items: [{ kind: 'event', row: { rowKind: 'event', key: event.event_id, event } }],
				stats: { model: 0, tool: 0, failed: 0 },
			};
			groups.push(current);
			openRuns.clear();
			lastCallRun = null;
			agentRunIndexes = new Map();
			laneItems.push({
				key: event.event_id,
				lane: 'event',
				startMs: epochMs(event.timestamp),
				endMs: epochMs(event.timestamp),
				label: title,
				status: 'info',
			});
			continue;
		}

		// Agent 运行生命周期：定义运行实例（重试级执行）边界。
		const runStart = parseAgentRunStart(event);
		if (runStart !== null) {
			const group = ensureGroup(event);
			const run = createRun(group, {
				key: runStart.runId,
				agent: runStart.agent,
				runAttempt: runStart.runAttempt,
			});
			run.startedAt = event.timestamp;
			lastCallRun = run;
			continue;
		}
		const runFinish = parseAgentRunFinished(event);
		if (runFinish !== null) {
			const run = openRuns.get(runFinish.runId);
			if (run !== undefined) {
				run.running = false;
				openRuns.delete(runFinish.runId);
			}
			continue;
		}

		const traceCall = parseTraceCallEvent(event);
		if (traceCall !== null && traceCall.kind && traceCall.call !== null) {
			const agent = traceCall.agent ?? '未知 Agent';
			// 基础键在会话内并不唯一：阶段重进时 Agent 重建、录制计数器
			// 归零而 session_id 延续，同 (kind, agent, session, call) 会再次
			// 出现。为每次 started 追加出现序号得到唯一键；finished 与最近
			// 一次未配对的 started 配对（调用串行，同键同时至多一个在途）。
			const base = callKey(
				traceCall.kind,
				agent,
				traceCall.session,
				traceCall.call,
			);
			if (traceCall.phase === 'started') {
				const occurrence = (callOccurrences.get(base) ?? 0) + 1;
				callOccurrences.set(base, occurrence);
				const key = `${base}#${occurrence}`;
				const call: TraceCall = {
					key,
					kind: traceCall.kind,
					agent,
					session: traceCall.session,
					name: traceCall.name,
					call: traceCall.call,
					occurrence,
					started: event,
					finished: null,
				};
				openCalls.set(key, call);
				const pending = pendingCallKeys.get(base);
				if (pending === undefined) {
					pendingCallKeys.set(base, [key]);
				} else {
					pending.push(key);
				}
				const group = ensureGroup(event);
				// 归属规则：优先按 Agent 名匹配进行中的运行实例；否则落入
				// 最近进行的实例（如无归属名的模型调用）；再无则按 Agent
				// 建一个合成实例（整条流缺失生命周期事件的兜底）。
				let run =
					findOpenRunByAgent(traceCall.agent) ?? mostRecentOpenRun();
				if (run === null) {
					implicitRunCounter += 1;
					run = createRun(group, {
						key: `implicit:${group.key}:${agent}:${implicitRunCounter}`,
						agent,
						runAttempt: null,
					});
					run.startedAt = event.timestamp;
				}
				attachRunRow(run, { rowKind: 'call', key, call });
				lastCallRun = run;
				laneItems.push({
					key,
					lane: traceCall.kind === 'model' ? 'model' : 'tool',
					startMs: epochMs(event.timestamp),
					endMs: null,
					label: `${agent} · ${traceCall.name ?? '调用'}`,
					status: 'running',
				});
			} else {
				const pending = pendingCallKeys.get(base);
				const key = pending?.pop();
				const call = key !== undefined ? openCalls.get(key) : undefined;
				if (call === undefined || key === undefined) continue;
				call.finished = event;
				const startMs = epochMs(call.started.timestamp);
				const durationMs =
					traceCall.durationSeconds !== null
						? Math.round(traceCall.durationSeconds * 1000)
						: Math.max(epochMs(event.timestamp) - startMs, 0);
				const laneItem = laneItems.find((item) => item.key === key);
				if (laneItem !== undefined) {
					laneItem.endMs = startMs + durationMs;
					laneItem.status =
						traceCall.status === 'failure'
							? 'failure'
							: traceCall.status === 'unknown'
								? 'unknown'
								: 'success';
				}
			}
			continue;
		}

		const group = ensureGroup(event);
		const isTerminal = isTerminalAssessmentEvent(event);
		// 观察/业务事件归入最近执行的运行实例（仍在进行中）；阶段切换或
		// 终止事件作为锚点归入阶段组。运行生命周期事件已在上方折叠进实例。
		if (isTerminal) {
			group.items.push({ kind: 'event', row: { rowKind: 'event', key: event.event_id, event } });
		} else {
			const targetRun =
				lastCallRun !== null && openRuns.has(lastCallRun.key)
					? lastCallRun
					: mostRecentOpenRun();
			if (targetRun !== null) {
				attachRunRow(targetRun, { rowKind: 'event', key: event.event_id, event });
			} else {
				group.items.push({ kind: 'event', row: { rowKind: 'event', key: event.event_id, event } });
			}
		}
		if (isTerminal) {
			current = group;
			current.endedAt = event.timestamp;
			current.running = false;
		}
		// 泳道第三道只放控制类事件（生命周期/业务状态/工作流），作为
		// 稀疏锚点；runtime.observation 高频低信息（如逐页读取公告），
		// 上图会把锚点道铺成虚线并挤压控制事件的块宽，只在台账展示。
		if (
			event.type.startsWith('business.') ||
			event.type.startsWith('workflow.') ||
			event.type.startsWith('execution.') ||
			event.type.startsWith('run.')
		) {
			laneItems.push({
				key: event.event_id,
				lane: 'event',
				startMs: epochMs(event.timestamp),
				endMs: epochMs(event.timestamp),
				label: traceEventTitle(event.type),
				status:
					event.type === 'run.failed' || event.type === 'workflow.stage_failed'
						? 'failure'
						: 'info',
			});
		}
	}

	if (options.finalized) {
		// 流已终止：未配对 finished 的调用不可能再有结果，收敛为未知终局
		// （灰色不闪烁）。保留从 started 到流末尾的时间占位，让"服务中断
		// 前最后一次调用"仍然可见。
		const lastTimestamp = sorted.length > 0 ? sorted[sorted.length - 1].timestamp : '';
		for (const group of groups) {
			if (group.running) {
				group.running = false;
				if (group.endedAt === null) group.endedAt = lastTimestamp;
			}
		}
		for (const item of laneItems) {
			if (item.lane !== 'event' && item.status === 'running') {
				item.status = 'unknown';
			}
		}
	}

	for (const group of groups) {
		const nameCounts = new Map<string, number>();
		const stats = { model: 0, tool: 0, failed: 0 };
		let lastRun: AgentRun | null = null;
		for (const item of group.items) {
			if (item.kind !== 'run') continue;
			const run = item.run;
			run.stats = statsForRows(run.rows);
			stats.model += run.stats.model;
			stats.tool += run.stats.tool;
			stats.failed += run.stats.failed;
			nameCounts.set(run.agent, (nameCounts.get(run.agent) ?? 0) + 1);
			lastRun = run;
		}
		group.stats = stats;
		for (const item of group.items) {
			if (item.kind !== 'run') continue;
			item.run.instanceCount = nameCounts.get(item.run.agent) ?? 1;
			// 已显式结束的运行实例保持不再运行；仅"仍进行中且为当前活动的
			// 最后一个实例"在阶段运行中显示进行中。
			item.run.running = item.run.running && group.running && lastRun === item.run;
		}
	}

	const timestamps = sorted.map((event) => epochMs(event.timestamp)).filter((ms) => ms > 0);
	const timeline = {
		startMs: timestamps.length > 0 ? Math.min(...timestamps) : 0,
		endMs: timestamps.length > 0 ? Math.max(...timestamps) : 0,
	};

	return { groups, laneItems, timeline, runningObservationKeys: collectRunningObservationKeys(sorted) };
}

/** 台账扁平可见行（供虚拟滚动）：阶段头 / Agent 实例头 / 叶子行。 */
export type FlatRow =
	| { kind: 'phase'; group: PhaseGroup }
	| { kind: 'agent'; group: PhaseGroup; agentRun: AgentRun }
	| { kind: 'leaf'; group: PhaseGroup; agentRun: AgentRun | null; row: LedgerRow };

export function flattenGroups(
	groups: PhaseGroup[],
	collapsedGroups: Set<string>,
	collapsedRuns: Set<string>,
): FlatRow[] {
	const flat: FlatRow[] = [];
	for (const group of groups) {
		flat.push({ kind: 'phase', group });
		if (collapsedGroups.has(group.key)) continue;
		for (const item of group.items) {
			if (item.kind === 'event') {
				flat.push({ kind: 'leaf', group, agentRun: null, row: item.row });
				continue;
			}
			flat.push({ kind: 'agent', group, agentRun: item.run });
			if (collapsedRuns.has(item.run.key)) continue;
			for (const row of item.run.rows) {
				flat.push({ kind: 'leaf', group, agentRun: item.run, row });
			}
		}
	}
	return flat;
}

/** 调用行状态：进行中 / 成功 / 失败 / 未知；finalized 时未配对按未知。 */
export function callStatus(
	call: TraceCall,
	finalized = false,
): {
	phase: 'running' | 'finished';
	status: 'success' | 'failure' | 'unknown' | null;
} {
	if (call.finished === null) {
		return finalized ? { phase: 'finished', status: 'unknown' } : { phase: 'running', status: null };
	}
	const parsed = parseTraceCallEvent(call.finished);
	return { phase: 'finished', status: parsed?.status ?? null };
}

/** 调用行时长文案（秒，等宽 tabular-nums 由渲染层负责）。 */
export function formatCallDuration(call: TraceCall): string {
	const parsed = call.finished ? parseTraceCallEvent(call.finished) : null;
	const seconds =
		parsed?.durationSeconds ??
		(call.finished
			? (epochMs(call.finished.timestamp) - epochMs(call.started.timestamp)) / 1000
			: null);
	if (seconds === null) return '…';
	if (seconds < 1) return `${seconds.toFixed(2)}s`;
	if (seconds < 60) return `${seconds.toFixed(1)}s`;
	const minutes = Math.floor(seconds / 60);
	return `${minutes}m${Math.round(seconds % 60)}s`;
}
