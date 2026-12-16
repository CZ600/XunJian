/**
 * 运行追踪台账：阶段分组 → Agent 运行实例（可折叠）→ 调用行 四层结构
 * （阶段/实例/调用三档层级）。
 *
 * - 虚拟滚动 + 动态行高（measureElement），长运行只渲染可视区。
 * - 调用行点击展开详情：按 (agent, session, call) 经 REST 拉取该次调用的
 *   完整输入输出（ConversationCallDetail），带本地缓存。
 * - 运行中的组自动展开；用户贴近底部时新行到达自动跟随滚动。
 * - Agent 运行实例：(agent, session) 身份一次连续执行，同名 Agent 多次执行
 *   各自成组、各自折叠，不以同名归并（本任务原始诉求）。
 */

import { defaultRangeExtractor, useVirtualizer } from '@tanstack/react-virtual';
import {
	Bot,
	ChevronDown,
	ChevronRight,
	CircleAlert,
	CircleCheck,
	History,
	Loader2,
	MessageSquare,
	RotateCw,
	Sparkles,
	Wrench,
	X,
} from 'lucide-react';
import {
	useCallback,
	useEffect,
	useLayoutEffect,
	useMemo,
	useRef,
	useState,
	type ReactNode,
} from 'react';

import {
	buildRunTrace,
	callStatus,
	flattenGroups,
	formatCallDuration,
	traceEventTitle,
	type AgentRun,
	type PhaseGroup,
	type RunTraceModel,
	type TraceCall,
} from './runTraceModel';
import { historyApi } from '@/api/history';
import { cn } from '@/lib/utils';
import type { AssessmentTaskEvent } from '@/types/assessment';
import type { ConversationCallDetail } from '@/types/history';

interface RunTraceLedgerProps {
	taskId: string;
	events: AssessmentTaskEvent[];
	selectedKey: string | null;
	/** 事件流已终止：未配对的调用按未知终局呈现。 */
	finalized?: boolean;
	/** 页面专注模式切换时触发可用高度重算。 */
	focusMode?: boolean;
}

type DetailState =
	| { state: 'loading' }
	| {
			state: 'done';
			detail: ConversationCallDetail;
			finishedEventId: string | null;
	  }
	| { state: 'error'; message: string };

/** 阶段分组头的估计高度：Agent 运行实例头吸附时，其 top 偏移取阶段头下方。 */
const PHASE_STICKY_HEIGHT = 44;

/** 阶段分组头：标题 + 状态 + 耗时 + 调用统计。 */
function PhaseHeader({
	group,
	collapsed,
	onToggle,
}: {
	group: PhaseGroup;
	collapsed: boolean;
	onToggle: () => void;
}) {
	const elapsedMs = Date.parse(group.endedAt ?? '') - Date.parse(group.startedAt);
	const elapsedText = Number.isNaN(elapsedMs)
		? '进行中'
		: elapsedMs < 60_000
			? `${Math.max(1, Math.round(elapsedMs / 1000))}s`
			: `${Math.floor(elapsedMs / 60_000)}m${Math.round((elapsedMs % 60_000) / 1000)}s`;
	return (
		<div className="flex items-center gap-2 border-y border-line-1 bg-white px-3 py-2">
			<button
				type="button"
				onClick={onToggle}
				className="flex min-w-0 flex-1 items-center gap-2 text-left"
				aria-expanded={!collapsed}
			>
				{collapsed ? (
					<ChevronRight className="size-4 shrink-0 text-ink-500" />
				) : (
					<ChevronDown className="size-4 shrink-0 text-ink-500" />
				)}
				<History className="size-4 shrink-0 text-evidence-link" />
				<span className="truncate text-sm font-bold text-ink-900">{group.title}</span>
				{group.round !== null && (
					<span className="shrink-0 text-xs text-ink-500">轮次 {group.round}</span>
				)}
				{group.running && (
					<Loader2 className="size-3.5 shrink-0 animate-spin text-verdict-warn" />
				)}
			</button>
			<span className="shrink-0 font-mono text-[11px] tabular-nums text-ink-500">
				{elapsedText}
			</span>
			<span className="hidden shrink-0 items-center gap-2 font-mono text-[11px] tabular-nums text-ink-500 sm:flex">
				<span className="inline-flex items-center gap-1">
					<Sparkles className="size-3 text-ink-500" />
					{group.stats.model}
				</span>
				<span className="inline-flex items-center gap-1">
					<Wrench className="size-3 text-ink-500" />
					{group.stats.tool}
				</span>
				{group.stats.failed > 0 && (
					<span className="inline-flex items-center gap-1 text-verdict-risk">
						<CircleAlert className="size-3" />
						{group.stats.failed}
					</span>
				)}
			</span>
		</div>
	);
}

/** Agent 运行实例头：同名不同实例各自成组、可折叠。 */
function AgentRunHeader({
	run,
	collapsed,
	onToggle,
}: {
	run: AgentRun;
	collapsed: boolean;
	onToggle: () => void;
}) {
	const label =
		run.instanceCount > 1
			? `${run.agent} · 第 ${run.runAttempt ?? run.instanceIndex} 次运行`
			: run.agent;
	const callCount = run.stats.model + run.stats.tool;
	return (
		<div className="flex items-center gap-2 border-y border-line-1 bg-white px-3 py-1.5">
			<button
				type="button"
				onClick={onToggle}
				className="flex min-w-0 flex-1 items-center gap-2 text-left"
				aria-expanded={!collapsed}
			>
				{collapsed ? (
					<ChevronRight className="size-3.5 shrink-0 text-ink-500" />
				) : (
					<ChevronDown className="size-3.5 shrink-0 text-ink-500" />
				)}
				<Bot className="size-3.5 shrink-0 text-ink-500" />
				<span className="truncate text-xs font-semibold text-ink-700">{label}</span>
				{run.running && (
					<Loader2 className="size-3.5 shrink-0 animate-spin text-verdict-warn" />
				)}
			</button>
			<span className="shrink-0 font-mono text-[10px] tabular-nums text-ink-500">
				{callCount} 次调用
			</span>
		</div>
	);
}

function EventRow({
	event,
	selected,
	running = false,
}: {
	event: AssessmentTaskEvent;
	selected: boolean;
	running?: boolean;
}) {
	const summary =
		(typeof event.data.summary === 'string' && event.data.summary) ||
		(typeof event.data.reason === 'string' && event.data.reason) ||
		(typeof event.data.error_message === 'string' && event.data.error_message) ||
		null;
	const failed = event.type === 'run.failed' || event.type === 'workflow.stage_failed';
	const succeeded = event.type === 'run.succeeded';
	const Icon = running ? Loader2 : failed ? CircleAlert : succeeded ? CircleCheck : MessageSquare;
	return (
		<div
			className={cn(
				'flex items-start gap-2.5 px-3 py-2',
				selected && 'rounded-md bg-evidence-link/10 ring-1 ring-evidence-link/30',
			)}
		>
			<Icon
				className={cn(
					'mt-0.5 size-4 shrink-0',
					running && 'animate-spin',
					running && 'text-verdict-warn',
					failed && 'text-verdict-risk',
					succeeded && 'text-verdict-pass',
					!failed && !succeeded && !running && 'text-ink-500',
				)}
			/>
			<div className="min-w-0 flex-1">
				<div className="flex items-baseline justify-between gap-3">
					<span className="text-sm text-ink-900">{traceEventTitle(event.type)}</span>
					<time className="shrink-0 font-mono text-[11px] tabular-nums text-ink-500">
						{new Date(event.timestamp).toLocaleTimeString('zh-CN', {
							hour: '2-digit',
							minute: '2-digit',
							second: '2-digit',
						})}
					</time>
				</div>
				{summary && <p className="mt-0.5 text-xs leading-5 text-ink-500">{summary}</p>}
			</div>
		</div>
	);
}

function CallRow({
	call,
	expanded,
	onToggle,
	selected,
	finalized = false,
}: {
	call: TraceCall;
	expanded: boolean;
	onToggle: () => void;
	selected: boolean;
	finalized?: boolean;
}) {
	const status = callStatus(call, finalized);
	const Icon = call.kind === 'model' ? Sparkles : Wrench;
	return (
		<button
			type="button"
			onClick={onToggle}
			aria-expanded={expanded}
			className={cn(
				'flex w-full items-center gap-2.5 px-3 py-2 text-left hover:bg-paper-0/70',
				selected && 'rounded-md bg-evidence-link/10 ring-1 ring-evidence-link/30',
			)}
		>
			{expanded ? (
				<ChevronDown className="size-3.5 shrink-0 text-ink-500" />
			) : (
				<ChevronRight className="size-3.5 shrink-0 text-ink-500" />
			)}
			<Icon
				className={cn(
					'size-4 shrink-0',
					call.kind === 'model' ? 'text-evidence-link' : 'text-ink-500',
				)}
			/>
			<span className="flex min-w-0 flex-1 items-baseline gap-2">
				<span
					className={cn(
						'truncate text-sm text-ink-900',
						call.kind === 'tool' && 'shrink-0',
					)}
				>
					{call.kind === 'model' ? call.name ?? '模型调用' : '工具调用'}
				</span>
				{call.kind === 'tool' && call.name && (
					<span className="truncate font-mono text-[10px] tabular-nums text-ink-500">
						{call.name}
					</span>
				)}
				<span className="shrink-0 font-mono text-[10px] tabular-nums text-ink-500">
					#{call.call}
				</span>
			</span>
			{status.phase === 'running' ? (
				<Loader2 className="size-3.5 shrink-0 animate-spin text-verdict-warn" />
			) : status.status === 'failure' ? (
				<CircleAlert className="size-3.5 shrink-0 text-verdict-risk" />
			) : status.status === 'success' ? (
				<CircleCheck className="size-3.5 shrink-0 text-verdict-pass" />
			) : null}
			<span className="shrink-0 font-mono text-[11px] tabular-nums text-ink-500">
				{formatCallDuration(call)}
			</span>
		</button>
	);
}

const detailKindLabels: Record<string, string> = {
	'model_call.input': '模型输入',
	'model_call.output': '模型输出',
	'model_call.error': '模型调用异常',
	'tool_call.input': '工具输入',
	'tool_call.output': '工具输出',
	'tool_call.error': '工具调用异常',
};

function CallDetailBody({
	call,
	details,
	onRetry,
}: {
	call: TraceCall;
	details: Map<string, DetailState>;
	onRetry: (key: string) => void;
}) {
	const state = details.get(call.key) ?? { state: 'loading' };
	if (state.state === 'loading') {
		return (
			<div className="flex items-center gap-2 px-3 py-3 text-xs text-ink-500">
				<Loader2 className="size-3.5 animate-spin" />
				正在加载调用明细…
			</div>
		);
	}
	if (state.state === 'error') {
		return (
			<div className="flex items-center gap-2 px-3 py-3 text-xs text-verdict-risk">
				<CircleAlert className="size-3.5" />
				加载失败：{state.message}
				<button
					type="button"
					onClick={() => onRetry(call.key)}
					className="inline-flex items-center gap-1 rounded border border-line-1 px-1.5 py-0.5 text-ink-700 hover:bg-paper-0"
				>
					<RotateCw className="size-3" />
					重试
				</button>
			</div>
		);
	}
	return (
		<div className="space-y-2 px-3 py-3">
			{state.detail.events.length === 0 && (
				<p className="text-xs text-ink-500">
					对话日志中未找到该次调用（任务日志可能已清理）。
				</p>
			)}
			{state.detail.events.map((event) => (
				<div key={`${event.kind}-${event.line}`} className="rounded-md border border-line-1">
					<div className="flex items-center justify-between border-b border-line-1 px-2.5 py-1.5">
						<span className="text-[11px] font-medium text-ink-700">
							{detailKindLabels[event.kind ?? ''] ?? event.kind}
						</span>
						<span className="font-mono text-[10px] tabular-nums text-ink-500">
							{event.ts
								? new Date(event.ts).toLocaleTimeString('zh-CN', {
										hour: '2-digit',
										minute: '2-digit',
										second: '2-digit',
									})
								: ''}
						</span>
					</div>
					<pre className="max-h-64 overflow-auto px-2.5 py-2 font-mono text-[11px] leading-5 text-ink-700">
						{safeRecordJson(event.record)}
					</pre>
				</div>
			))}
		</div>
	);
}

function safeRecordJson(record: unknown): string {
	try {
		return JSON.stringify(record, null, 2) ?? '';
	} catch {
		return String(record);
	}
}

function collectRuns(groups: PhaseGroup[]): AgentRun[] {
	const runs: AgentRun[] = [];
	for (const group of groups) {
		for (const item of group.items) {
			if (item.kind === 'run') runs.push(item.run);
		}
	}
	return runs;
}

/** 在阶段组内查找包含指定调用（或多个运行实例）的运行实例。 */
function findRunContainingCall(groups: PhaseGroup[], callKey: string): AgentRun | null {
	for (const group of groups) {
		for (const item of group.items) {
			if (item.kind !== 'run') continue;
			if (item.run.rows.some((row) => row.rowKind === 'call' && row.key === callKey)) {
				return item.run;
			}
		}
	}
	return null;
}

/** 在阶段组内查找包含指定键（调用/事件）的运行实例或阶段组归属。 */
function findOwnerForKey(groups: PhaseGroup[], key: string): PhaseGroup | null {
	for (const group of groups) {
		for (const item of group.items) {
			if (item.kind === 'run') {
				if (item.run.rows.some((row) => row.key === key)) return group;
			} else if (item.row.key === key) {
				return group;
			}
		}
	}
	return null;
}

export function RunTraceLedger({
	taskId,
	events,
	selectedKey,
	finalized = false,
	focusMode = false,
}: RunTraceLedgerProps) {
	const model: RunTraceModel = useMemo(
		() => buildRunTrace(events, { finalized }),
		[events, finalized],
	);
	const runs = useMemo(() => collectRuns(model.groups), [model.groups]);
	const groupStateSignature = useMemo(
		() =>
			model.groups
				.map((group) => `${group.key}:${group.running ? 'running' : 'finished'}`)
				.join('|') +
			'::' +
			runs.map((run) => `${run.key}:${run.running ? 'running' : 'finished'}`).join('|'),
		[model.groups, runs],
	);
	const [collapsedGroups, setCollapsedGroups] = useState<Set<string>>(
		() => new Set(model.groups.filter((group) => !group.running).map((group) => group.key)),
	);
	const [collapsedRuns, setCollapsedRuns] = useState<Set<string>>(
		() => new Set(runs.filter((run) => !run.running).map((run) => run.key)),
	);
	const appliedGroupStateRef = useRef(groupStateSignature);
	const [expandedCallKey, setExpandedCallKey] = useState<string | null>(null);
	const [details, setDetails] = useState<Map<string, DetailState>>(new Map());
	const parentRef = useRef<HTMLDivElement>(null);
	const followTailRef = useRef(true);
	const previousSelectedKeyRef = useRef<string | null>(null);
	const pendingSelectedKeyRef = useRef<string | null>(null);
	const [viewportMaxHeight, setViewportMaxHeight] = useState(240);

	// 阶段/运行实例状态切换时只展开当前运行项，并折叠已经结束的项。签名
	// 不变的普通事件追加不会重置用户手动展开/折叠的选择。
	useLayoutEffect(() => {
		if (appliedGroupStateRef.current === groupStateSignature) return;
		appliedGroupStateRef.current = groupStateSignature;
		setCollapsedGroups(
			new Set(model.groups.filter((group) => !group.running).map((group) => group.key)),
		);
		setCollapsedRuns(new Set(runs.filter((run) => !run.running).map((run) => run.key)));
		setExpandedCallKey((currentKey) => {
			if (currentKey === null) return null;
			const run = findRunContainingCall(model.groups, currentKey);
			return run?.running ? currentKey : null;
		});
	}, [groupStateSignature, model.groups, runs]);

	// 固定 max-height 会在台账起点较低时把框底推到视口外；按实际剩余
	// 空间计算高度，让外层页面无需先滚动，长内容只在台账内部滚动。
	useLayoutEffect(() => {
		const updateMaxHeight = () => {
			const element = parentRef.current;
			if (element === null) return;

			let scrollViewport = element.parentElement;
			while (scrollViewport !== null) {
				const overflowY = window.getComputedStyle(scrollViewport).overflowY;
				if (overflowY === 'auto' || overflowY === 'scroll') break;
				scrollViewport = scrollViewport.parentElement;
			}

			const top = element.getBoundingClientRect().top;
			const viewportBottom = Math.min(
				window.innerHeight,
				scrollViewport?.getBoundingClientRect().bottom ?? window.innerHeight,
			);
			const detailPage = element.closest<HTMLElement>('[data-assessment-detail]');
			const bottomPadding = detailPage
				? Number.parseFloat(window.getComputedStyle(detailPage).paddingBottom) || 0
				: 0;
			const availableHeight = Math.floor(viewportBottom - top - bottomPadding - 1);
			setViewportMaxHeight(
				Math.max(160, focusMode ? availableHeight : Math.min(560, availableHeight)),
			);
		};

		updateMaxHeight();
		window.addEventListener('resize', updateMaxHeight);
		return () => window.removeEventListener('resize', updateMaxHeight);
	}, [events.length, focusMode]);

	// 调用详情显示在右侧面板，不插入虚拟列表，避免展开时改变左侧行高。
	const flatRows = useMemo(
		() => flattenGroups(model.groups, collapsedGroups, collapsedRuns),
		[model.groups, collapsedGroups, collapsedRuns],
	);
	const phaseHeaderIndexes = useMemo(
		() =>
			flatRows.reduce<number[]>((indexes, item, index) => {
				if (item.kind === 'phase') indexes.push(index);
				return indexes;
			}, []),
		[flatRows],
	);
	// 阶段分组内 Agent 运行实例头的位置索引（用于二级吸附）。
	const agentHeaderIndexes = useMemo(
		() =>
			flatRows.reduce<number[]>((indexes, item, index) => {
				if (item.kind === 'agent') indexes.push(index);
				return indexes;
			}, []),
		[flatRows],
	);
	const activeStickyIndexRef = useRef(phaseHeaderIndexes[0] ?? 0);
	const activeStickyAgentIndexRef = useRef<number | null>(null);
	const expandedCall = useMemo(() => {
		if (expandedCallKey === null) return null;
		const run = findRunContainingCall(model.groups, expandedCallKey);
		if (run === null) return null;
		const row = run.rows.find(
			(candidate) => candidate.rowKind === 'call' && candidate.key === expandedCallKey,
		);
		return row?.rowKind === 'call' ? row.call : null;
	}, [expandedCallKey, model.groups]);

	const virtualizer = useVirtualizer({
		count: flatRows.length,
		getScrollElement: () => parentRef.current,
		rangeExtractor: useCallback(
			(range) => {
				const activeStickyIndex = phaseHeaderIndexes
					.toReversed()
					.find((index) => range.startIndex >= index);
				if (activeStickyIndex !== undefined) {
					activeStickyIndexRef.current = activeStickyIndex;
				}
				// 二级吸附：当前活动阶段内，最后一个不晚于可视区顶的 Agent
				// 运行实例头。仅在该阶段已显示其运行块时吸附，阶段头下方。
				let activeStickyAgentIndex: number | undefined;
				if (activeStickyIndex !== undefined) {
					const nextPhaseIndex =
						phaseHeaderIndexes.find((index) => index > activeStickyIndex) ??
						Number.POSITIVE_INFINITY;
					for (const agentIndex of agentHeaderIndexes) {
						if (agentIndex <= activeStickyIndex) continue;
						if (agentIndex >= nextPhaseIndex) break;
						if (agentIndex > range.startIndex) break;
						activeStickyAgentIndex = agentIndex;
					}
				}
				if (activeStickyAgentIndex !== undefined) {
					activeStickyAgentIndexRef.current = activeStickyAgentIndex;
				} else {
					activeStickyAgentIndexRef.current = null;
				}
				return Array.from(
					new Set([
						...(activeStickyIndex === undefined ? [] : [activeStickyIndex]),
						...(activeStickyAgentIndex === undefined
							? []
							: [activeStickyAgentIndex]),
						...defaultRangeExtractor(range),
					]),
				).sort((left, right) => left - right);
			},
			[phaseHeaderIndexes, agentHeaderIndexes],
		),
		estimateSize: (index) => {
			const item = flatRows[index];
			if (item.kind === 'phase') return 44;
			if (item.kind === 'agent') return 40;
			if (item.row.rowKind === 'call') return 44;
			return 48;
		},
		getItemKey: (index) => {
			const item = flatRows[index];
			if (item.kind === 'phase') return item.group.key;
			if (item.kind === 'agent') return item.agentRun.key;
			return item.row.key;
		},
		overscan: 10,
	});

	// 跟随滚动：贴近底部时新行到达自动滚到底；用户上滚即暂停跟随。
	useEffect(() => {
		const element = parentRef.current;
		if (element === null) return;
		const onScroll = () => {
			const distance = element.scrollHeight - element.scrollTop - element.clientHeight;
			followTailRef.current = distance < 48;
		};
		element.addEventListener('scroll', onScroll, { passive: true });
		return () => element.removeEventListener('scroll', onScroll);
	}, []);

	useEffect(() => {
		if (followTailRef.current && flatRows.length > 0) {
			virtualizer.scrollToIndex(flatRows.length - 1, { align: 'end' });
		}
	}, [flatRows.length, virtualizer]);

	// 每次泳道选择只创建一次定位请求。阶段/实例折叠状态后续变化时不重新
	// 创建请求，否则用户从吸顶标题手动收缩后会被立刻自动展开。
	useLayoutEffect(() => {
		if (selectedKey === previousSelectedKeyRef.current) return;
		previousSelectedKeyRef.current = selectedKey;
		pendingSelectedKeyRef.current = selectedKey;
		if (selectedKey === null) return;
		const selectedGroup = findOwnerForKey(model.groups, selectedKey);
		if (selectedGroup && collapsedGroups.has(selectedGroup.key)) {
			setCollapsedGroups((prev) => {
				const next = new Set(prev);
				next.delete(selectedGroup.key);
				return next;
			});
		}
		const selectedRun = findRunContainingCall(model.groups, selectedKey);
		if (selectedRun && collapsedRuns.has(selectedRun.key)) {
			setCollapsedRuns((prev) => {
				const next = new Set(prev);
				next.delete(selectedRun.key);
				return next;
			});
		}
	}, [collapsedGroups, collapsedRuns, model.groups, selectedKey]);

	// 已展开的行出现在扁平列表后消费定位请求；消费后，折叠状态变化
	// 只服从用户操作，不会再次触发色块跳转。
	useLayoutEffect(() => {
		const pendingKey = pendingSelectedKeyRef.current;
		if (pendingKey === null) return;
		const index = flatRows.findIndex((item) => {
			if (item.kind === 'phase') return item.group.key === pendingKey;
			if (item.kind === 'agent') return item.agentRun.key === pendingKey;
			return item.row.key === pendingKey;
		});
		if (index >= 0) {
			followTailRef.current = false;
			virtualizer.scrollToIndex(index, { align: 'center' });
			pendingSelectedKeyRef.current = null;
		}
	}, [flatRows, selectedKey, virtualizer]);

	const loadDetail = useCallback(
		(call: TraceCall, force = false) => {
			if (!force && details.has(call.key)) return;
			const finishedEventId = call.finished?.event_id ?? null;
			setDetails((prev) => {
				const next = new Map(prev);
				next.set(call.key, { state: 'loading' });
				return next;
			});
			void historyApi
				.getConversationCall(taskId, {
					agent: call.agent,
					call: call.call,
					kind: call.kind,
					occurrence: call.occurrence,
					session: call.session,
				})
				.then((detail) => {
					setDetails((prev) => {
						const next = new Map(prev);
						next.set(call.key, {
							state: 'done',
							detail,
							finishedEventId,
						});
						return next;
					});
				})
				.catch((error: unknown) => {
					setDetails((prev) => {
						const next = new Map(prev);
						next.set(call.key, {
							state: 'error',
							message: error instanceof Error ? error.message : String(error),
						});
						return next;
					});
				});
		},
		[details, taskId],
	);

	// 运行中点开时首次详情可能只有 input；finished 到达后以完成态事件编号
	// 为版本补拉一次，确保 output/error 进入详情缓存。
	useEffect(() => {
		if (expandedCall === null || expandedCall.finished === null) return;
		const state = details.get(expandedCall.key);
		if (
			state?.state !== 'done' ||
			state.finishedEventId === expandedCall.finished.event_id
		) {
			return;
		}
		loadDetail(expandedCall, true);
	}, [details, expandedCall, loadDetail]);

	// 点击泳道色块时，右侧详情与色块对应的调用保持一致；业务事件没有
	// 调用明细，选中后关闭旧详情，避免右侧仍显示上一次调用。
	useEffect(() => {
		if (selectedKey === null) return;
		const run = findRunContainingCall(model.groups, selectedKey);
		const row = run?.rows.find(
			(candidate) => candidate.rowKind === 'call' && candidate.key === selectedKey,
		);
		if (row?.rowKind === 'call') {
			setExpandedCallKey(row.key);
			loadDetail(row.call);
			return;
		}
		setExpandedCallKey(null);
		// 只响应用户选择变化；事件流追加不能反复切换或重新加载详情。
		// eslint-disable-next-line react-hooks/exhaustive-deps
	}, [selectedKey]);

	const toggleCall = useCallback(
		(call: TraceCall) => {
			if (expandedCallKey === call.key) {
				setExpandedCallKey(null);
				return;
			}
			setExpandedCallKey(call.key);
			loadDetail(call);
		},
		[expandedCallKey, loadDetail],
	);

	const toggleGroup = useCallback(
		(group: PhaseGroup) => {
			if (
				!collapsedGroups.has(group.key) &&
				expandedCallKey !== null &&
				findRunContainingCall([group], expandedCallKey) !== null
			) {
				setExpandedCallKey(null);
			}
			setCollapsedGroups((prev) => {
				const next = new Set(prev);
				if (next.has(group.key)) next.delete(group.key);
				else next.add(group.key);
				return next;
			});
		},
		[collapsedGroups, expandedCallKey],
	);

	const toggleRun = useCallback(
		(run: AgentRun) => {
			if (
				!collapsedRuns.has(run.key) &&
				expandedCallKey !== null &&
				run.rows.some((row) => row.rowKind === 'call' && row.key === expandedCallKey)
			) {
				setExpandedCallKey(null);
			}
			setCollapsedRuns((prev) => {
				const next = new Set(prev);
				if (next.has(run.key)) next.delete(run.key);
				else next.add(run.key);
				return next;
			});
		},
		[collapsedRuns, expandedCallKey],
	);

	// 吸附偏移取阶段头的实测高度（对齐阶段标签底边，避免二级吸附与阶段
	// 头之间露出空隙）；未测量到前用估计高度兜底。
	const phaseStickyOffset =
		virtualizer
			.getVirtualItems()
			.find((item) => item.index === activeStickyIndexRef.current)?.size ??
		PHASE_STICKY_HEIGHT;

	if (events.length === 0) {
		return (
			<div className="rounded-lg border border-dashed border-line-1 px-4 py-8 text-center text-sm text-ink-500">
				运行追踪将在这里实时出现。
			</div>
		);
	}

	return (
		<div
			className={cn(
				'grid min-h-0 overflow-hidden rounded-lg border border-line-1 bg-white',
				expandedCall
					? 'grid-cols-[minmax(0,1fr)_minmax(320px,42%)]'
					: 'grid-cols-1',
			)}
			style={{ height: `${viewportMaxHeight}px` }}
		>
			<div ref={parentRef} className="min-h-0 min-w-0 overflow-y-auto">
				<div
					style={{
						height: `${virtualizer.getTotalSize()}px`,
						width: '100%',
						position: 'relative',
					}}
				>
					{					virtualizer.getVirtualItems().map((virtualItem) => {
						const item = flatRows[virtualItem.index];
						if (!item) return null;
						const isActiveSticky =
							item.kind === 'phase' &&
							virtualItem.index === activeStickyIndexRef.current;
						const isActiveAgentSticky =
							item.kind === 'agent' &&
							virtualItem.index === activeStickyAgentIndexRef.current;
						const isSticky = isActiveSticky || isActiveAgentSticky;
						let content: ReactNode;
						if (item.kind === 'phase') {
							content = (
								<PhaseHeader
									group={item.group}
									collapsed={collapsedGroups.has(item.group.key)}
									onToggle={() => toggleGroup(item.group)}
								/>
							);
						} else if (item.kind === 'agent') {
							content = (
								<AgentRunHeader
									run={item.agentRun}
									collapsed={collapsedRuns.has(item.agentRun.key)}
									onToggle={() => toggleRun(item.agentRun)}
								/>
							);
						} else if (item.row.rowKind === 'call') {
							const call = item.row.call;
							content = (
								<CallRow
									call={call}
									expanded={expandedCallKey === item.row.key}
									onToggle={() => toggleCall(call)}
									selected={selectedKey === item.row.key}
									finalized={finalized}
								/>
							);
						} else {
							const event = item.row.event;
							content = (
								<EventRow
									event={event}
									selected={selectedKey === item.row.key}
									running={model.runningObservationKeys.has(item.row.key)}
								/>
							);
						}
						return (
							<div
								key={virtualItem.key}
								data-index={virtualItem.index}
								ref={virtualizer.measureElement}
								style={{
									position: isSticky ? 'sticky' : 'absolute',
									top: isActiveSticky
										? 0
										: isActiveAgentSticky
											? phaseStickyOffset
											: 0,
									left: 0,
									width: '100%',
									zIndex: isSticky ? (isActiveSticky ? 20 : 19) : undefined,
									transform: isSticky
										? undefined
										: `translateY(${virtualItem.start}px)`,
								}}
							>
								{content}
							</div>
						);
					})}
				</div>
			</div>
			{expandedCall && (
				<aside className="min-h-0 min-w-0 overflow-y-auto border-l border-line-1 bg-paper-0/40">
					<div className="sticky top-0 z-10 flex h-11 items-center gap-2 border-b border-line-1 bg-white px-3">
						<span className="min-w-0 flex-1 truncate text-sm font-medium text-ink-900">
							{expandedCall.name ??
								(expandedCall.kind === 'model' ? '模型调用' : '工具调用')}
							<span className="ml-2 font-mono text-[10px] text-ink-500">
								#{expandedCall.call}
							</span>
						</span>
						<button
							type="button"
							onClick={() => setExpandedCallKey(null)}
							className="flex size-7 shrink-0 items-center justify-center rounded-md text-ink-500 hover:bg-ink-900/5 hover:text-ink-900"
							aria-label="关闭调用详情"
						>
							<X className="size-4" />
						</button>
					</div>
					<CallDetailBody
						call={expandedCall}
						details={details}
						onRetry={(callKey) => {
							setDetails((prev) => {
								const next = new Map(prev);
								next.delete(callKey);
								return next;
							});
							loadDetail(expandedCall, true);
						}}
					/>
				</aside>
			)}
		</div>
	);
}
