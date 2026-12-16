/**
 * 运行追踪泳道总览。三道：模型调用 / 工具调用 / 业务与工作流事件。
 * 三道在时间轴上互斥铺满（任一横向位置至多一道有块）：
 * - 模型与工具在 ReAct 循环里严格串行交替，两道按真实执行区间串成
 *   "活动段"渲染（间隙小于最小块宽且无他道活动时桥接），合并视野铺满
 *   活动期；短段膨胀到最小块宽时向锚点与跨道下一块让位，不遮相邻道。
 * - 事件锚点是瞬时点，只落在调用真实占用的空窗里；发生在调用执行中
 *   的锚点（如工具运行时发出的风险状态变化，约占锚点一半）不上泳道
 *   ——台账仍完整展示，泳道保持"某时刻在做什么"的唯一归属。
 */

import type { LaneItem } from './runTraceModel';
import { cn } from '@/lib/utils';

interface RunTraceLanesProps {
	laneItems: LaneItem[];
	timeline: { startMs: number; endMs: number };
	selectedKey: string | null;
	onSelect: (key: string) => void;
}

const LANES: Array<{ lane: LaneItem['lane']; label: string }> = [
	{ lane: 'model', label: '模型调用' },
	{ lane: 'tool', label: '工具调用' },
	{ lane: 'event', label: '业务事件' },
];

/**
 * 块的最小宽度（百分比），保证短调用可被点选；
 * 与下一个块的间距不足时宽度收缩到间距，避免覆盖相邻块。
 */
const MIN_BLOCK_PCT = 0.8;

/**
 * 事件锚点的最小可视宽度（百分比）：空窗窄于此值时放弃该锚点——
 * 2px 最小渲染宽在窄空窗里会盖到相邻调用块，破坏三道互斥。
 */
const ANCHOR_MIN_PCT = 0.1;

/** 泳道上一个渲染块：一个聚类簇及其渲染区间（百分比）。 */
interface LaneBlock {
	first: LaneItem;
	cluster: LaneItem[];
	leftPct: number;
	widthPct: number;
}

function laneBlockClass(status: LaneItem['status'], selected: boolean): string {
	const base = 'absolute top-1/2 h-3.5 -translate-y-1/2';
	// 状态色保持不变；选中叠加深墨描边与亮度提升。不能用 evidence-link
	// 填充表示选中——它是"进行中"的状态色，同时出现时无法区分
	// "用户选的块"和"正在运行的块"。
	let statusClass: string;
	switch (status) {
		case 'success':
			statusClass = 'bg-verdict-pass/70';
			break;
		case 'failure':
			statusClass = 'bg-verdict-risk/80';
			break;
		case 'running':
			statusClass = 'bg-evidence-link/80 mc-lane-running';
			break;
		case 'unknown':
			// ink-400 色阶未在 @theme 定义（只有 900/700/500），用 ink-500
			// 低透明度表现"未知终局"，与 info 事件锚点（70%）区分深浅。
			statusClass = 'bg-ink-500/40';
			break;
		default:
			// 控制事件锚点：中性深灰，保证在纸色泳道底上肉眼可见。
			statusClass = 'bg-ink-500/70';
	}
	return selected
		? cn(base, statusClass, 'z-10 ring-2 ring-ink-900/80 brightness-110')
		: cn(base, statusClass);
}

function formatClock(ms: number): string {
	if (!ms) return '--:--';
	return new Date(ms).toLocaleTimeString('zh-CN', {
		hour: '2-digit',
		minute: '2-digit',
		second: '2-digit',
	});
}

export function RunTraceLanes({
	laneItems,
	timeline,
	selectedKey,
	onSelect,
}: RunTraceLanesProps) {
	const span = Math.max(timeline.endMs - timeline.startMs, 1);
	const toPct = (ms: number) => ((ms - timeline.startMs) / span) * 100;

	/** 区间列表合并为升序不相交区间（相接即并）。 */
	const mergeIntervals = (intervals: Array<[number, number]>): Array<[number, number]> => {
		const merged: Array<[number, number]> = [];
		for (const [start, end] of [...intervals].sort((a, b) => a[0] - b[0])) {
			const last = merged[merged.length - 1];
			if (last !== undefined && start <= last[1]) last[1] = Math.max(last[1], end);
			else merged.push([start, end]);
		}
		return merged;
	};

	/**
	 * 事件锚点聚类：相邻锚点起点间距不足一个最小块宽时聚合为一块——
	 * 成对的阶段切换事件（stage_started + phase_changed）不分行不错开；
	 * 簇与簇起点间距必然 >= 最小块宽，渲染后互不覆盖。
	 */
	const clusterLane = (items: LaneItem[]): LaneItem[][] => {
		const sorted = items
			.slice()
			.sort((a, b) => a.startMs - b.startMs || a.key.localeCompare(b.key));
		const clusters: LaneItem[][] = [];
		for (const item of sorted) {
			const current = clusters[clusters.length - 1];
			if (
				current !== undefined &&
				toPct(item.startMs) - toPct(current[current.length - 1].startMs) < MIN_BLOCK_PCT
			) {
				current.push(item);
			} else {
				clusters.push([item]);
			}
		}
		return clusters;
	};

	// 每次调用的真实执行区间（进行中收敛到时间轴末端），百分比坐标。
	const callIntervals = laneItems
		.filter((item) => item.lane !== 'event')
		.map((item) => ({
			item,
			lane: item.lane as 'model' | 'tool',
			startPct: toPct(item.startMs),
			endPct: toPct(item.endMs ?? timeline.endMs),
		}));
	// 全部调用的真实占用并集：某时刻是否真的有调用在执行，只看它。
	const busy = mergeIntervals(callIntervals.map(({ startPct, endPct }) => [startPct, endPct]));
	// 升序调用起点：钳位左移后的锚点不得越过更早开始的调用。
	const callStarts = callIntervals.map(({ startPct }) => startPct).sort((a, b) => a - b);

	/**
	 * 事件锚点：只落在调用真实占用的空窗里，保证三道互斥。
	 * - 锚点时刻在某次调用的真实执行中（如工具运行时发出的风险状态
	 *   变化，约占锚点一半）→ 吸收进该调用块，不上事件道；台账仍完整
	 *   展示，泳道保持"某时刻在做什么"的唯一归属。
	 * - 空窗右壁是下一个真实占用区间起点；窄于锚点最小可视宽的空窗放弃。
	 */
	const anchorBlocks: LaneBlock[] = [];
	const eventClusters = clusterLane(laneItems.filter((item) => item.lane === 'event'));
	for (let index = 0; index < eventClusters.length; index++) {
		const cluster = eventClusters[index];
		const startPct = Math.max(toPct(cluster[0].startMs), 0);
		if (busy.some(([start, end]) => startPct >= start && startPct < end)) continue;
		const nextAnchorStartPct =
			index + 1 < eventClusters.length
				? Math.max(toPct(eventClusters[index + 1][0].startMs), 0)
				: Number.POSITIVE_INFINITY;
		const gapEndPct = busy.find(([start]) => start > startPct)?.[0] ?? Number.POSITIVE_INFINITY;
		let widthPct = Math.min(MIN_BLOCK_PCT, nextAnchorStartPct - startPct, gapEndPct - startPct);
		// 收尾锚点（如 run.succeeded）恰在时间轴末端，左端向左钳位保持可见；
		// 钳位后不得越过更早开始的调用（否则会盖到其块起点）。
		const leftPct = Math.min(startPct, 100 - widthPct);
		const nextCallStartPct =
			callStarts.find((start) => start > leftPct) ?? Number.POSITIVE_INFINITY;
		widthPct = Math.min(widthPct, nextCallStartPct - leftPct);
		if (widthPct < ANCHOR_MIN_PCT) continue;
		anchorBlocks.push({ first: cluster[0], cluster, leftPct, widthPct });
	}

	/**
	 * 调用块：把每道的真实区间按序串成"活动段"。相邻区间间隙小于最小
	 * 块宽（视觉上本就看不出空隙）且间隙内没有另一道的活动、没有锚点
	 * 块时才桥接为一段；否则断开，把间隙让给对应泳道。
	 */
	interface CallRun {
		lane: 'model' | 'tool';
		startPct: number;
		endPct: number;
		items: LaneItem[];
	}
	const callRuns: CallRun[] = [];
	for (const lane of ['model', 'tool'] as const) {
		// 桥接障碍：另一道的真实区间 + 已放置的锚点块。
		const blockers = mergeIntervals([
			...callIntervals
				.filter((interval) => interval.lane !== lane)
				.map(({ startPct, endPct }) => [startPct, endPct] as [number, number]),
			...anchorBlocks.map(({ leftPct, widthPct }) => [leftPct, leftPct + widthPct] as [number, number]),
		]);
		for (const { item, startPct, endPct } of callIntervals
			.filter((interval) => interval.lane === lane)
			.sort((a, b) => a.startPct - b.startPct)) {
			const run = callRuns[callRuns.length - 1];
			const gapHasBlocker =
				run !== undefined &&
				run.lane === lane &&
				blockers.some(([start, end]) => start < startPct && end > run.endPct);
			if (
				run !== undefined &&
				run.lane === lane &&
				startPct - run.endPct < MIN_BLOCK_PCT &&
				!gapHasBlocker
			) {
				run.endPct = Math.max(run.endPct, endPct);
				run.items.push(item);
			} else {
				callRuns.push({ lane, startPct, endPct, items: [item] });
			}
		}
	}

	/**
	 * 调用块渲染：短段右端膨胀到最小块宽保证可点选，膨胀依次让位——
	 * 锚点块在先（真实空窗内左侧调用段只能膨胀到锚点左沿），跨道下一
	 * 块起点在后。膨胀只发生在真实区间之外的空隙里，三道渲染后互不
	 * 重叠，合并铺满活动期。
	 */
	const anchorLefts = anchorBlocks.map(({ leftPct }) => leftPct).sort((a, b) => a - b);
	const sortedRuns = [...callRuns].sort((a, b) => a.startPct - b.startPct);
	const callBlocks: LaneBlock[] = [];
	for (let index = 0; index < sortedRuns.length; index++) {
		const run = sortedRuns[index];
		const nextStartPct =
			index + 1 < sortedRuns.length
				? sortedRuns[index + 1].startPct
				: Number.POSITIVE_INFINITY;
		const anchorLimit = anchorLefts.find((left) => left > run.startPct) ?? Number.POSITIVE_INFINITY;
		const widthPct =
			Math.min(Math.max(run.endPct, run.startPct + MIN_BLOCK_PCT), anchorLimit, nextStartPct, 100) -
			run.startPct;
		// 完全被同起点块遮蔽（串行下仅浮点误差出现），不上图。
		if (widthPct <= 0) continue;
		callBlocks.push({
			first: run.items[0],
			cluster: run.items,
			leftPct: run.startPct,
			widthPct,
		});
	}
	const laneBlocks: Record<LaneItem['lane'], LaneBlock[]> = {
		model: callBlocks.filter((block) => block.first.lane === 'model'),
		tool: callBlocks.filter((block) => block.first.lane === 'tool'),
		event: anchorBlocks,
	};

	/** 聚合块的显示状态：严重度优先（失败 > 运行中 > 未知 > 原状态）。 */
	const clusterStatus = (cluster: LaneItem[]): LaneItem['status'] => {
		if (cluster.some((item) => item.status === 'failure')) return 'failure';
		if (cluster.some((item) => item.status === 'running')) return 'running';
		if (cluster.some((item) => item.status === 'unknown')) return 'unknown';
		return cluster[0].status;
	};

	const clusterTooltip = (first: LaneItem, cluster: LaneItem[]) => {
		const head = `${first.label}${cluster.length > 1 ? ` 等 ${cluster.length} 项密集活动` : ''}`;
		const end = Math.max(...cluster.map((item) => item.endMs ?? timeline.endMs));
		const duration =
			end > first.startMs
				? ` · ${((end - first.startMs) / 1000).toFixed(1)}s`
				: cluster.some((item) => item.status === 'running')
					? ' · 进行中'
					: '';
		return `${head}${duration}`;
	};

	return (
		<div className="rounded-lg border border-line-1 bg-paper-0 px-3 py-2.5">
			<div className="grid grid-cols-[64px_1fr] gap-x-2 gap-y-0">
				{LANES.map(({ lane, label }) => (
					<div key={lane} className="contents">
						<div className="flex items-center justify-center text-[11px] text-ink-500">
							{label}
						</div>
							<div className="relative h-7 border-b border-line-1/70 last:border-b-0">
								{laneBlocks[lane].map(({ first, cluster, leftPct, widthPct }) => {
									const tooltip = clusterTooltip(first, cluster);
									return (
										<button
											key={first.key}
											type="button"
											title={tooltip}
											aria-label={tooltip}
											onClick={() => onSelect(first.key)}
											className={laneBlockClass(
												clusterStatus(cluster),
												cluster.some((item) => item.key === selectedKey),
											)}
											style={{
												left: `${leftPct}%`,
												width: `${widthPct}%`,
												minWidth: '2px',
											}}
										/>
									);
								})}
							</div>
					</div>
				))}
			</div>
			<div className="mt-1.5 flex items-center justify-between text-[10px] text-ink-500">
				<span className="font-mono tabular-nums">{formatClock(timeline.startMs)}</span>
					<span className="flex items-center gap-3">
						<span className="inline-flex items-center gap-1">
							<span className="inline-block size-2 bg-verdict-pass/70" />
							成功
						</span>
						<span className="inline-flex items-center gap-1">
							<span className="inline-block size-2 bg-verdict-risk/80" />
							失败
						</span>
						<span className="inline-flex items-center gap-1">
							<span className="inline-block size-2 bg-evidence-link/80" />
							进行中
						</span>
						<span className="inline-flex items-center gap-1">
							<span className="inline-block size-2 bg-ink-500/70" />
							事件
						</span>
					</span>
				<span className="font-mono tabular-nums">{formatClock(timeline.endMs)}</span>
			</div>
		</div>
	);
}
