import { useVirtualizer } from '@tanstack/react-virtual';
import {
	ChevronDown,
	ChevronRight,
	MessageSquare,
	Wrench,
	AlertCircle,
	Loader2,
} from 'lucide-react';
import { useRef, useState } from 'react';

import { Button } from '@/components/ui/button';
import type { ConversationEvent } from '@/types/history';

/**
 * 对话明细查看器：虚拟滚动 + 可折叠卡片。
 *
 * - 折叠态：只渲染摘要（时间 / kind / agent / token 数），DOM 极轻。
 * - 展开态：渲染格式化 JSON。仅用户点击展开的那一条才渲染大内容。
 * - 虚拟滚动：上千条事件只渲染可视区 ~20 条 DOM。
 */
interface ConversationViewerProps {
	events: ConversationEvent[];
	total: number;
	loading: boolean;
	hasMore: boolean;
	error: Error | null;
	onLoadMore: () => void;
}

/** kind → 展示标签与图标。 */
function kindMeta(kind: string | null): {
	label: string;
	icon: typeof MessageSquare;
	color: string;
} {
	if (!kind) return { label: '未知', icon: MessageSquare, color: 'text-ink-500' };
	if (kind.startsWith('model_call'))
		return { label: '模型', icon: MessageSquare, color: 'text-brand' };
	if (kind.startsWith('tool_call'))
		return { label: '工具', icon: Wrench, color: 'text-evidence-link' };
	if (kind.includes('error'))
		return { label: '错误', icon: AlertCircle, color: 'text-verdict-risk' };
	return { label: kind, icon: MessageSquare, color: 'text-ink-500' };
}

/** 从事件 record 安全提取 agent 名和 token 摘要。 */
function extractSummary(record: unknown): {
	agent: string;
	tokenHint: string;
} {
	if (!record || typeof record !== 'object') return { agent: '', tokenHint: '' };
	const rec = record as Record<string, unknown>;
	const agent = rec.agent as Record<string, unknown> | undefined;
	const agentName =
		agent && typeof agent === 'object'
			? String(agent.name ?? '')
			: '';
	const value = rec.value as Record<string, unknown> | undefined;
	const usage = value?.usage as Record<string, unknown> | undefined;
	let tokenHint = '';
	if (usage && typeof usage === 'object') {
		const input = usage.input_tokens;
		const output = usage.output_tokens;
		if (typeof input === 'number' || typeof output === 'number') {
			tokenHint = `in:${input ?? 0} out:${output ?? 0}`;
		}
	}
	return { agent: agentName, tokenHint };
}

export function ConversationViewer({
	events,
	total,
	loading,
	hasMore,
	error,
	onLoadMore,
}: ConversationViewerProps) {
	const parentRef = useRef<HTMLDivElement>(null);
	const [expanded, setExpanded] = useState<Set<number>>(new Set());

	const toggle = (line: number) => {
		setExpanded((prev) => {
			const next = new Set(prev);
			if (next.has(line)) next.delete(line);
			else next.add(line);
			return next;
		});
	};

	const virtualizer = useVirtualizer({
		count: events.length,
		getScrollElement: () => parentRef.current,
		estimateSize: () => 56,
		overscan: 8,
	});

	if (error) {
		return (
			<div className="rounded-lg border border-verdict-risk/25 bg-verdict-risk/5 p-4 text-sm text-verdict-risk">
				加载对话明细失败：{error.message}
			</div>
		);
	}

	if (events.length === 0 && !loading) {
		return (
			<div className="py-8 text-center text-sm text-ink-500">
				该任务暂无对话记录
			</div>
		);
	}

	return (
		<div className="flex flex-col">
			<div
				ref={parentRef}
				className="mc-stadium max-h-[600px] overflow-y-auto"
			>
				<div
					style={{
						height: `${virtualizer.getTotalSize()}px`,
						width: '100%',
						position: 'relative',
					}}
				>
					{virtualizer.getVirtualItems().map((virtualItem) => {
						const event = events[virtualItem.index];
						if (!event) return null;
						const meta = kindMeta(event.kind);
						const { agent, tokenHint } = extractSummary(
							event.record,
						);
						const isOpen = expanded.has(event.line);
						const Icon = meta.icon;
						return (
							<div
								key={virtualItem.key}
								data-index={virtualItem.index}
								ref={virtualizer.measureElement}
								style={{
									position: 'absolute',
									top: 0,
									left: 0,
									width: '100%',
									transform: `translateY(${virtualItem.start}px)`,
								}}
							>
								<div className="border-b border-line-1/60">
									<button
										type="button"
										onClick={() => toggle(event.line)}
										className="flex w-full items-center gap-2 px-3 py-2.5 text-left hover:bg-paper-1"
									>
										{isOpen ? (
											<ChevronDown className="size-3.5 shrink-0 text-ink-500" />
										) : (
											<ChevronRight className="size-3.5 shrink-0 text-ink-500" />
										)}
										<Icon
											className={`size-3.5 shrink-0 ${meta.color}`}
										/>
										<span className="shrink-0 text-xs text-ink-500">
											#{event.line}
										</span>
										<span
											className={`shrink-0 text-xs font-medium ${meta.color}`}
										>
											{meta.label}
										</span>
										{agent && (
											<span className="truncate text-xs text-ink-700">
												{agent}
											</span>
										)}
										{tokenHint && (
											<span className="ml-auto shrink-0 rounded bg-paper-1 px-1.5 py-0.5 text-xs text-ink-500">
												{tokenHint}
											</span>
										)}
									</button>
									{isOpen && (
										<div className="px-3 pb-3 pl-9">
											<pre className="max-h-96 overflow-auto rounded-lg bg-ink-900 p-3 text-xs leading-relaxed text-white/85">
												{JSON.stringify(
													event.record,
													null,
													2,
												)}
											</pre>
										</div>
									)}
								</div>
							</div>
						);
					})}
				</div>
			</div>

			<div className="mt-3 flex items-center justify-between">
				<span className="text-xs text-ink-500">
					已加载 {events.length} / {total} 条
				</span>
				{hasMore && (
					<Button
						variant="outline"
						size="sm"
						onClick={onLoadMore}
						disabled={loading}
					>
						{loading ? (
							<Loader2 className="mr-1 size-3.5 animate-spin" />
						) : null}
						{loading ? '加载中…' : '加载更多'}
					</Button>
				)}
			</div>
		</div>
	);
}
