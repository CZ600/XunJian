import {
	ArrowLeft,
	Cpu,
	AlertTriangle,
	MessageSquareText,
	ChevronDown,
} from 'lucide-react';
import { useEffect, useState } from 'react';
import { useNavigate, useParams } from 'react-router-dom';

import { ConversationViewer } from './ConversationViewer';
import { assessmentTasksApi } from '@/api';
import { workflowPhaseLabel } from '@/components/assessment/labels';
import { Button } from '@/components/ui/button';
import {
	Collapsible,
	CollapsibleContent,
	CollapsibleTrigger,
} from '@/components/ui/collapsible';
import { Skeleton } from '@/components/ui/skeleton';
import { useConversation, useTaskMetrics, useTaskRetries } from '@/hooks/useHistory';
import type { AssessmentTaskResponse } from '@/types/assessment';

/** reason_type → 中文标签。 */
const REASON_LABELS: Record<string, string> = {
	phase_idle_retry: '阶段空转重试',
	interrupted_retry: '中断恢复',
	retryable_failure_retry: '可重试失败恢复',
	agent_retry: 'Agent 内重试',
	model_call_error: '模型 API 异常',
	task_failure: '任务级失败',
};

function formatChineseDuration(seconds: number | null | undefined): string {
	if (seconds == null || !Number.isFinite(seconds)) return '—';
	const total = Math.max(0, Math.round(seconds));
	if (total < 60) return `${total}秒`;
	const minutes = Math.floor(total / 60);
	if (total < 3600) return `${minutes}分${total % 60}秒`;
	return `${Math.floor(total / 3600)}时${Math.floor((total % 3600) / 60)}分`;
}

export function HistoryDetailPage() {
	const { taskId } = useParams<{ taskId: string }>();
	const navigate = useNavigate();
	const [task, setTask] = useState<AssessmentTaskResponse | null>(null);
	const [taskLoading, setTaskLoading] = useState(true);

	useEffect(() => {
		if (!taskId) return;
		let cancelled = false;
		void (async () => {
			setTaskLoading(true);
			try {
				const data = await assessmentTasksApi.get(taskId);
				if (!cancelled) setTask(data);
			} catch {
				if (!cancelled) setTask(null);
			} finally {
				if (!cancelled) setTaskLoading(false);
			}
		})();
		return () => {
			cancelled = true;
		};
	}, [taskId]);

	// 概要数据：进入即加载（轻量）。
	const metricsHook = useTaskMetrics(taskId ?? null, true);
	const retriesHook = useTaskRetries(taskId ?? null, true);
	// 对话明细：懒加载，默认不加载。
	const [conversationOpen, setConversationOpen] = useState(false);
	const conversationHook = useConversation(taskId ?? null, conversationOpen);
	const metrics = metricsHook.data?.metrics ?? [];
	const totalWallClock =
		metrics.find((metric) => metric.wall_clock_seconds != null)
			?.wall_clock_seconds ?? null;
	const totalModelCalls = metrics.reduce(
		(sum, metric) => sum + metric.model_calls,
		0,
	);
	const totalInputTokens = metrics.reduce(
		(sum, metric) => sum + metric.input_tokens,
		0,
	);
	const totalOutputTokens = metrics.reduce(
		(sum, metric) => sum + metric.output_tokens,
		0,
	);
	const totalCacheReadTokens = metrics.reduce(
		(sum, metric) => sum + metric.cache_read_tokens,
		0,
	);
	const totalModelSeconds = metrics.reduce(
		(sum, metric) => sum + metric.model_seconds,
		0,
	);

	if (taskLoading) {
		return (
			<div className="mx-auto max-w-5xl space-y-4 p-6">
				<Skeleton className="h-8 w-48" />
				<Skeleton className="h-32 w-full" />
				<Skeleton className="h-48 w-full" />
			</div>
		);
	}

	if (!task || !taskId) {
		return (
			<div className="p-6 text-sm text-ink-500">
				未找到任务 {taskId}。
			</div>
		);
	}

	return (
		<div className="mx-auto max-w-5xl space-y-6 p-6">
			{/* 顶部概要 */}
			<header className="flex items-center gap-3">
				<Button
					variant="ghost"
					size="sm"
					onClick={() => navigate('/history')}
				>
					<ArrowLeft className="mr-1 size-4" />
					返回
				</Button>
				<div className="min-w-0 flex-1">
					<h1 className="truncate text-lg font-semibold text-ink-900">
						{task.company_name}
					</h1>
					<div className="text-xs text-ink-500">
						{task.company_code} ·{' '}
						{workflowPhaseLabel(task.workflow_phase)} · 修订号{' '}
						{task.revision}
					</div>
				</div>
			</header>

			{/* 指标区 */}
			<section className="mc-stadium p-4">
				<div className="mb-3 flex items-center gap-2">
					<Cpu className="size-4 text-ink-700" />
					<h2 className="text-sm font-semibold text-ink-900">
						Token 消耗与调用次数
					</h2>
				</div>
				{metrics.length > 0 && (
					<div className="mb-3 flex items-center justify-between rounded-lg bg-paper-1 px-3 py-2 text-sm">
						<span className="text-ink-500">总耗时</span>
						<span className="font-medium text-ink-900">
							{formatChineseDuration(totalWallClock)}
						</span>
					</div>
				)}
				{metricsHook.loading ? (
					<Skeleton className="h-24 w-full" />
				) : metrics.length > 0 ? (
					<div className="overflow-x-auto">
						<table className="w-full text-sm">
							<thead>
								<tr className="border-b border-line-1 text-left text-xs text-ink-500">
									<th className="py-2 pr-4 font-medium">Agent</th>
									<th className="py-2 pr-4 font-medium">调用次数</th>
									<th className="py-2 pr-4 font-medium">输入 token</th>
									<th className="py-2 pr-4 font-medium">输出 token</th>
									<th className="py-2 pr-4 font-medium">缓存读取</th>
									<th className="py-2 pr-4 font-medium">模型耗时</th>
								</tr>
							</thead>
							<tbody>
								{metrics.map((m, i) => (
									<tr
										key={i}
										className="border-b border-line-1/60 last:border-0"
									>
										<td className="py-2 pr-4">
											<div className="font-medium text-ink-900">
												{m.agent_name}
											</div>
										</td>
										<td className="py-2 pr-4 text-ink-700">
											{m.model_calls}
										</td>
										<td className="py-2 pr-4 text-ink-700">
											{m.input_tokens.toLocaleString()}
										</td>
										<td className="py-2 pr-4 text-ink-700">
											{m.output_tokens.toLocaleString()}
										</td>
										<td className="py-2 pr-4 text-ink-700">
											{m.cache_read_tokens.toLocaleString()}
										</td>
										<td className="py-2 pr-4 text-ink-700">
											{formatChineseDuration(m.model_seconds)}
										</td>
									</tr>
								))}
								<tr className="border-t border-line-1 bg-paper-1 font-semibold">
									<td className="py-2 pr-4 text-ink-900">
										合计
									</td>
									<td className="py-2 pr-4 text-ink-900">
										{totalModelCalls.toLocaleString()}
									</td>
									<td className="py-2 pr-4 text-ink-900">
										{totalInputTokens.toLocaleString()}
									</td>
									<td className="py-2 pr-4 text-ink-900">
										{totalOutputTokens.toLocaleString()}
									</td>
									<td className="py-2 pr-4 text-ink-900">
										{totalCacheReadTokens.toLocaleString()}
									</td>
									<td className="py-2 pr-4 text-ink-900">
										{formatChineseDuration(totalModelSeconds)}
									</td>
								</tr>
							</tbody>
						</table>
					</div>
				) : (
					<p className="py-4 text-sm text-ink-500">暂无指标数据</p>
				)}
			</section>

			{/* 重试/错误区 */}
			<section className="mc-stadium p-4">
				<div className="mb-3 flex items-center gap-2">
					<AlertTriangle className="size-4 text-ink-700" />
					<h2 className="text-sm font-semibold text-ink-900">
						重试与错误情况
					</h2>
				</div>
				{retriesHook.loading ? (
					<Skeleton className="h-16 w-full" />
				) : retriesHook.data &&
				  retriesHook.data.retries.length > 0 ? (
					<ul className="space-y-2">
						{retriesHook.data.retries.map((r, i) => (
							<li
								key={i}
								className="flex items-center gap-3 rounded-lg bg-paper-1 px-3 py-2"
							>
								<span
									className={`rounded px-2 py-0.5 text-xs font-medium ${
										r.reason_type.includes('error') ||
										r.reason_type.includes('failure')
											? 'bg-verdict-risk/10 text-verdict-risk'
											: 'bg-verdict-warn/10 text-verdict-warn'
									}`}
								>
									{REASON_LABELS[r.reason_type] ?? r.reason_type}
								</span>
								<span className="text-sm text-ink-700">
									× {r.occurrence}
								</span>
								{r.last_detail && (
									<span className="truncate text-xs text-ink-500">
										{r.last_detail}
									</span>
								)}
							</li>
						))}
					</ul>
				) : (
					<p className="py-4 text-sm text-ink-500">
						无重试或错误记录
					</p>
				)}
			</section>

			{/* 对话明细区（懒加载） */}
			<section className="mc-stadium p-4">
				<Collapsible
					open={conversationOpen}
					onOpenChange={setConversationOpen}
				>
					<CollapsibleTrigger asChild>
						<button
							type="button"
							className="mb-3 flex w-full items-center gap-2"
						>
							<MessageSquareText className="size-4 text-ink-700" />
							<h2 className="flex-1 text-left text-sm font-semibold text-ink-900">
								对话记录明细
								<span className="ml-2 text-xs font-normal text-ink-500">
									{conversationOpen
										? `共 ${conversationHook.total} 条`
										: '点击展开加载'}
								</span>
							</h2>
							<ChevronDown
								className={`size-4 text-ink-500 transition-transform ${
									conversationOpen ? 'rotate-180' : ''
								}`}
							/>
						</button>
					</CollapsibleTrigger>
					<CollapsibleContent>
						{conversationOpen && (
							<ConversationViewer
								events={conversationHook.events}
								total={conversationHook.total}
								loading={conversationHook.loading}
								hasMore={conversationHook.hasMore}
								error={conversationHook.error}
								onLoadMore={conversationHook.loadMore}
							/>
						)}
					</CollapsibleContent>
				</Collapsible>
			</section>
		</div>
	);
}
