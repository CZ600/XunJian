import {
	Archive,
	FileText,
	Maximize2,
	Minimize2,
	Play,
	RotateCcw,
	Square,
	TriangleAlert,
} from 'lucide-react';
import { useState } from 'react';
import { Link, useLocation, useParams } from 'react-router-dom';
import { toast } from 'sonner';

import { AssessmentAuditTrail } from '@/components/assessment/AssessmentAuditTrail';
import {
	AssessmentStatusBadge,
} from '@/components/assessment/AssessmentStatusBadge';
import { workflowPhaseLabel } from '@/components/assessment/labels';
import { RiskCard } from '@/components/assessment/RiskCard';
import { RunTracePanel } from '@/components/assessment/RunTracePanel';
import { WorkflowStepper } from '@/components/assessment/WorkflowStepper';
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert';
import { Button } from '@/components/ui/button';
import {
	Dialog,
	DialogContent,
	DialogDescription,
	DialogFooter,
	DialogHeader,
	DialogTitle,
} from '@/components/ui/dialog';
import { Skeleton } from '@/components/ui/skeleton';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs';
import { Textarea } from '@/components/ui/textarea';
import { useAssessmentEvents } from '@/hooks/useAssessmentEvents';
import { useAssessmentTask } from '@/hooks/useAssessmentTask';
import { formatApiErrorForAlert } from '@/lib/api-error';
import { cn } from '@/lib/utils';
const riskStateLabels: Record<string, string> = {
	pending: '待验证',
	provisionally_confirmed: '初步确认',
	accepted: '已采信',
	returned: '已打回',
	discarded: '已排除',
	processed: '已处理',
};

function isRuntimeInitialTab(state: unknown): boolean {
	return (
		typeof state === 'object' &&
		state !== null &&
		'initialTab' in state &&
		state.initialTab === 'runtime'
	);
}

export function AssessmentDetailPage() {
	const location = useLocation();
	const { taskId: routeTaskId } = useParams<{ taskId: string }>();
	const taskId = routeTaskId ? decodeURIComponent(routeTaskId) : null;
	const {
		task,
		latestRun,
		loading,
		operation,
		error,
		refetch,
		run,
		retry,
		interrupt,
	} = useAssessmentTask(taskId);
	// latestRun 来自进程内运行快照（权威 REST 状态）：服务重启后为 null，
	// 据此告知事件流 hook 任务是否活跃；不活跃的僵尸任务多次重连无新
	// 事件后判定流终结，不再无限探测。
	const activeRun =
		latestRun?.state === 'queued' ||
		latestRun?.state === 'running' ||
		latestRun?.state === 'interrupting';
	const eventStream = useAssessmentEvents(taskId, {
		// 不看 loading：refetch 的 loading 翻转会让 SSE effect 反复卸载
		// 重挂（历史回放中的 business.* 事件会触发 refetch），造成连接
		// 风暴；hook 内部已按终止事件自行停连。
		enabled: Boolean(task) && task?.archived_at === null,
		active: Boolean(activeRun),
		maxEvents: 2000,
		onTaskChanged: refetch,
	});
	const [interruptOpen, setInterruptOpen] = useState(false);
	const [interruptReason, setInterruptReason] = useState('');
	const [focusMode, setFocusMode] = useState(false);

	const canRun =
		Boolean(task) &&
		task?.archived_at === null &&
		task?.workflow_phase !== 'completed' &&
		task?.execution_condition === 'ready' &&
		!activeRun;
	const canRetry =
		task?.archived_at === null &&
		task?.execution_condition === 'retryable_failure' &&
		latestRun?.state !== 'interrupting';
	const canInterrupt =
		task?.archived_at === null &&
		(latestRun?.state === 'queued' || latestRun?.state === 'running');

	const startRun = async () => {
		try {
			await run();
			eventStream.reconnect();
			toast.success('研判任务已进入后台队列');
		} catch {
			// Hook 已保存并展示结构化错误。
		}
	};

	const retryRun = async () => {
		try {
			await retry();
			eventStream.reconnect();
			toast.success('已从保留的业务进度继续研判');
		} catch {
			// Hook 已保存并展示结构化错误。
		}
	};

	const submitInterrupt = async () => {
		const reason = interruptReason.trim();
		if (!reason) return;
		try {
			await interrupt(reason);
			setInterruptOpen(false);
			setInterruptReason('');
			eventStream.reconnect();
			toast.success('中断请求已提交，将在最近安全点停止');
		} catch {
			// Hook 已保存并展示结构化错误。
		}
	};

	if (loading && !task) {
		return <DetailSkeleton />;
	}

	if (!task) {
		return (
			<div className="flex h-full items-center justify-center p-6">
				<Alert variant="destructive" className="max-w-lg bg-white">
					<TriangleAlert />
					<AlertTitle>无法打开研判任务</AlertTitle>
					<AlertDescription>
						{error ? formatApiErrorForAlert(error) : '任务不存在或已经无法访问。'}
					</AlertDescription>
				</Alert>
			</div>
		);
	}

	const settledRisks = task.risk_points.filter((risk) =>
		['accepted', 'discarded'].includes(risk.status),
	).length;

	return (
		<div
			data-assessment-detail
			className={cn(
				'mx-auto w-full max-w-[1220px] px-5 pb-6 sm:px-8 lg:pb-8',
				focusMode ? 'pt-0 lg:pt-0' : 'pt-3 lg:pt-3',
			)}
		>
			{!focusMode && <header className="border-b border-line-1 pb-2">
				<div className="flex flex-col gap-4 sm:flex-row sm:items-end sm:justify-between">
					<div className="min-w-0">
						<div className="mb-1 flex flex-wrap items-center gap-x-3 gap-y-1 text-sm text-ink-500">
							<span className="font-mono">{task.company_code}</span>
							<span aria-hidden="true">·</span>
							<span>{workflowPhaseLabel(task.workflow_phase)}</span>
							<span aria-hidden="true">·</span>
							<span>
								{settledRisks}/{task.risk_points.length} 项风险已处理
							</span>
						</div>
						<h1 className="text-2xl font-semibold tracking-tight text-ink-900">
							{task.company_name}
						</h1>
					</div>

					<div className="flex flex-wrap items-center gap-2">
						{task.archived_at !== null && (
							<span className="inline-flex items-center gap-1.5 text-xs text-ink-500">
								<Archive className="size-3.5" />
								已归档
							</span>
						)}
						{task.execution_condition !== 'ready' && (
							<AssessmentStatusBadge value={task.execution_condition} />
						)}
						{latestRun &&
							(latestRun.state === 'queued' || latestRun.state === 'interrupting') && (
								<AssessmentStatusBadge value={latestRun.state} />
							)}
						{canRun && (
							<Button onClick={() => void startRun()} disabled={operation !== null}>
								<Play />
								开始研判
							</Button>
						)}
						{canRetry && (
							<Button onClick={() => void retryRun()} disabled={operation !== null}>
								<RotateCcw />
								继续研判
							</Button>
						)}
						{canInterrupt && (
							<Button
								onClick={() => setInterruptOpen(true)}
								disabled={operation !== null}
								variant="outline"
								className="text-verdict-risk hover:text-verdict-risk"
							>
								<Square />
								中断
							</Button>
						)}
					</div>
				</div>
			</header>}

				{!focusMode && error && (
					<Alert variant="destructive" className="mb-5 bg-white">
						<TriangleAlert />
						<AlertTitle>任务操作失败</AlertTitle>
						<AlertDescription>{formatApiErrorForAlert(error)}</AlertDescription>
					</Alert>
				)}

			{!focusMode && <section className="mb-3 border-b border-line-1 py-2">
				<WorkflowStepper
					current={task.workflow_phase}
					running={task.execution_condition === 'running' || activeRun}
				/>
			</section>}

				<Tabs
					defaultValue={isRuntimeInitialTab(location.state) ? 'runtime' : 'risks'}
					className="gap-4"
				>
					<div className="flex w-full items-center border-b border-line-1">
						<TabsList variant="line" className="justify-start border-0">
							<TabsTrigger value="risks" className="flex-none px-4">风险与证据</TabsTrigger>
							<TabsTrigger value="runtime" className="flex-none px-4">运行追踪</TabsTrigger>
							<TabsTrigger value="audit" className="flex-none px-4">业务审计</TabsTrigger>
							<TabsTrigger value="report" className="flex-none px-4">研判报告</TabsTrigger>
						</TabsList>
						<Button
							type="button"
							variant="outline"
							size="sm"
							onClick={() => setFocusMode((current) => !current)}
							className="ml-auto mr-1 shrink-0 border-line-1 bg-white text-ink-700"
							aria-label={focusMode ? '退出全屏' : '全屏显示'}
							aria-pressed={focusMode}
						>
							{focusMode ? <Minimize2 /> : <Maximize2 />}
							{focusMode ? '退出' : '全屏'}
						</Button>
					</div>

					<TabsContent value="risks">
						{task.risk_hypotheses.length > 0 && (
							<section className="mb-7" aria-labelledby="hypotheses-title">
								<div className="mb-2 flex items-baseline justify-between border-b border-line-1 pb-2">
									<h2 id="hypotheses-title" className="text-base font-semibold text-ink-900">
										风险假设
									</h2>
									<span className="text-xs text-ink-500">{task.risk_hypotheses.length} 项</span>
								</div>
								<ul className="divide-y divide-line-1">
									{task.risk_hypotheses.map((hypothesis) => (
										<li
											key={hypothesis.hypothesis_id}
											className="grid gap-1 py-2.5 sm:grid-cols-[auto_1fr_auto] sm:gap-5"
											title={hypothesis.hypothesis_id}
										>
											<span className="w-20 text-xs font-medium leading-6 text-brand">
												{hypothesis.risk_type}
											</span>
											<div>
												<p className="text-sm leading-6 text-ink-700">{hypothesis.description}</p>
											{hypothesis.discard_reason && (
												<p className="mt-1 text-xs leading-5 text-ink-500">
													丢弃原因：{hypothesis.discard_reason}
												</p>
											)}
											</div>
											<span className="text-xs text-ink-500">
												{riskStateLabels[hypothesis.status] ?? '状态未知'}
											</span>
										</li>
									))}
								</ul>
							</section>
						)}
						{task.risk_points.length === 0 ? (
							<div className="border-y border-line-1 py-10 text-center text-sm text-ink-500">
								尚未形成风险点
							</div>
						) : (
							<section aria-labelledby="risk-points-title">
								<div className="mb-2 flex items-baseline justify-between border-b border-line-1 pb-2">
									<h2 id="risk-points-title" className="text-base font-semibold text-ink-900">
										风险点
									</h2>
									<span className="text-xs text-ink-500">{task.risk_points.length} 项</span>
								</div>
								<div className="divide-y divide-line-1">
									{task.risk_points.map((risk) => (
										<RiskCard key={risk.risk_point_id} risk={risk} />
									))}
								</div>
							</section>
						)}
					</TabsContent>

					<TabsContent value="runtime">
						<RunTracePanel
							taskId={taskId ?? ''}
							events={eventStream.events}
							connectionState={eventStream.connectionState}
							focusMode={focusMode}
						/>
					</TabsContent>

					<TabsContent value="audit">
						<AssessmentAuditTrail records={task.audit_records} />
					</TabsContent>

					<TabsContent value="report">
						<section className="flex min-h-28 items-center justify-between gap-5 border-y border-line-1 py-5">
							<div>
								<h2 className="text-base font-semibold text-ink-900">
									{task.report_available ? '研判报告已生成' : '研判报告尚未生成'}
								</h2>
								<p className="mt-1 text-sm text-ink-500">
									{task.report_available
										? '查看完整报告或下载归档。'
										: '任务完成报告生成后即可查看。'}
								</p>
							</div>
							{task.report_available && (
								<Button asChild>
										<Link
											to={`/assessment/${encodeURIComponent(task.task_id)}/report`}
										>
											<FileText />
											查看报告
										</Link>
									</Button>
								)}
						</section>
					</TabsContent>
					</Tabs>

				<Dialog open={interruptOpen} onOpenChange={setInterruptOpen}>
					<DialogContent>
						<DialogHeader>
							<DialogTitle>中断当前研判任务</DialogTitle>
							<DialogDescription>
								任务会在最近安全点停止，已经提交的风险进度不会回滚。
							</DialogDescription>
						</DialogHeader>
						<Textarea
							value={interruptReason}
							onChange={(event) => setInterruptReason(event.target.value)}
							placeholder="请填写中断原因"
							maxLength={1000}
							className="min-h-28"
							autoFocus
						/>
						<DialogFooter>
							<Button variant="outline" onClick={() => setInterruptOpen(false)}>
								取消
							</Button>
							<Button
								variant="destructive"
								onClick={() => void submitInterrupt()}
								disabled={!interruptReason.trim() || operation === 'interrupt'}
							>
								<Square />
								{operation === 'interrupt' ? '正在提交…' : '确认中断'}
							</Button>
						</DialogFooter>
					</DialogContent>
				</Dialog>
			</div>
		);
}

function DetailSkeleton() {
	return (
		<div className="mx-auto max-w-[1500px] space-y-5 p-6 sm:p-8">
			<Skeleton className="h-8 w-40" />
			<Skeleton className="h-44 w-full rounded-2xl" />
			<div className="grid gap-4 xl:grid-cols-[1fr_280px]">
				<Skeleton className="h-40 w-full rounded-xl" />
				<Skeleton className="h-40 w-full rounded-xl" />
			</div>
			<Skeleton className="h-80 w-full rounded-xl" />
		</div>
	);
}
