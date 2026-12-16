import { motion } from 'framer-motion';
import {
	Activity,
	ChevronRight,
	ClipboardList,
	FileText,
	Plus,
	TriangleAlert,
} from 'lucide-react';
import { Link, useNavigate } from 'react-router-dom';

import { workflowPhaseLabel } from '@/components/assessment/labels';
import { SystemHealthStatus, type HealthState } from '@/components/assessment/SystemHealthStatus';
import { Button } from '@/components/ui/button';
import {
	Empty,
	EmptyDescription,
	EmptyHeader,
	EmptyMedia,
	EmptyTitle,
} from '@/components/ui/empty';
import { Skeleton } from '@/components/ui/skeleton';
import { useAssessmentTasks } from '@/hooks/useAssessmentTasks';
import type { AssessmentTaskSummary } from '@/types/assessment';

/** “最新任务”区域单页展示的条数。 */
const LATEST_TASKS_COUNT = 6;

/**
 * 任务控制台首页（总览）。
 * 侧边栏已提取到全局 AssessmentLayout，本组件只负责渲染右侧首页内容：
 * 任务总览横幅 + 任务队列 + 优先处理 / 报告就绪。
 */
export function AssessmentListPage() {
	const { tasks, loading, error } = useAssessmentTasks();
	const navigate = useNavigate();
	const backendState: HealthState =
		loading && tasks.length === 0 ? 'checking' : error ? 'offline' : 'healthy';

	const selectTask = (taskId: string) => {
		navigate(`/assessment/${encodeURIComponent(taskId)}`);
	};
	const openReport = (taskId: string) => {
		navigate(`/assessment/${encodeURIComponent(taskId)}/report`);
	};

	return (
		<TaskConsoleHome
			tasks={tasks}
			loading={loading}
			backendState={backendState}
			onSelectTask={selectTask}
			onOpenReport={openReport}
		/>
	);
}

interface TaskConsoleHomeProps {
	tasks: AssessmentTaskSummary[];
	loading: boolean;
	backendState: HealthState;
	onSelectTask: (taskId: string) => void;
	onOpenReport: (taskId: string) => void;
}

function TaskConsoleHome({
	tasks,
	loading,
	backendState,
	onSelectTask,
	onOpenReport,
}: TaskConsoleHomeProps) {
	const attentionTasks = tasks.filter((task) =>
		['retryable_failure', 'human_intervention'].includes(
			task.execution_condition,
		),
	);
	const reportTasks = tasks.filter((task) => task.report_available);
	const overviewCounts = {
		completed: tasks.filter((task) => task.workflow_phase === 'completed')
			.length,
		running: tasks.filter((task) => task.execution_condition === 'running')
			.length,
		retryable: tasks.filter(
			(task) => task.execution_condition === 'retryable_failure',
		).length,
		reports: reportTasks.length,
	};

	if (loading && tasks.length === 0) {
		return (
			<div className="mx-auto w-full max-w-[1500px] space-y-4 p-4 sm:p-6">
				<div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_260px]">
					<Skeleton className="h-36 rounded-lg" />
					<Skeleton className="h-36 rounded-lg" />
				</div>
				<div className="grid gap-4 xl:grid-cols-[minmax(0,1.6fr)_360px]">
					<Skeleton className="h-[480px] rounded-lg" />
					<div className="space-y-4">
						<Skeleton className="h-56 rounded-lg" />
						<Skeleton className="h-52 rounded-lg" />
					</div>
				</div>
			</div>
		);
	}

	return (
		<div className="mx-auto w-full max-w-[1500px] space-y-4 p-4 sm:p-6">
			<div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_260px]">
				<motion.section
					initial={{ opacity: 0, y: 8 }}
					animate={{ opacity: 1, y: 0 }}
					transition={{ duration: 0.2 }}
					className="mc-stadium flex flex-col gap-5 px-7 py-7 lg:flex-row lg:items-center lg:justify-between"
				>
					<div>
						<h2 className="text-xl font-semibold text-ink-900">任务总览</h2>
					</div>
					<div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
						<HomePhaseMetric label="已完成" value={overviewCounts.completed} />
						<HomePhaseMetric label="运行中" value={overviewCounts.running} />
						<HomePhaseMetric label="可重试" value={overviewCounts.retryable} />
						<HomePhaseMetric label="报告数" value={overviewCounts.reports} />
					</div>
					<Button asChild>
						<Link to="/assessment/new">
							<Plus />
							新建研判任务
						</Link>
					</Button>
				</motion.section>
				<SystemHealthStatus backendState={backendState} />
			</div>

			<div className="grid items-start gap-5 xl:grid-cols-[minmax(0,1.6fr)_360px]">
				<section className="mc-stadium overflow-hidden">
					<div className="flex items-center justify-between border-b border-line-1 px-5 py-4">
						<div>
							<h3 className="font-display font-bold text-ink-900">最新任务</h3>
							<p className="mt-1 text-xs text-ink-500">
								共 {tasks.length} 个未归档任务，显示最新 {Math.min(tasks.length, LATEST_TASKS_COUNT)} 条
							</p>
						</div>
					</div>

					{tasks.length > 0 ? (
						<div className="divide-y divide-line-1">
							{tasks.slice(0, LATEST_TASKS_COUNT).map((task) => (
								<HomeTaskRow
									key={task.task_id}
									task={task}
									onSelect={() => onSelectTask(task.task_id)}
								/>
							))}
						</div>
					) : (
						<Empty className="min-h-80">
							<EmptyHeader>
								<EmptyMedia variant="icon">
									<ClipboardList />
								</EmptyMedia>
								<EmptyTitle>还没有研判任务</EmptyTitle>
								<EmptyDescription>
									创建首个上市公司风险研判任务后，进度会显示在这里。
								</EmptyDescription>
							</EmptyHeader>
						</Empty>
					)}
				</section>

				<div className="space-y-4">
					<HomeQueueSection
						icon={TriangleAlert}
						title="优先处理"
						description="可重试或需要人工干预"
						tasks={attentionTasks}
						emptyText="当前没有需要优先处理的任务"
						tone="amber"
						onSelectTask={onSelectTask}
					/>
					<HomeQueueSection
						icon={FileText}
						title="报告就绪"
						description="已生成可查看的研判报告"
						tasks={reportTasks}
						emptyText="当前没有已生成的研判报告"
						tone="violet"
						onSelectTask={onOpenReport}
					/>
				</div>
			</div>
		</div>
	);
}

function HomePhaseMetric({ label, value }: { label: string; value: number }) {
	return (
		<div className="min-w-24 rounded-lg bg-paper-1 px-4 py-3">
			<div className="font-mono text-lg font-bold tabular-nums text-ink-900">{value}</div>
			<div className="mt-1 text-[11px] text-ink-500">{label}</div>
		</div>
	);
}

function HomeTaskRow({
	task,
	onSelect,
}: {
	task: AssessmentTaskSummary;
	onSelect: () => void;
}) {
	const settledRisks = task.risk_points.filter((risk) =>
		['accepted', 'discarded'].includes(risk.status),
	).length;
	const allSettled = task.risk_points.length > 0 && settledRisks === task.risk_points.length;
	const initial = companyInitial(task.company_name);

	return (
		<button
			type="button"
			onClick={onSelect}
			className="grid w-full cursor-pointer items-center gap-3 px-5 py-4 text-left transition-colors hover:bg-paper-1 focus-visible:bg-paper-1 focus-visible:outline-none sm:grid-cols-[minmax(0,1.5fr)_150px_120px_24px]"
			aria-label={`进入${task.company_name}研判详情`}
		>
			<div className="flex min-w-0 items-center gap-3">
				<div className="flex size-9 shrink-0 items-center justify-center rounded-lg bg-paper-1 text-sm font-bold text-ink-700">
					{initial}
				</div>
				<div className="min-w-0">
					<div className="truncate font-display text-sm font-bold text-ink-900">
						{task.company_name}
					</div>
					<div className="mt-1 truncate font-mono text-xs text-ink-500">
						{task.company_code} · REV {task.revision}
					</div>
				</div>
			</div>
			<div>
				<div className="text-[11px] text-ink-500">当前阶段</div>
				<div className="mt-1 text-sm font-medium text-ink-700">
					{workflowPhaseLabel(task.workflow_phase)}
				</div>
			</div>
			<div>
				<div className="text-[11px] text-ink-500">风险收敛</div>
				<div
					className={`mt-1 inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 font-mono text-sm font-medium tabular-nums ${
						allSettled
							? 'bg-verdict-pass/10 text-verdict-pass ring-1 ring-verdict-pass/20'
							: 'text-ink-700'
					}`}
				>
					{task.risk_points.length === 0
						? '待生成'
						: `${settledRisks}/${task.risk_points.length}`}
				</div>
			</div>
			<ChevronRight className="size-4 text-ink-500" />
		</button>
	);
}

interface HomeQueueSectionProps {
	icon: typeof Activity;
	title: string;
	description: string;
	tasks: AssessmentTaskSummary[];
	emptyText: string;
	tone: 'amber' | 'violet';
	onSelectTask: (taskId: string) => void;
}

function HomeQueueSection({
	icon: Icon,
	title,
	description,
	tasks,
	emptyText,
	tone,
	onSelectTask,
}: HomeQueueSectionProps) {
	const toneClasses =
		tone === 'amber'
			? 'bg-verdict-warn/10 text-verdict-warn'
			: 'bg-brand/10 text-brand';

	return (
		<section className="mc-stadium overflow-hidden">
			<div className="flex items-start gap-3 border-b border-line-1 px-4 py-4">
				<div
					className={`flex size-8 shrink-0 items-center justify-center rounded-lg ${toneClasses}`}
				>
					<Icon className="size-4" />
				</div>
				<div>
					<h3 className="font-display text-sm font-bold text-ink-900">{title}</h3>
					<p className="mt-1 text-xs text-ink-500">{description}</p>
				</div>
			</div>
			{tasks.length > 0 ? (
				<div className="divide-y divide-line-1">
					{tasks.slice(0, 4).map((task) => (
						<button
							key={task.task_id}
							type="button"
							onClick={() => onSelectTask(task.task_id)}
							className="flex w-full cursor-pointer items-center gap-3 px-4 py-3 text-left transition-colors hover:bg-paper-1 focus-visible:bg-paper-1 focus-visible:outline-none"
						>
							<div className="min-w-0 flex-1">
								<div className="truncate text-sm font-medium text-ink-900">
									{task.company_name}
								</div>
								<div className="mt-1 truncate font-mono text-[11px] text-ink-500">
									{task.company_code} ·{' '}
									{workflowPhaseLabel(task.workflow_phase)}
								</div>
							</div>
							<ChevronRight className="size-4 shrink-0 text-ink-500" />
						</button>
					))}
				</div>
			) : (
				<p className="px-4 py-6 text-sm text-ink-500">{emptyText}</p>
			)}
		</section>
	);
}

/* —— 公司首字母工具（首页任务行用）：浅灰磁贴，中性不抢语义色 —— */

function companyInitial(companyName: string): string {
	const normalizedName = companyName.trim();
	return normalizedName ? Array.from(normalizedName)[0].toLocaleUpperCase() : '?';
}
