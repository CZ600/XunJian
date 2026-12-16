import { AnimatePresence, motion } from 'framer-motion';
import { Archive, BookOpen, Building2, ChevronDown, FlaskConical, History, LogOut, PanelLeftClose, PanelLeftOpen, Plus, Search } from 'lucide-react';
import { useMemo, useState } from 'react';
import { Link, Outlet, useLocation, useNavigate, useParams } from 'react-router-dom';

import { authApi } from '@/api';
import { clearAuthToken } from '@/api/client';
import { workflowPhaseLabel } from '@/components/assessment/labels';
import { DeleteDialog } from '@/components/dialog/DeleteDialog';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { PaginationBar } from '@/components/ui/pagination-bar';
import { Skeleton } from '@/components/ui/skeleton';
import { useAssessmentTasks } from '@/hooks/useAssessmentTasks';
import { DEFAULT_PAGE_SIZE, filterTasksByQuery, matchesTaskQuery, paginate } from '@/lib/assessment-list';
import type { AssessmentTaskSummary } from '@/types/assessment';

/* —— 侧栏任务卡（从 AssessmentListPage 迁移，active 改为读路由 taskId） —— */

interface TaskNavCardProps {
	task: AssessmentTaskSummary;
	active: boolean;
	expanded: boolean;
	archived?: boolean;
	archiving: boolean;
	onSelect: () => void;
	onArchive?: () => void;
}

function TaskNavCard({
	task,
	active,
	expanded,
	archived = false,
	archiving,
	onSelect,
	onArchive,
}: TaskNavCardProps) {
	const settledRisks = task.risk_points.filter((risk) =>
		['accepted', 'discarded'].includes(risk.status),
	).length;
	return (
		<article className="group/task relative">
			<button
				type="button"
				onClick={onSelect}
				className={`flex h-12 w-full items-center overflow-hidden rounded-md px-3 py-1.5 text-left transition-colors duration-200 ${
					expanded ? 'gap-2' : 'gap-0'
				} ${expanded && !archived && onArchive ? 'pr-10' : ''
				} ${
					active
						? 'bg-ink-900/[0.08] text-ink-900'
						: 'bg-transparent text-ink-700 hover:bg-ink-900/5 hover:text-ink-900'
				}`}
				aria-label={`打开${task.company_name}${archived ? '已归档' : ''}研判详情`}
			>
				<div className="flex size-8 shrink-0 items-center justify-center text-ink-500">
					<Building2 className="size-4" aria-hidden="true" />
				</div>
				<div
					className={`overflow-hidden transition-[width,opacity] duration-200 ${
						expanded
							? 'min-w-0 flex-1 opacity-100'
							: 'w-0 flex-none opacity-0'
					}`}
				>
					<div className="flex min-w-0 items-center gap-2">
						<div className="truncate text-[13px] font-semibold">
							{task.company_name}
						</div>
						{task.execution_condition !== 'ready' && (
							<span className={`whitespace-nowrap text-[10px] font-medium ${
								task.execution_condition === 'running'
									? 'text-brand'
									: 'text-verdict-warn'
							}`}>
								{task.execution_condition === 'running' ? '运行中' : '可重试'}
							</span>
						)}
					</div>
					<div className="mt-0.5 truncate text-[11px] text-ink-500">
						{task.company_code} · {workflowPhaseLabel(task.workflow_phase)} ·{' '}
						{task.risk_points.length === 0
							? '风险待生成'
							: `${settledRisks}/${task.risk_points.length} 项风险`}
					</div>
				</div>
			</button>
			{!archived && onArchive && (
				<button
					type="button"
					onClick={(event) => {
						event.stopPropagation();
						onArchive();
					}}
					disabled={task.execution_condition === 'running' || archiving}
					className={`absolute top-1.5 right-2 size-7 items-center justify-center rounded-md text-ink-500 opacity-0 transition hover:bg-ink-900/5 hover:text-ink-900 disabled:pointer-events-none disabled:opacity-30 group-hover/task:opacity-100 ${
						expanded ? 'flex' : 'hidden'
					}`}
					aria-label={`归档${task.company_name}研判任务`}
				>
					<Archive className="size-3.5" />
				</button>
			)}
		</article>
	);
}

/* —— 全局布局：侧栏常驻 + 右侧 Outlet 渲染子路由 —— */

export function AssessmentLayout() {
	const {
		tasks,
		loading,
		archivingTaskId,
		archive,
	} = useAssessmentTasks();
	const {
		tasks: archivedTasks,
		total: archivedTotal,
		loading: archivedLoading,
		error: archivedError,
	} = useAssessmentTasks({ archived: true });

	const navigate = useNavigate();
	const location = useLocation();
	const params = useParams<{ taskId?: string }>();

	const [query, setQuery] = useState('');
	const [activePage, setActivePage] = useState(1);
	const [archivedPage, setArchivedPage] = useState(1);
	const [sidebarCollapsed, setSidebarCollapsed] = useState(() => {
		try {
			return localStorage.getItem('assessment-sidebar-collapsed') === '1';
		} catch {
			return false;
		}
	});
	const expanded = !sidebarCollapsed;

	const toggleSidebar = () => {
		setSidebarCollapsed((collapsed) => {
			const next = !collapsed;
			try {
				localStorage.setItem('assessment-sidebar-collapsed', next ? '1' : '0');
			} catch {
				/* localStorage 不可用时忽略持久化 */
			}
			return next;
		});
	};
	const [archivedExpanded, setArchivedExpanded] = useState(false);
	const [taskToArchive, setTaskToArchive] =
		useState<AssessmentTaskSummary | null>(null);

	// 从路由解析当前 taskId，用于侧栏高亮。
	// 详情页 /assessment/:taskId 与报告页 /assessment/:taskId/report 都会带上此 param。
	const routeTaskId = params.taskId ?? null;

	const pageTitle = location.pathname.startsWith('/assessment/new')
		? '新建研判任务'
		: location.pathname.includes('/report')
			? '研判报告'
			: location.pathname.startsWith('/history')
				? '历史记录'
				: location.pathname.startsWith('/evolution')
					? '自进化审查台'
					: location.pathname.startsWith('/skills')
						? 'Skill 库'
						: location.pathname === '/assessment' || location.pathname === '/'
							? '任务控制台'
							: '任务详情';

	const filteredTasks = useMemo(
		() => filterTasksByQuery(tasks, query),
		[tasks, query],
	);
	const filteredArchivedTasks = useMemo(
		() =>
			archivedTasks.filter(
				(task) => task.archived_at !== null && matchesTaskQuery(task, query),
			),
		[archivedTasks, query],
	);
	const activeTotalPages = Math.max(
		1,
		Math.ceil(filteredTasks.length / DEFAULT_PAGE_SIZE),
	);
	const safeActivePage = Math.min(activePage, activeTotalPages);
	const archivedTotalPages = Math.max(
		1,
		Math.ceil(filteredArchivedTasks.length / DEFAULT_PAGE_SIZE),
	);
	const safeArchivedPage = Math.min(archivedPage, archivedTotalPages);
	const pagedActiveTasks = useMemo(
		() => paginate(filteredTasks, safeActivePage, DEFAULT_PAGE_SIZE),
		[filteredTasks, safeActivePage],
	);
	const pagedArchivedTasks = useMemo(
		() => paginate(filteredArchivedTasks, safeArchivedPage, DEFAULT_PAGE_SIZE),
		[filteredArchivedTasks, safeArchivedPage],
	);

	const selectTask = (taskId: string) => {
		navigate(`/assessment/${encodeURIComponent(taskId)}`);
	};

	const showHome = () => {
		navigate('/assessment');
	};

	// 注销服务端会话；网络失败也清理本地登录态并回到登录页。
	const logout = async () => {
		try {
			await authApi.logout();
		} catch {
			// 后端会话由令牌有效期兜底，本地仍可直接退出。
		}
		clearAuthToken();
		localStorage.removeItem('username');
		navigate('/login', { replace: true });
	};

	const confirmArchive = async () => {
		if (!taskToArchive) return;
		const archivedTaskId = taskToArchive.task_id;
		await archive(taskToArchive.task_id);
		setTaskToArchive(null);
		// 归档当前正在查看的任务时，返回首页
		if (routeTaskId === archivedTaskId) showHome();
	};

	return (
		<main className="mc-page flex h-full min-w-0 overflow-hidden">
			{/* —— 侧栏（全局常驻，参与文档流，不悬浮覆盖内容区） —— */}
			<aside
				className={`flex h-full shrink-0 flex-col overflow-hidden border-r border-line-1 bg-panel-0 text-ink-900 transition-[width] duration-300 ease-out ${
					expanded ? 'w-[280px]' : 'w-[72px]'
				}`}
			>
				<motion.button
					type="button"
					onClick={showHome}
					whileHover={{ scale: 1.02 }}
					whileTap={{ scale: 0.98 }}
					transition={{ type: 'spring', stiffness: 420, damping: 22 }}
					className="flex h-14 shrink-0 items-center gap-2.5 border-b border-line-1 px-4 text-left outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-brand/50"
					aria-label="返回任务控制台主页"
					title="返回任务控制台主页"
				>
					<span className="flex size-10 shrink-0 items-center justify-center overflow-hidden rounded-lg bg-white shadow-card">
						<img
							src="/logo.png"
							alt="询鉴"
							className="size-full object-cover"
							draggable={false}
						/>
					</span>
					<span
						className={`min-w-0 flex-1 transition-opacity duration-200 ${
							expanded ? 'opacity-100' : 'opacity-0'
						}`}
					>
						<img
							src="/title.png"
							alt="询鉴智能体"
							className="h-[25px] max-w-full object-fill"
							draggable={false}
						/>
					</span>
				</motion.button>

				<div className="flex h-14 shrink-0 items-center gap-2 border-b border-line-1 px-5">
					{expanded ? (
						<div className="relative min-w-0 flex-1">
							<Search className="absolute top-1/2 left-2.5 size-3.5 -translate-y-1/2 text-ink-500/70" />
							<Input
								value={query}
								onChange={(event) => {
									const nextQuery = event.target.value;
									setQuery(nextQuery);
									setActivePage(1);
									setArchivedPage(1);
									if (nextQuery.length > 0) {
										setArchivedExpanded(true);
									}
								}}
								placeholder="搜索公司、代码、任务"
								className="h-8 border-line-1 bg-white pl-8 text-xs text-ink-900 placeholder:text-ink-500/60 focus-visible:ring-brand/25"
								aria-label="搜索研判任务"
							/>
						</div>
					) : (
						<Button
							type="button"
							variant="ghost"
							size="icon"
							onClick={() => setSidebarCollapsed(false)}
							className="size-8 shrink-0 text-ink-500 hover:bg-ink-900/5 hover:text-ink-900"
							aria-label="展开侧栏以搜索"
							tooltip="搜索"
						>
							<Search className="size-4" aria-hidden="true" />
						</Button>
					)}
				</div>

					<div className="flex min-h-0 flex-1 flex-col">
						<div className="min-h-0 flex-1 overflow-y-auto overflow-x-hidden p-2 [scrollbar-gutter:stable]">
							{loading && tasks.length === 0 ? (
								<div className="space-y-2">
									{Array.from({ length: 6 }, (_, index) => (
										<Skeleton key={index} className="h-14 rounded-lg bg-paper-1" />
									))}
								</div>
							) : filteredTasks.length === 0 ? (
								<p className="px-2 py-3 text-xs text-ink-500">
									{query ? '没有匹配的任务' : '暂无任务'}
								</p>
							) : (
								<motion.div
									key={safeActivePage}
									initial={{ opacity: 0 }}
									animate={{ opacity: 1 }}
									transition={{ duration: 0.15 }}
									className="space-y-1.5"
								>
									{pagedActiveTasks.map((task) => (
										<TaskNavCard
											key={task.task_id}
											task={task}
											active={task.task_id === routeTaskId}
											expanded={expanded}
											archiving={archivingTaskId === task.task_id}
											onSelect={() => selectTask(task.task_id)}
											onArchive={() => setTaskToArchive(task)}
										/>
									))}
								</motion.div>
							)}
						</div>

						{expanded && filteredTasks.length > DEFAULT_PAGE_SIZE && (
							<div className="shrink-0 border-t border-line-1 px-2 py-1.5">
								<PaginationBar
									compact
									page={safeActivePage}
									pageSize={DEFAULT_PAGE_SIZE}
									total={filteredTasks.length}
									onPageChange={setActivePage}
								/>
							</div>
						)}

						<div className="shrink-0 border-t border-line-1">
							<button
								type="button"
								onClick={() => setArchivedExpanded((expanded) => !expanded)}
								className={`flex h-10 w-full items-center overflow-hidden rounded-md text-left text-ink-700 transition-colors hover:bg-ink-900/5 hover:text-ink-900 ${
									expanded ? 'gap-2 px-3' : 'gap-0 px-5'
								}`}
								aria-expanded={archivedExpanded}
								aria-controls="archived-task-list"
							>
								<span className="flex size-8 shrink-0 items-center justify-center text-ink-500">
									<Archive className="size-4" />
								</span>
								<span
									className={`truncate text-xs font-semibold transition-[width,opacity] duration-200 ${
										expanded
											? 'min-w-0 flex-1 opacity-100'
											: 'w-0 flex-none opacity-0'
									}`}
								>
									已归档
									<span className="ml-2 font-mono text-[11px] font-normal text-ink-500">
										{archivedTotal}
									</span>
								</span>
								<ChevronDown
									className={`size-3.5 shrink-0 transition-all duration-200 ${
										archivedExpanded ? 'rotate-180' : ''
									} ${expanded ? 'opacity-100' : 'w-0 opacity-0'}`}
								/>
							</button>

							<AnimatePresence initial={false}>
								{archivedExpanded && (
									<motion.div
										id="archived-task-list"
										initial={{ height: 0, opacity: 0 }}
										animate={{ height: 'auto', opacity: 1 }}
										exit={{ height: 0, opacity: 0 }}
										transition={{ duration: 0.2 }}
										className="overflow-hidden"
									>
										<div className="max-h-64 space-y-1.5 overflow-y-auto overflow-x-hidden border-t border-line-1 p-2 [scrollbar-gutter:stable]">
											{archivedLoading && archivedTasks.length === 0 ? (
												<div className="space-y-1.5">
													{Array.from({ length: 2 }, (_, index) => (
														<Skeleton
															key={index}
															className="h-12 rounded-lg bg-paper-1"
														/>
													))}
												</div>
											) : archivedError && expanded ? (
												<p className="px-2 py-3 text-xs leading-5 text-verdict-risk">
													已归档任务加载失败
												</p>
											) : filteredArchivedTasks.length > 0 ? (
												<motion.div
													key={safeArchivedPage}
													initial={{ opacity: 0 }}
													animate={{ opacity: 1 }}
													transition={{ duration: 0.15 }}
													className="space-y-1.5"
												>
													{pagedArchivedTasks.map((task) => (
														<TaskNavCard
															key={task.task_id}
															task={task}
															active={task.task_id === routeTaskId}
															expanded={expanded}
															archived
															archiving={false}
															onSelect={() => selectTask(task.task_id)}
														/>
													))}
												</motion.div>
											) : expanded ? (
												<p className="px-2 py-3 text-xs text-ink-500">
													{query ? '没有匹配的归档任务' : '暂无已归档任务'}
												</p>
											) : null}
										</div>
										{expanded &&
											filteredArchivedTasks.length > DEFAULT_PAGE_SIZE && (
												<div className="border-t border-line-1 px-2 py-1.5">
													<PaginationBar
														compact
														page={archivedPage}
														pageSize={DEFAULT_PAGE_SIZE}
														total={filteredArchivedTasks.length}
														onPageChange={setArchivedPage}
													/>
												</div>
											)}
									</motion.div>
								)}
							</AnimatePresence>
						</div>
					</div>

					<div className="flex shrink-0 flex-col gap-1 border-t border-line-1 p-2">
						<Button
							asChild
							variant="ghost"
							className="h-10 w-full justify-start gap-2 overflow-hidden rounded-md px-3 text-sm text-ink-700 hover:bg-ink-900/5 hover:text-ink-900"
							tooltip={expanded ? undefined : '历史记录'}
						>
							<Link to="/history">
								<span className="flex size-8 shrink-0 items-center justify-center rounded-lg">
									<History className="size-4" />
								</span>
								<span
									className={`overflow-hidden transition-[width,opacity] duration-200 ${
										expanded ? 'w-auto opacity-100' : 'w-0 opacity-0'
									}`}
								>
									历史记录
								</span>
							</Link>
						</Button>
						<Button
							asChild
							variant="ghost"
							className="h-10 w-full justify-start gap-2 overflow-hidden rounded-md px-3 text-sm text-ink-700 hover:bg-ink-900/5 hover:text-ink-900"
							tooltip={expanded ? undefined : '自进化审查台'}
						>
							<Link to="/evolution">
								<span className="flex size-8 shrink-0 items-center justify-center rounded-lg">
									<FlaskConical className="size-4" />
								</span>
								<span
									className={`overflow-hidden transition-[width,opacity] duration-200 ${
										expanded ? 'w-auto opacity-100' : 'w-0 opacity-0'
									}`}
								>
									自进化审查台
								</span>
							</Link>
						</Button>
						<Button
							asChild
							variant="ghost"
							className="h-10 w-full justify-start gap-2 overflow-hidden rounded-md px-3 text-sm text-ink-700 hover:bg-ink-900/5 hover:text-ink-900"
							tooltip={expanded ? undefined : 'Skill 库'}
						>
							<Link to="/skills">
								<span className="flex size-8 shrink-0 items-center justify-center rounded-lg">
									<BookOpen className="size-4" />
								</span>
								<span
									className={`overflow-hidden transition-[width,opacity] duration-200 ${
										expanded ? 'w-auto opacity-100' : 'w-0 opacity-0'
									}`}
								>
									Skill 库
								</span>
							</Link>
						</Button>
						<Button
							asChild
							className="ml-1 h-10 w-[calc(100%-0.25rem)] justify-start gap-2 overflow-hidden rounded-md bg-ink-900 px-2 text-sm text-white hover:bg-ink-700"
							tooltip={expanded ? undefined : '新建研判任务'}
						>
							<Link to="/assessment/new">
								<span className="flex size-8 shrink-0 items-center justify-center rounded-lg">
									<Plus className="size-4" />
								</span>
								<span
									className={`overflow-hidden transition-[width,opacity] duration-200 ${
										expanded ? 'w-auto opacity-100' : 'w-0 opacity-0'
									}`}
								>
									新建研判任务
								</span>
							</Link>
						</Button>
					</div>
			</aside>

			{/* —— 右侧内容区：顶部工具条（含侧栏收缩按钮）+ Outlet 渲染子路由 —— */}
			<section className="flex h-full min-w-0 flex-1 flex-col overflow-hidden">
				<div className="flex h-14 shrink-0 items-center gap-2 border-b border-line-1 bg-panel-0 px-4">
					<Button
						type="button"
						variant="ghost"
						size="icon"
						onClick={toggleSidebar}
						className="shrink-0 text-ink-500 hover:bg-ink-900/5 hover:text-ink-900"
						aria-label={expanded ? '收起侧栏' : '展开侧栏'}
						aria-expanded={expanded}
						tooltip={expanded ? '收起侧栏' : '展开侧栏'}
					>
						{expanded ? (
							<PanelLeftClose className="size-4" aria-hidden="true" />
						) : (
							<PanelLeftOpen className="size-4" aria-hidden="true" />
						)}
					</Button>
					<div className="min-w-0 flex-1 truncate text-sm font-medium text-ink-700">
						{pageTitle}
					</div>
					<Button
						type="button"
						variant="ghost"
						size="icon"
						onClick={logout}
						className="shrink-0 text-ink-500 hover:bg-ink-900/5 hover:text-ink-900"
						aria-label="退出登录"
						tooltip="退出登录"
					>
						<LogOut className="size-4" aria-hidden="true" />
					</Button>
				</div>
				<AnimatePresence mode="wait" initial={false}>
					<motion.div
						key={location.pathname}
						initial={{ opacity: 0, y: 12 }}
						animate={{ opacity: 1, y: 0 }}
						exit={{ opacity: 0, y: -12 }}
						transition={{ duration: 0.2, ease: 'easeOut' }}
						className="min-h-0 flex-1 overflow-y-auto"
					>
						<Outlet />
					</motion.div>
				</AnimatePresence>
			</section>

			<DeleteDialog
				open={taskToArchive !== null}
				onOpenChange={(open) => {
					if (!open) setTaskToArchive(null);
				}}
				title="归档研判任务"
				description={
					taskToArchive
						? `归档后，"${taskToArchive.company_name}"将从任务工作台隐藏；风险、结论、审计和报告仍会保留。`
						: undefined
				}
				cancelLabel="取消"
				confirmLabel="确认归档"
				onConfirm={confirmArchive}
			/>
		</main>
	);
}
