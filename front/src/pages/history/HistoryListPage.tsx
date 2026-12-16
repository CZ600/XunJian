import { History, Search } from 'lucide-react';
import { useCallback, useEffect, useMemo, useState } from 'react';
import { useNavigate } from 'react-router-dom';

import { assessmentTasksApi } from '@/api';
import { workflowPhaseLabel } from '@/components/assessment/labels';
import { Button } from '@/components/ui/button';
import { Empty, EmptyMedia, EmptyTitle } from '@/components/ui/empty';
import { Input } from '@/components/ui/input';
import { PaginationBar } from '@/components/ui/pagination-bar';
import { Skeleton } from '@/components/ui/skeleton';
import { DEFAULT_PAGE_SIZE, filterTasksByQuery, paginate } from '@/lib/assessment-list';
import type { AssessmentTaskSummary } from '@/types/assessment';

/**
 * 历史记录列表页：展示所有任务概要，点击进入详情查看对话明细。
 *
 * 懒加载：列表本身只调任务列表接口（轻量），不触碰 JSONL 明细。
 */
export function HistoryListPage() {
	const navigate = useNavigate();
	const [tasks, setTasks] = useState<AssessmentTaskSummary[]>([]);
	const [loading, setLoading] = useState(true);
	const [error, setError] = useState<Error | null>(null);
	const [query, setQuery] = useState('');
	const [page, setPage] = useState(1);

	const fetch = useCallback(async () => {
		setLoading(true);
		setError(null);
		try {
			const resp = await assessmentTasksApi.list({ archived: true });
			// 历史页展示全部（含归档），按 revision 降序近似时间序。
			const active = await assessmentTasksApi.list({ archived: false });
			setTasks([...active.items, ...resp.items]);
		} catch (caught) {
			setError(
				caught instanceof Error ? caught : new Error(String(caught)),
			);
		} finally {
			setLoading(false);
		}
	}, []);

	useEffect(() => {
		void fetch();
	}, [fetch]);

	const filteredTasks = useMemo(
		() => filterTasksByQuery(tasks, query),
		[tasks, query],
	);
	const pagedTasks = useMemo(() => {
		const maxPage = Math.max(
			1,
			Math.ceil(filteredTasks.length / DEFAULT_PAGE_SIZE),
		);
		return paginate(filteredTasks, Math.min(page, maxPage), DEFAULT_PAGE_SIZE);
	}, [filteredTasks, page]);

	const onQueryChange = (value: string) => {
		setQuery(value);
		setPage(1);
	};

	if (loading) {
		return (
			<div className="mx-auto max-w-5xl space-y-3 p-6">
				{Array.from({ length: 6 }).map((_, i) => (
					<Skeleton key={i} className="h-20 w-full" />
				))}
			</div>
		);
	}

	if (error) {
		return (
			<div className="p-6 text-sm text-verdict-risk">
				加载历史记录失败：{error.message}
			</div>
		);
	}

	return (
		<div className="mx-auto flex h-full max-w-5xl flex-col gap-4 p-6">
			<header className="flex shrink-0 items-center gap-3">
				<History className="size-6 text-ink-700" />
				<div className="min-w-0 flex-1">
					<h1 className="text-lg font-semibold text-ink-900">
						历史记录
					</h1>
					<p className="text-xs text-ink-500">
						浏览历史任务的对话明细、token 消耗与错误情况
					</p>
				</div>
				<div className="relative w-56 shrink-0">
					<Search className="absolute top-1/2 left-2.5 size-3.5 -translate-y-1/2 text-ink-500/70" />
					<Input
						value={query}
						onChange={(event) => onQueryChange(event.target.value)}
						placeholder="搜索公司名称或证券代码"
						className="h-9 border-line-1 pl-8 text-sm text-ink-900 placeholder:text-ink-500/60 focus-visible:ring-brand/25"
						aria-label="按公司名称或证券代码搜索历史任务"
					/>
				</div>
			</header>

			<div className="min-h-0 flex-1 overflow-y-auto">
				{filteredTasks.length === 0 ? (
					<Empty>
						<EmptyMedia>
							<History className="size-8 text-ink-500" />
						</EmptyMedia>
						<EmptyTitle>{query ? '没有匹配的历史任务' : '暂无历史任务'}</EmptyTitle>
					</Empty>
				) : (
					<ul className="space-y-2">
						{pagedTasks.map((task) => (
							<li key={task.task_id}>
								<button
									type="button"
									onClick={() =>
										navigate(`/history/${task.task_id}`)
									}
									className="flex w-full items-center justify-between rounded-lg bg-white px-4 py-3 text-left shadow-card transition-colors hover:bg-paper-1"
								>
									<div className="min-w-0 flex-1">
										<div className="flex items-center gap-2">
											<span className="truncate text-sm font-medium text-ink-900">
												{task.company_name}
											</span>
											<span className="shrink-0 rounded bg-paper-1 px-1.5 py-0.5 text-xs text-ink-700">
												{workflowPhaseLabel(task.workflow_phase)}
											</span>
										</div>
										<div className="mt-0.5 truncate text-xs text-ink-500">
											{task.company_code} · 修订号 {task.revision}
											{task.archived_at ? ' · 已归档' : ''}
										</div>
									</div>
									<Button
										variant="ghost"
										size="sm"
										className="shrink-0 text-ink-500"
									>
										查看
									</Button>
								</button>
							</li>
						))}
					</ul>
				)}
			</div>

			{filteredTasks.length > DEFAULT_PAGE_SIZE && (
				<div className="flex shrink-0 justify-end">
					<PaginationBar
						page={page}
						pageSize={DEFAULT_PAGE_SIZE}
						total={filteredTasks.length}
						onPageChange={setPage}
					/>
				</div>
			)}
		</div>
	);
}
