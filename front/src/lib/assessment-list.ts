import type { AssessmentTaskSummary } from '@/types/assessment';

/** 一页默认展示条数。 */
export const DEFAULT_PAGE_SIZE = 10;

/** 按证券代码或公司名称进行不区分大小写的模糊匹配；空查询匹配全部。 */
export function matchesTaskQuery(
	task: AssessmentTaskSummary,
	query: string,
): boolean {
	const keyword = query.trim().toLowerCase();
	if (!keyword) return true;
	return (
		task.company_code.toLowerCase().includes(keyword) ||
		task.company_name.toLowerCase().includes(keyword)
	);
}

/** 按证券代码或公司名称过滤任务列表。 */
export function filterTasksByQuery(
	tasks: AssessmentTaskSummary[],
	query: string,
): AssessmentTaskSummary[] {
	const keyword = query.trim().toLowerCase();
	if (!keyword) return tasks;
	return tasks.filter((task) => matchesTaskQuery(task, keyword));
}

/** 按页码（从 1 开始）截取列表，页码越界时返回空数组。 */
export function paginate<T>(items: T[], page: number, pageSize: number): T[] {
	const start = (page - 1) * pageSize;
	return items.slice(start, start + pageSize);
}
