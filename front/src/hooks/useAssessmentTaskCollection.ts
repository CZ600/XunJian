import { useCallback, useEffect, useMemo, useState } from 'react';

import { assessmentTasksApi } from '@/api';
import type {
	AssessmentTaskSummary,
	CreateAssessmentTaskRequest,
} from '@/types/assessment';

function toError(error: unknown): Error {
	return error instanceof Error ? error : new Error(String(error));
}

/**
 * Provider 内部使用的单类任务集合状态；调用页面应通过共享 Context 读取。
 * 所有数据均来自 XunJianAgent。
 */
export function useAssessmentTaskCollection({
	archived = false,
}: {
	archived?: boolean;
} = {}) {
	const [tasks, setTasks] = useState<AssessmentTaskSummary[]>([]);
	const [total, setTotal] = useState(0);
	const [loading, setLoading] = useState(true);
	const [creating, setCreating] = useState(false);
	const [archivingTaskId, setArchivingTaskId] = useState<string | null>(null);
	const [error, setError] = useState<Error | null>(null);

	const refetch = useCallback(async () => {
		setLoading(true);
		setError(null);
		try {
			const response = await assessmentTasksApi.list({ archived });
			if (
				archived &&
				response.items.some((task) => task.archived_at === null)
			) {
				throw new Error(
					'后端服务尚未加载归档任务查询，请重启后端后刷新页面。',
				);
			}
			setTasks(response.items);
			setTotal(response.total);
		} catch (caught) {
			setError(toError(caught));
		} finally {
			setLoading(false);
		}
	}, [archived]);

	useEffect(() => {
		void refetch();
	}, [refetch]);

	const create = useCallback(
		async (body: CreateAssessmentTaskRequest) => {
			setCreating(true);
			setError(null);
			try {
				const created = await assessmentTasksApi.create(body);
				await refetch();
				return created;
			} catch (caught) {
				const nextError = toError(caught);
				setError(nextError);
				throw nextError;
			} finally {
				setCreating(false);
			}
		},
		[refetch],
	);

	const archive = useCallback(
		async (taskId: string) => {
			setArchivingTaskId(taskId);
			setError(null);
			try {
				const archived = await assessmentTasksApi.archive(taskId);
				await refetch();
				return archived;
			} catch (caught) {
				const nextError = toError(caught);
				setError(nextError);
				throw nextError;
			} finally {
				setArchivingTaskId(null);
			}
		},
		[refetch],
	);

	return useMemo(
		() => ({
			tasks,
			total,
			loading,
			creating,
			archivingTaskId,
			error,
			refetch,
			create,
			archive,
		}),
		[
			archive,
			archivingTaskId,
			create,
			creating,
			error,
			loading,
			refetch,
			tasks,
			total,
		],
	);
}

export type AssessmentTaskCollection = ReturnType<
	typeof useAssessmentTaskCollection
>;
