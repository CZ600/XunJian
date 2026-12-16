import { useCallback, useEffect, useState } from 'react';

import { assessmentTasksApi } from '@/api';
import type {
	AssessmentTaskResponse,
	AssessmentTaskStatusResponse,
	TaskRunResponse,
} from '@/types/assessment';

export type AssessmentTaskOperation = 'run' | 'retry' | 'interrupt';

function toError(error: unknown): Error {
	return error instanceof Error ? error : new Error(String(error));
}

/** 管理单个任务的权威详情、运行状态和变更操作。 */
export function useAssessmentTask(taskId: string | null) {
	const [task, setTask] = useState<AssessmentTaskResponse | null>(null);
	const [status, setStatus] = useState<AssessmentTaskStatusResponse | null>(null);
	const [latestRun, setLatestRun] = useState<TaskRunResponse | null>(null);
	const [loading, setLoading] = useState(Boolean(taskId));
	const [operation, setOperation] = useState<AssessmentTaskOperation | null>(null);
	const [error, setError] = useState<Error | null>(null);

	const refetch = useCallback(async () => {
		if (!taskId) {
			setTask(null);
			setStatus(null);
			setLatestRun(null);
			setLoading(false);
			return;
		}
		setLoading(true);
		setError(null);
		try {
			const [nextTask, nextStatus] = await Promise.all([
				assessmentTasksApi.get(taskId),
				assessmentTasksApi.getStatus(taskId),
			]);
			setTask(nextTask);
			setStatus(nextStatus);
			setLatestRun(nextStatus.run);
		} catch (caught) {
			setError(toError(caught));
		} finally {
			setLoading(false);
		}
	}, [taskId]);

	useEffect(() => {
		void refetch();
	}, [refetch]);

	const execute = useCallback(
		async (
			nextOperation: AssessmentTaskOperation,
			request: () => Promise<TaskRunResponse>,
		) => {
			setOperation(nextOperation);
			setError(null);
			try {
				const run = await request();
				setLatestRun(run);
				await refetch();
				return run;
			} catch (caught) {
				const nextError = toError(caught);
				setError(nextError);
				throw nextError;
			} finally {
				setOperation(null);
			}
		},
		[refetch],
	);

	const run = useCallback(() => {
		if (!taskId) return Promise.reject(new Error('未选择研判任务'));
		return execute('run', () => assessmentTasksApi.run(taskId));
	}, [execute, taskId]);

	const retry = useCallback(() => {
		if (!taskId) return Promise.reject(new Error('未选择研判任务'));
		return execute('retry', () => assessmentTasksApi.retry(taskId));
	}, [execute, taskId]);

	const interrupt = useCallback(
		(reason: string) => {
			if (!taskId) return Promise.reject(new Error('未选择研判任务'));
			return execute('interrupt', () =>
				assessmentTasksApi.interrupt(taskId, { reason }),
			);
		},
		[execute, taskId],
	);

	return {
		task,
		status,
		latestRun,
		loading,
		operation,
		error,
		refetch,
		run,
		retry,
		interrupt,
	};
}
