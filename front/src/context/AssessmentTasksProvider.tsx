import { type ReactNode, useCallback, useMemo } from 'react';

import { AssessmentTasksContext } from '@/context/AssessmentTasksContext';
import { useAssessmentTaskCollection } from '@/hooks/useAssessmentTaskCollection';

/**
 * 在研判工作台路由内共享任务集合，确保创建、归档和刷新对所有页面立即可见。
 */
export function AssessmentTasksProvider({ children }: { children: ReactNode }) {
	const active = useAssessmentTaskCollection();
	const archived = useAssessmentTaskCollection({ archived: true });
	const archiveTask = active.archive;
	const refetchArchived = archived.refetch;
	const archive = useCallback(
		async (taskId: string) => {
			const archivedTask = await archiveTask(taskId);
			await refetchArchived();
			return archivedTask;
		},
		[archiveTask, refetchArchived],
	);
	const sharedActive = useMemo(
		() => ({ ...active, archive }),
		[active, archive],
	);
	const value = useMemo(
		() => ({ active: sharedActive, archived }),
		[archived, sharedActive],
	);

	return (
		<AssessmentTasksContext.Provider value={value}>
			{children}
		</AssessmentTasksContext.Provider>
	);
}
