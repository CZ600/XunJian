import { useContext } from 'react';

import { AssessmentTasksContext } from '@/context/AssessmentTasksContext';
import type { AssessmentTaskCollection } from '@/hooks/useAssessmentTaskCollection';

/** 读取工作台共享的进行中或已归档任务集合。 */
export function useAssessmentTasks({
	archived = false,
}: {
	archived?: boolean;
} = {}): AssessmentTaskCollection {
	const context = useContext(AssessmentTasksContext);
	if (!context) {
		throw new Error(
			'useAssessmentTasks 必须在 AssessmentTasksProvider 内使用',
		);
	}
	return archived ? context.archived : context.active;
}
