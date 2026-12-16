import { createContext } from 'react';

import type { AssessmentTaskCollection } from '@/hooks/useAssessmentTaskCollection';

export interface AssessmentTasksContextValue {
	active: AssessmentTaskCollection;
	archived: AssessmentTaskCollection;
}

export const AssessmentTasksContext =
	createContext<AssessmentTasksContextValue | null>(null);
