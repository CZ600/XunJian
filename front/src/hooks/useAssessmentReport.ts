import { useCallback, useEffect, useRef, useState } from 'react';

import { assessmentTasksApi } from '@/api/assessmentTasks';
import type { AssessmentTaskResponse } from '@/types/assessment';

export function useAssessmentReport(taskId: string | null) {
	const [task, setTask] = useState<AssessmentTaskResponse | null>(null);
	const [loading, setLoading] = useState(Boolean(taskId));
	const [downloading, setDownloading] = useState(false);
	const [error, setError] = useState<unknown>(null);
	const [reportUrl, setReportUrl] = useState<string | null>(null);
	const reportUrlRef = useRef<string | null>(null);

	const replaceReportUrl = useCallback((nextUrl: string | null) => {
		const previousUrl = reportUrlRef.current;
		reportUrlRef.current = nextUrl;
		setReportUrl(nextUrl);
		if (previousUrl) URL.revokeObjectURL(previousUrl);
	}, []);

	const refetch = useCallback(async () => {
		if (!taskId) {
			setTask(null);
			replaceReportUrl(null);
			setLoading(false);
			return;
		}
		setLoading(true);
		setError(null);
		replaceReportUrl(null);
		try {
			const nextTask = await assessmentTasksApi.get(taskId);
			setTask(nextTask);
			if (nextTask.report_available) {
				const blob = await assessmentTasksApi.loadReport(taskId);
				replaceReportUrl(URL.createObjectURL(blob));
			}
		} catch (nextError) {
			setTask(null);
			setError(nextError);
		} finally {
			setLoading(false);
		}
	}, [replaceReportUrl, taskId]);

	useEffect(() => {
		void refetch();
	}, [refetch]);

	useEffect(
		() => () => {
			if (reportUrlRef.current) URL.revokeObjectURL(reportUrlRef.current);
		},
		[],
	);

	const download = useCallback(async () => {
		if (!taskId || !task?.report_available) return;
		setDownloading(true);
		setError(null);
		try {
			const { blob, filename } = await assessmentTasksApi.downloadReport(taskId);
			const objectUrl = URL.createObjectURL(blob);
			const anchor = document.createElement('a');
			anchor.href = objectUrl;
			anchor.download = filename;
			anchor.click();
			URL.revokeObjectURL(objectUrl);
		} catch (nextError) {
			setError(nextError);
			throw nextError;
		} finally {
			setDownloading(false);
		}
	}, [task, taskId]);

	return { task, reportUrl, loading, downloading, error, refetch, download };
}
