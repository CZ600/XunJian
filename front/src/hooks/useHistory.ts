import { useCallback, useEffect, useRef, useState } from 'react';

import { historyApi } from '@/api/history';
import type {
	ConversationEvent,
	LlmMetricsResponse,
	RunRetriesResponse,
} from '@/types/history';

function toError(error: unknown): Error {
	return error instanceof Error ? error : new Error(String(error));
}

/** 单页条数，与后端 DEFAULT_PAGE_SIZE 对齐。 */
const PAGE_SIZE = 50;

/**
 * 分页加载任务对话明细，支持累积追加（"加载更多"）。
 *
 * 仅当 ``enabled`` 为 true 时才发起请求——供"点击查看"懒加载。
 */
export function useConversation(taskId: string | null, enabled = false) {
	const [events, setEvents] = useState<ConversationEvent[]>([]);
	const [total, setTotal] = useState(0);
	const [loading, setLoading] = useState(false);
	const [error, setError] = useState<Error | null>(null);
	// 累积 offset，用 ref 避免闭包陈旧。
	const offsetRef = useRef(0);
	const [hasMore, setHasMore] = useState(false);

	const loadMore = useCallback(async () => {
		if (!taskId || loading || !hasMore) return;
		setLoading(true);
		setError(null);
		try {
			const page = await historyApi.getConversation(taskId, {
				offset: offsetRef.current,
				limit: PAGE_SIZE,
			});
			setEvents((prev) => [...prev, ...page.events]);
			offsetRef.current += page.events.length;
			setTotal(page.total);
			setHasMore(page.has_more);
		} catch (caught) {
			setError(toError(caught));
		} finally {
			setLoading(false);
		}
	}, [taskId, loading, hasMore]);

	/** 重置并重新加载（切换 kind 过滤时调用）。 */
	const reload = useCallback(
		async (kind?: string) => {
			if (!taskId) return;
			setLoading(true);
			setError(null);
			offsetRef.current = 0;
			try {
				const page = await historyApi.getConversation(taskId, {
					offset: 0,
					limit: PAGE_SIZE,
					kind,
				});
				setEvents(page.events);
				offsetRef.current = page.events.length;
				setTotal(page.total);
				setHasMore(page.has_more);
			} catch (caught) {
				setError(toError(caught));
			} finally {
				setLoading(false);
			}
		},
		[taskId],
	);

	useEffect(() => {
		if (!enabled || !taskId) return;
		void reload();
		// 切换 task 时重置，不依赖 reload 闭包。
	}, [enabled, taskId]);

	return { events, total, loading, error, hasMore, loadMore, reload };
}

/** 仅 enabled 时加载任务 LLM 指标。 */
export function useTaskMetrics(taskId: string | null, enabled = false) {
	const [data, setData] = useState<LlmMetricsResponse | null>(null);
	const [loading, setLoading] = useState(false);
	const [error, setError] = useState<Error | null>(null);

	const fetch = useCallback(async () => {
		if (!taskId) return;
		setLoading(true);
		setError(null);
		try {
			setData(await historyApi.getMetrics(taskId));
		} catch (caught) {
			setError(toError(caught));
		} finally {
			setLoading(false);
		}
	}, [taskId]);

	useEffect(() => {
		if (!enabled || !taskId) return;
		void fetch();
	}, [enabled, taskId, fetch]);

	return { data, loading, error };
}

/** 仅 enabled 时加载任务重试/错误记录。 */
export function useTaskRetries(taskId: string | null, enabled = false) {
	const [data, setData] = useState<RunRetriesResponse | null>(null);
	const [loading, setLoading] = useState(false);
	const [error, setError] = useState<Error | null>(null);

	const fetch = useCallback(async () => {
		if (!taskId) return;
		setLoading(true);
		setError(null);
		try {
			setData(await historyApi.getRetries(taskId));
		} catch (caught) {
			setError(toError(caught));
		} finally {
			setLoading(false);
		}
	}, [taskId]);

	useEffect(() => {
		if (!enabled || !taskId) return;
		void fetch();
	}, [enabled, taskId, fetch]);

	return { data, loading, error };
}
