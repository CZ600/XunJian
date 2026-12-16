import { useCallback, useEffect, useRef, useState } from 'react';

import { assessmentTasksApi } from '@/api';
import {
	isTerminalAssessmentEvent,
	type AssessmentTaskEvent,
} from '@/types/assessment';

export type AssessmentEventConnectionState =
	| 'idle'
	| 'connecting'
	| 'open'
	| 'reconnecting'
	| 'closed'
	| 'error';

export interface UseAssessmentEventsOptions {
	enabled?: boolean;
	/** 任务当前是否有活跃 run（排队/运行/中断中）；由调用方按权威状态判断。 */
	active?: boolean;
	maxEvents?: number;
	onEvent?: (event: AssessmentTaskEvent) => void;
	onTaskChanged?: () => void | Promise<void>;
}

/** 任务不活跃时连续重连无新事件的放弃阈值（约 1 分钟退避总量）。 */
const IDLE_GIVE_UP_ATTEMPTS = 6;

function toError(error: unknown): Error {
	return error instanceof Error ? error : new Error(String(error));
}

function waitForRetry(delay: number, signal: AbortSignal): Promise<void> {
	return new Promise((resolve) => {
		const timer = window.setTimeout(resolve, delay);
		signal.addEventListener(
			'abort',
			() => {
				window.clearTimeout(timer);
				resolve();
			},
			{ once: true },
		);
	});
}

/**
 * 订阅任务 SSE。业务状态始终由调用方通过 onTaskChanged 重新读取 REST 详情。
 */
export function useAssessmentEvents(
	taskId: string | null,
	options: UseAssessmentEventsOptions = {},
) {
	const { enabled = true, active = true, maxEvents = 200 } = options;
	const [events, setEvents] = useState<AssessmentTaskEvent[]>([]);
	const [connectionState, setConnectionState] =
		useState<AssessmentEventConnectionState>('idle');
	const [error, setError] = useState<Error | null>(null);
	const [lastEventId, setLastEventId] = useState<string | null>(null);
	const [generation, setGeneration] = useState(0);
	const lastEventIdRef = useRef<string | null>(null);
	// 已收到终止事件的任务不再发起新连接：effect 因父级 loading 翻转反复
	// 重挂时，以越过终止事件的 Last-Event-ID 重连只会收到空流并触发无限
	// 重连风暴；手动 reconnect（重跑/重试）会重置该标记。
	const terminatedRef = useRef(false);
	// 任务活跃标志的同步镜像：放弃判定在重连循环里读取，避免闭包过期。
	const activeRef = useRef(active);
	// 历史回放一次涌入成百上千条事件时，onTaskChanged 触发的 REST 重拉
	// 需要去抖合并，避免请求风暴。
	const taskChangedTimerRef = useRef<number | null>(null);
	const callbacksRef = useRef({
		onEvent: options.onEvent,
		onTaskChanged: options.onTaskChanged,
	});

	useEffect(() => {
		callbacksRef.current = {
			onEvent: options.onEvent,
			onTaskChanged: options.onTaskChanged,
		};
	}, [options.onEvent, options.onTaskChanged]);

	useEffect(() => {
		activeRef.current = active;
	}, [active]);

	useEffect(() => {
		terminatedRef.current = false;
		setEvents([]);
		setError(null);
		setLastEventId(null);
		lastEventIdRef.current = null;
	}, [taskId]);

	const reconnect = useCallback(() => {
		// 手动重连（重新运行/重试/请求中断）视为新的事件流。
		terminatedRef.current = false;
		setGeneration((current) => current + 1);
	}, []);

	const clearEvents = useCallback(() => {
		setEvents([]);
	}, []);

	const scheduleTaskChanged = useCallback(() => {
		if (taskChangedTimerRef.current !== null) {
			window.clearTimeout(taskChangedTimerRef.current);
		}
		taskChangedTimerRef.current = window.setTimeout(() => {
			taskChangedTimerRef.current = null;
			void callbacksRef.current.onTaskChanged?.();
		}, 150);
	}, []);

	useEffect(
		() => () => {
			if (taskChangedTimerRef.current !== null) {
				window.clearTimeout(taskChangedTimerRef.current);
			}
		},
		[],
	);

	useEffect(() => {
		if (!taskId || !enabled) {
			setConnectionState('idle');
			return;
		}
		if (terminatedRef.current) {
			// 任务已终态且终止事件已送达：保持 closed，不再探测连接。
			setConnectionState('closed');
			return;
		}

		const controller = new AbortController();
		let disposed = false;

		void (async () => {
			let attempt = 0;
			while (!disposed && !controller.signal.aborted) {
				setConnectionState(attempt === 0 ? 'connecting' : 'reconnecting');
				try {
					for await (const event of assessmentTasksApi.streamEvents(taskId, {
						signal: controller.signal,
						lastEventId: lastEventIdRef.current,
						onOpen: () => {
							if (!disposed) setConnectionState('open');
						},
					})) {
						if (disposed) return;
						attempt = 0;
						lastEventIdRef.current = event.event_id;
						setLastEventId(event.event_id);
						setConnectionState('open');
						setError(null);
						setEvents((current) => {
							if (current.some((item) => item.event_id === event.event_id)) {
								return current;
							}
							return [...current, event].slice(-Math.max(1, maxEvents));
						});
						callbacksRef.current.onEvent?.(event);

						if (
							event.type.startsWith('business.') ||
							isTerminalAssessmentEvent(event)
						) {
							scheduleTaskChanged();
						}
						if (isTerminalAssessmentEvent(event)) {
							terminatedRef.current = true;
							setConnectionState('closed');
							return;
						}
					}
					if (disposed) return;
					scheduleTaskChanged();
				} catch (caught) {
					if (controller.signal.aborted || disposed) return;
					setError(toError(caught));
					setConnectionState('error');
					scheduleTaskChanged();
				}

				attempt += 1;
				if (!activeRef.current && attempt >= IDLE_GIVE_UP_ATTEMPTS) {
					// 任务无活跃 run 且多次重连都没有新事件（如服务崩溃导致
					// 事件文件缺终止事件的僵尸任务）：判定流已终结，避免
					// 永无止境的重连探测。
					terminatedRef.current = true;
					setConnectionState('closed');
					return;
				}
				const delay = Math.min(1_000 * 2 ** (attempt - 1), 10_000);
				await waitForRetry(delay, controller.signal);
			}
		})();

		return () => {
			disposed = true;
			controller.abort();
		};
	}, [enabled, generation, maxEvents, scheduleTaskChanged, taskId]);

	return {
		events,
		connectionState,
		error,
		lastEventId,
		reconnect,
		clearEvents,
	};
}
