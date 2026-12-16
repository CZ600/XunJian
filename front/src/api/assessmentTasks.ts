import { client } from './client';
import type {
	AssessmentTaskEvent,
	AssessmentTaskListResponse,
	AssessmentTaskResponse,
	AssessmentTaskStatusResponse,
	CreateAssessmentTaskRequest,
	InterruptAssessmentTaskRequest,
	TaskRunResponse,
} from '@/types/assessment';

const TASKS_PATH = '/api/assessment-tasks';

function taskPath(taskId: string, suffix = ''): string {
	return `${TASKS_PATH}/${encodeURIComponent(taskId)}${suffix}`;
}

function reportFilename(response: Response): string {
	const disposition = response.headers.get('Content-Disposition') ?? '';
	const utf8Match = disposition.match(/filename\*=UTF-8''([^;]+)/i);
	if (utf8Match?.[1]) {
		try {
			return decodeURIComponent(utf8Match[1]);
		} catch {
			// 非法编码时继续尝试普通 filename。
		}
	}
	const plainMatch = disposition.match(/filename="?([^";]+)"?/i);
	return plainMatch?.[1] ?? '监管问询前瞻研判报告.html';
}

function isAssessmentTaskEvent(value: unknown): value is AssessmentTaskEvent {
	if (!value || typeof value !== 'object') return false;
	const event = value as Record<string, unknown>;
	return (
		typeof event.event_id === 'string' &&
		typeof event.task_id === 'string' &&
		typeof event.run_id === 'string' &&
		typeof event.sequence === 'number' &&
		typeof event.timestamp === 'string' &&
		typeof event.type === 'string' &&
		typeof event.data === 'object' &&
		event.data !== null &&
		!Array.isArray(event.data)
	);
}

function parseEventFrame(frame: string): AssessmentTaskEvent | null {
	const data = frame
		.split(/\r?\n/)
		.filter((line) => line.startsWith('data:'))
		.map((line) => line.slice(5).trimStart())
		.join('\n');
	if (!data) return null;

	const parsed: unknown = JSON.parse(data);
	if (!isAssessmentTaskEvent(parsed)) {
		throw new Error('服务端返回了无法识别的任务事件');
	}
	return parsed;
}

export interface AssessmentEventStreamOptions {
	signal?: AbortSignal;
	lastEventId?: string | null;
	onOpen?: () => void;
}

export interface AssessmentTaskListOptions {
	archived?: boolean;
}

export const assessmentTasksApi = {
	list: ({ archived = false }: AssessmentTaskListOptions = {}) =>
		client.get<AssessmentTaskListResponse>(
			archived ? `${TASKS_PATH}?archived=true` : TASKS_PATH,
		),

	create: (body: CreateAssessmentTaskRequest) =>
		client.post<AssessmentTaskResponse>(TASKS_PATH, body),

	get: (taskId: string) => client.get<AssessmentTaskResponse>(taskPath(taskId)),

	loadReport: async (taskId: string): Promise<Blob> => {
		const response = await client.stream(taskPath(taskId, '/report'), {
			method: 'GET',
			headers: { Accept: 'text/html' },
		});
		return response.blob();
	},

	archive: (taskId: string) =>
		client.post<AssessmentTaskResponse>(taskPath(taskId, '/archive')),

	getStatus: (taskId: string) =>
		client.get<AssessmentTaskStatusResponse>(taskPath(taskId, '/status')),

	run: (taskId: string) => client.post<TaskRunResponse>(taskPath(taskId, '/run')),

	retry: (taskId: string) => client.post<TaskRunResponse>(taskPath(taskId, '/retry')),

	interrupt: (taskId: string, body: InterruptAssessmentTaskRequest) =>
		client.post<TaskRunResponse>(taskPath(taskId, '/interrupt'), body),

	downloadReport: async (
		taskId: string,
	): Promise<{ blob: Blob; filename: string }> => {
		const response = await client.stream(taskPath(taskId, '/report/download'), {
			method: 'GET',
			headers: { Accept: 'text/html' },
		});
		return {
			blob: await response.blob(),
			filename: reportFilename(response),
		};
	},

	/**
	 * 使用 fetch 读取任务 SSE，以便断线重连时显式发送 Last-Event-ID。
	 */
	streamEvents: async function* (
		taskId: string,
		options: AssessmentEventStreamOptions = {},
	): AsyncGenerator<AssessmentTaskEvent> {
		const headers = new Headers({ Accept: 'text/event-stream' });
		if (options.lastEventId) {
			headers.set('Last-Event-ID', options.lastEventId);
		}
		const response = await client.stream(taskPath(taskId, '/events'), {
			method: 'GET',
			headers,
			signal: options.signal,
			silent: true,
		});
		if (!response.body) {
			throw new Error('浏览器无法读取任务事件流');
		}
		options.onOpen?.();

		const reader = response.body.getReader();
		const decoder = new TextDecoder();
		let buffer = '';

		try {
			while (true) {
				const { done, value } = await reader.read();
				buffer += decoder.decode(value, { stream: !done });

				const frames = buffer.split(/\r?\n\r?\n/);
				buffer = frames.pop() ?? '';
				for (const frame of frames) {
					const event = parseEventFrame(frame);
					if (event) yield event;
				}
				if (done) {
					const event = parseEventFrame(buffer);
					if (event) yield event;
					return;
				}
			}
		} finally {
			reader.releaseLock();
		}
	},
};
