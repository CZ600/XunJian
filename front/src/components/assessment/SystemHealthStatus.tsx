import { Activity, CircleAlert, CircleCheck, CircleDashed } from 'lucide-react';
import { useCallback, useEffect, useState } from 'react';

export type HealthState = 'checking' | 'configured' | 'healthy' | 'offline' | 'unknown';

interface SystemHealthStatusProps {
	backendState: HealthState;
}

const MODEL_HEALTH_ENDPOINT =
	import.meta.env.VITE_MODEL_HEALTH_ENDPOINT?.trim() || '/api/health';

function stateLabel(state: HealthState): string {
	if (state === 'configured') return '已配置';
	if (state === 'healthy') return '健康';
	if (state === 'offline') return '异常';
	if (state === 'unknown') return '未配置';
	return '检测中';
}

function stateClass(state: HealthState): string {
	if (state === 'configured' || state === 'healthy') return 'text-verdict-pass';
	if (state === 'offline') return 'text-verdict-warn';
	return 'text-ink-500';
}

function StateIcon({ state }: { state: HealthState }) {
	if (state === 'configured' || state === 'healthy') {
		return <CircleCheck className="size-4" aria-hidden="true" />;
	}
	if (state === 'offline') return <CircleAlert className="size-4" aria-hidden="true" />;
	return <CircleDashed className="size-4" aria-hidden="true" />;
}

function readModelState(payload: unknown): HealthState {
	if (!payload || typeof payload !== 'object') return 'healthy';
	const value = payload as Record<string, unknown>;
	if (typeof value.model_configured === 'boolean') {
		return value.model_configured ? 'configured' : 'unknown';
	}
	if (value.is_healthy === false || value.healthy === false || value.ok === false) return 'offline';
	if (value.is_healthy === true || value.healthy === true || value.ok === true) return 'healthy';
	if (typeof value.status === 'string') {
		const normalized = value.status.toLowerCase();
		if (['ok', 'healthy', 'ready', 'up'].includes(normalized)) return 'healthy';
		if (['error', 'unhealthy', 'down', 'not_ready'].includes(normalized)) return 'offline';
	}
	return 'healthy';
}

async function probeModelHealth(signal: AbortSignal): Promise<HealthState> {
	try {
		const response = await fetch(MODEL_HEALTH_ENDPOINT, {
			signal,
			headers: { Accept: 'application/json' },
		});
		if (response.status === 404 || response.status === 405) return 'unknown';
		if (!response.ok) return 'offline';
		const payload: unknown = await response.json().catch(() => null);
		return readModelState(payload);
	} catch (error) {
		if (error instanceof DOMException && error.name === 'AbortError') return 'checking';
		return 'offline';
	}
}

export function SystemHealthStatus({ backendState }: SystemHealthStatusProps) {
	const [modelState, setModelState] = useState<HealthState>('checking');

	const refreshModelState = useCallback(() => {
		const controller = new AbortController();
		void probeModelHealth(controller.signal).then(setModelState);
		return () => controller.abort();
	}, []);

	useEffect(() => {
		const cleanup = refreshModelState();
		const intervalId = window.setInterval(refreshModelState, 30_000);
		return () => {
			cleanup();
			window.clearInterval(intervalId);
		};
	}, [refreshModelState]);

	return (
		<section className="mc-stadium flex h-full min-h-32 flex-col justify-center px-5 py-5">
			<div className="mb-4 flex items-center gap-2">
				<Activity className="size-4 text-ink-500" aria-hidden="true" />
				<h2 className="text-sm font-semibold text-ink-900">系统状态</h2>
			</div>
			<div className="space-y-3 text-sm">
				<div className="flex items-center justify-between gap-4">
					<span className="text-ink-700">后端服务</span>
					<span className={`flex w-24 items-center gap-1.5 font-medium ${stateClass(backendState)}`}>
						<StateIcon state={backendState} />
						{stateLabel(backendState)}
					</span>
				</div>
				<div className="flex items-center justify-between gap-4">
					<span className="text-ink-700">模型 API</span>
					<span className={`flex w-24 items-center gap-1.5 font-medium ${stateClass(modelState)}`}>
						<StateIcon state={modelState} />
						{stateLabel(modelState)}
					</span>
				</div>
			</div>
		</section>
	);
}
