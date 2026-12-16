import { toast } from 'sonner';

const REQUEST_TIMEOUT_MS = 15_000;

export const getBaseUrl = () => {
	const environmentUrl = import.meta.env.VITE_API_BASE_URL?.trim();
	return environmentUrl || window.location.origin;
};
export const getUserId = () => localStorage.getItem('username') ?? '';

/** 登录令牌的本地存储键；令牌过期或未登录时为空。 */
const AUTH_TOKEN_KEY = 'xunjian-auth-token';
/** 登录接口路径；它的 401 表示口令错误，不应触发全局跳转。 */
const LOGIN_PATH = '/api/auth/login';

export const getAuthToken = () => localStorage.getItem(AUTH_TOKEN_KEY) ?? '';
export const setAuthToken = (token: string) =>
	localStorage.setItem(AUTH_TOKEN_KEY, token);
export const clearAuthToken = () => localStorage.removeItem(AUTH_TOKEN_KEY);

/** 会话令牌失效时清理本地登录态并回到登录页。 */
function handleSessionExpired(path: string) {
	if (path === LOGIN_PATH) return;
	if (!getAuthToken()) return;
	clearAuthToken();
	window.location.assign('/login');
}

/**
 * Structured error thrown for non-2xx HTTP responses.
 * `message` contains the human-readable detail extracted from the backend.
 */
export class ApiError extends Error {
	readonly status: number;
	readonly detail: string;

	constructor(status: number, detail: string) {
		super(detail);
		this.name = 'ApiError';
		this.status = status;
		this.detail = detail;
	}
}

interface RequestOptions {
	method?: string;
	body?: unknown;
	params?: Record<string, string>;
	headers?: HeadersInit;
	/** When true, suppresses the automatic error toast. Useful when the caller shows its own inline error UI. */
	silent?: boolean;
}

function buildHeaders(hasBody: boolean, initial?: HeadersInit): Headers {
	const headers = new Headers(initial);
	headers.set('X-User-ID', getUserId());
	const token = getAuthToken();
	if (token) {
		headers.set('Authorization', `Bearer ${token}`);
	}
	if (hasBody && !headers.has('Content-Type')) {
		headers.set('Content-Type', 'application/json');
	}
	return headers;
}

/** Parse the response body and extract the `detail` field if the backend returned JSON. */
async function extractErrorDetail(res: Response): Promise<string> {
	const text = await res.text();
	try {
		const json = JSON.parse(text) as { detail?: unknown };
		if (typeof json.detail === 'string') return json.detail;
		if (json.detail !== undefined) return JSON.stringify(json.detail);
	} catch {
		// not JSON – fall through
	}
	return text || res.statusText;
}

async function request<T>(path: string, options: RequestOptions = {}): Promise<T> {
	const { method = 'GET', body, params, headers, silent = false } = options;
	const url = new URL(path, getBaseUrl());
	if (params) {
		Object.entries(params).forEach(([k, v]) => url.searchParams.set(k, v));
	}

	const controller = new AbortController();
	const timeoutId = window.setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
	let res: Response;
	try {
		res = await fetch(url.toString(), {
			method,
			headers: buildHeaders(body !== undefined, headers),
			body: body ? JSON.stringify(body) : undefined,
			signal: controller.signal,
		});
	} catch (error) {
		if (error instanceof DOMException && error.name === 'AbortError') {
			const timeoutError = new ApiError(
				408,
				'请求超时，后端服务可能无响应，请稍后重试',
			);
			if (!silent) toast.error(timeoutError.detail);
			throw timeoutError;
		}
		throw error;
	} finally {
		window.clearTimeout(timeoutId);
	}

	if (!res.ok) {
		if (res.status === 401) handleSessionExpired(path);
		const detail = await extractErrorDetail(res);
		const error = new ApiError(res.status, detail);
		if (!silent) toast.error(detail);
		throw error;
	}

	if (res.status === 204) return undefined as T;
	return res.json() as Promise<T>;
}

async function streamRequest(
	path: string,
	options: RequestOptions & { signal?: AbortSignal } = {},
): Promise<Response> {
	const { method = 'GET', body, params, headers, signal, silent = false } = options;
	const url = new URL(path, getBaseUrl());
	if (params) {
		Object.entries(params).forEach(([k, v]) => url.searchParams.set(k, v));
	}

	const res = await fetch(url.toString(), {
		method,
		headers: buildHeaders(body !== undefined, headers),
		body: body ? JSON.stringify(body) : undefined,
		signal,
	});

	if (!res.ok) {
		if (res.status === 401) handleSessionExpired(path);
		const detail = await extractErrorDetail(res);
		const error = new ApiError(res.status, detail);
		if (!silent) toast.error(detail);
		throw error;
	}

	return res;
}

export const client = {
	get: <T>(path: string, params?: Record<string, string>) =>
		request<T>(path, { method: 'GET', params }),
	post: <T>(
		path: string,
		body?: unknown,
		params?: Record<string, string>,
		options?: { silent?: boolean },
	) => request<T>(path, { method: 'POST', body, params, silent: options?.silent }),
	put: <T>(
		path: string,
		body?: unknown,
		options?: { silent?: boolean },
	) => request<T>(path, { method: 'PUT', body, silent: options?.silent }),
	patch: <T>(
		path: string,
		body?: unknown,
		params?: Record<string, string>,
		options?: { silent?: boolean },
	) => request<T>(path, { method: 'PATCH', body, params, silent: options?.silent }),
	delete: <T = void>(path: string, params?: Record<string, string>) =>
		request<T>(path, { method: 'DELETE', params }),
	stream: (path: string, options?: RequestOptions & { signal?: AbortSignal }) =>
		streamRequest(path, options),
};
