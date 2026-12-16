import { client } from './client';

export interface LoginResponse {
	token: string;
	token_type: string;
	username: string;
	expires_at: string;
}

export interface AuthenticatedUser {
	username: string;
	created_at: string;
	updated_at: string;
}

export interface ChangePasswordRequest {
	old_password: string;
	new_password: string;
}

/** 登录控制接口；login 之外都需要请求头携带 Bearer 令牌。 */
export const authApi = {
	login: (body: { username: string; password: string }) =>
		client.post<LoginResponse>('/api/auth/login', body, undefined, {
			silent: true,
		}),
	logout: () => client.post<void>('/api/auth/logout'),
	me: () => client.get<AuthenticatedUser>('/api/auth/me'),
	listUsers: () =>
		client.get<{ items: AuthenticatedUser[]; total: number }>('/api/auth/users'),
	changePassword: (body: ChangePasswordRequest) =>
		client.put<AuthenticatedUser>('/api/auth/me/password', body),
};
