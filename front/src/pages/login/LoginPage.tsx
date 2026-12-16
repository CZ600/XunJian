import { AlertCircle, Loader2, LogIn } from 'lucide-react';
import { useState, type FormEvent } from 'react';
import { useNavigate } from 'react-router-dom';

import { authApi } from '@/api';
import { clearAuthToken, setAuthToken } from '@/api/client';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';

/** 登录页：用用户名和密码换取会话令牌，成功后进入任务控制台。 */
export function LoginPage() {
	const navigate = useNavigate();
	const [username, setUsername] = useState('');
	const [password, setPassword] = useState('');
	const [submitting, setSubmitting] = useState(false);
	const [error, setError] = useState<string | null>(null);

	const submit = async (event: FormEvent) => {
		event.preventDefault();
		if (submitting) return;
		setError(null);
		setSubmitting(true);
		try {
			const session = await authApi.login({
				username: username.trim(),
				password,
			});
			setAuthToken(session.token);
			localStorage.setItem('username', session.username);
			navigate('/assessment', { replace: true });
		} catch {
			setError('用户名或密码错误，请重试。');
			clearAuthToken();
		} finally {
			setSubmitting(false);
		}
	};

	return (
		<main className="flex h-full min-h-screen items-center justify-center bg-panel-0 p-6">
			<div className="w-full max-w-sm rounded-2xl border border-line-1 bg-white p-8 shadow-card">
				<div className="mb-8 flex flex-col items-center gap-3">
					<img src="/logo.png" alt="询鉴" className="size-14 rounded-xl shadow-card" />
					<div className="text-center">
						<h1 className="text-lg font-semibold text-ink-900">询鉴 Agent</h1>
						<p className="mt-1 text-sm text-ink-500">
							上市公司监管问询前瞻研判工作台
						</p>
					</div>
				</div>

				<form onSubmit={submit} className="space-y-4" noValidate>
					<div className="space-y-1.5">
						<label htmlFor="login-username" className="text-sm font-medium text-ink-700">
							用户名
						</label>
						<Input
							id="login-username"
							autoComplete="username"
							autoFocus
							required
							value={username}
							onChange={(event) => setUsername(event.target.value)}
							placeholder="请输入用户名"
							disabled={submitting}
						/>
					</div>
					<div className="space-y-1.5">
						<label htmlFor="login-password" className="text-sm font-medium text-ink-700">
							密码
						</label>
						<Input
							id="login-password"
							type="password"
							autoComplete="current-password"
							required
							value={password}
							onChange={(event) => setPassword(event.target.value)}
							placeholder="请输入密码"
							disabled={submitting}
						/>
					</div>

					{error && (
						<p
							role="alert"
							className="flex items-center gap-1.5 rounded-lg bg-verdict-risk/10 px-3 py-2 text-sm text-verdict-risk"
						>
							<AlertCircle className="size-4 shrink-0" />
							{error}
						</p>
					)}

					<Button
						type="submit"
						className="w-full gap-2 bg-ink-900 text-white hover:bg-ink-700"
						disabled={submitting || !username.trim() || !password}
					>
						{submitting ? (
							<Loader2 className="size-4 animate-spin" />
						) : (
							<LogIn className="size-4" />
						)}
						{submitting ? '正在登录…' : '登录'}
					</Button>
				</form>

				<p className="mt-6 text-center text-xs leading-5 text-ink-500">
					默认账号{' '}
					<span className="font-medium text-ink-700">admin</span>，默认密码{' '}
					<span className="font-medium text-ink-700">Xunjian@2026</span>
				</p>
				<p className="mt-1 text-center text-xs leading-5 text-ink-500">
					账号由服务端初始化；忘记密码请联系管理员重置。
				</p>
			</div>
		</main>
	);
}
