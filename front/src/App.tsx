import { lazy, Suspense, type ReactNode } from 'react';
import { createBrowserRouter, Navigate, RouterProvider } from 'react-router-dom';
import { Toaster } from 'sonner';

import { getAuthToken } from '@/api/client';
import { RouteError } from '@/components/error/RouteError';
import { AssessmentLayout } from '@/components/layout/AssessmentLayout';
import { AssessmentTasksProvider } from '@/context/AssessmentTasksProvider';

const AssessmentListPage = lazy(() =>
	import('@/pages/assessment/AssessmentListPage').then((module) => ({
		default: module.AssessmentListPage,
	})),
);
const AssessmentCreatePage = lazy(() =>
	import('@/pages/assessment/AssessmentCreatePage').then((module) => ({
		default: module.AssessmentCreatePage,
	})),
);
const AssessmentDetailPage = lazy(() =>
	import('@/pages/assessment/AssessmentDetailPage').then((module) => ({
		default: module.AssessmentDetailPage,
	})),
);
const AssessmentReportPage = lazy(() =>
	import('@/pages/assessment/AssessmentReportPage').then((module) => ({
		default: module.AssessmentReportPage,
	})),
);
const HistoryListPage = lazy(() =>
	import('@/pages/history/HistoryListPage').then((module) => ({
		default: module.HistoryListPage,
	})),
);
const HistoryDetailPage = lazy(() =>
	import('@/pages/history/HistoryDetailPage').then((module) => ({
		default: module.HistoryDetailPage,
	})),
);
const EvolutionListPage = lazy(() =>
	import('@/pages/evolution/EvolutionListPage').then((module) => ({
		default: module.EvolutionListPage,
	})),
);
const ProposalDetailPage = lazy(() =>
	import('@/pages/evolution/ProposalDetailPage').then((module) => ({
		default: module.ProposalDetailPage,
	})),
);
const SkillListPage = lazy(() =>
	import('@/pages/skills/SkillListPage').then((module) => ({
		default: module.SkillListPage,
	})),
);
const SkillDetailPage = lazy(() =>
	import('@/pages/skills/SkillDetailPage').then((module) => ({
		default: module.SkillDetailPage,
	})),
);
const LoginPage = lazy(() =>
	import('@/pages/login/LoginPage').then((module) => ({
		default: module.LoginPage,
	})),
);

function PageSuspense({ children }: { children: ReactNode }) {
	return (
		<Suspense
			fallback={
				<div className="flex h-full items-center justify-center text-sm text-ink-500">
					正在加载询鉴工作台…
				</div>
			}
		>
			{children}
		</Suspense>
	);
}

/*
 * 路由结构：/login 独立于业务布局；其余路由由 AuthGuard 保护，
 * 无本地令牌时先登录。AssessmentLayout 提供全局侧边栏 + 右侧 Outlet。
 * 所有 assessment 页面共享侧边栏，切换页面时侧边栏常驻不消失。
 * /assessment/new 必须在 /assessment/:taskId 之前，否则 "new" 会被当作 taskId。
 */
function AuthGuard({ children }: { children: ReactNode }) {
	// 令牌有效性由后端校验：过期会话的首次请求返回 401 并由 client 跳回登录页。
	if (!getAuthToken()) {
		return <Navigate to="/login" replace />;
	}
	return <>{children}</>;
}

const router = createBrowserRouter([
	{
		path: '/login',
		element: (
			<PageSuspense>
				<LoginPage />
			</PageSuspense>
		),
	},
	{
		path: '/',
		element: (
			<AuthGuard>
				<AssessmentTasksProvider>
					<AssessmentLayout />
				</AssessmentTasksProvider>
			</AuthGuard>
		),
		errorElement: <RouteError />,
		children: [
			{ index: true, element: <Navigate to="/assessment" replace /> },
			{
				path: '/assessment',
				element: (
					<PageSuspense>
						<AssessmentListPage />
					</PageSuspense>
				),
			},
			{
				path: '/assessment/new',
				element: (
					<PageSuspense>
						<AssessmentCreatePage />
					</PageSuspense>
				),
			},
			{
				path: '/assessment/:taskId',
				element: (
					<PageSuspense>
						<AssessmentDetailPage />
					</PageSuspense>
				),
			},
				{
					path: '/assessment/:taskId/report',
					element: (
						<PageSuspense>
							<AssessmentReportPage />
						</PageSuspense>
					),
				},
				{
					path: '/history',
					element: (
						<PageSuspense>
							<HistoryListPage />
						</PageSuspense>
					),
				},
				{
					path: '/history/:taskId',
					element: (
						<PageSuspense>
							<HistoryDetailPage />
						</PageSuspense>
					),
				},
				{
					path: '/evolution',
					element: (
						<PageSuspense>
							<EvolutionListPage />
						</PageSuspense>
					),
				},
				{
					path: '/evolution/proposals/:proposalId',
					element: (
						<PageSuspense>
							<ProposalDetailPage />
						</PageSuspense>
					),
				},
				{
					path: '/skills',
					element: (
						<PageSuspense>
							<SkillListPage />
						</PageSuspense>
					),
				},
				{
					path: '/skills/:skillName',
					element: (
						<PageSuspense>
							<SkillDetailPage />
						</PageSuspense>
					),
				},
				{ path: '*', element: <Navigate to="/assessment" replace /> },
		],
	},
]);

function App() {
	return (
		<>
			<RouterProvider router={router} />
			<Toaster richColors position="top-right" />
		</>
	);
}

export default App;
