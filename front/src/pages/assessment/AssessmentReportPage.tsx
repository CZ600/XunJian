import {
	ArrowLeft,
	Download,
	FileText,
	RefreshCw,
	TriangleAlert,
} from 'lucide-react';
import { useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import { toast } from 'sonner';

import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert';
import { Button } from '@/components/ui/button';
import {
	Card,
	CardContent,
	CardTitle,
} from '@/components/ui/card';
import { Skeleton } from '@/components/ui/skeleton';
import { useAssessmentReport } from '@/hooks/useAssessmentReport';
import { formatApiErrorForAlert } from '@/lib/api-error';

export function AssessmentReportPage() {
	const { taskId: routeTaskId } = useParams<{ taskId: string }>();
	const taskId = routeTaskId ? decodeURIComponent(routeTaskId) : null;
	const { task, reportUrl, loading, downloading, error, refetch, download } =
		useAssessmentReport(taskId);
	const [reportKey, setReportKey] = useState(0);

	const refreshReport = async () => {
		await refetch();
		setReportKey((current) => current + 1);
	};

	const downloadReport = async () => {
		try {
			await download();
			toast.success('研判报告已开始下载');
		} catch {
			// Hook 已保存结构化错误，页面负责展示。
		}
	};

	return (
		<div className="mx-auto flex h-full min-h-0 w-full max-w-[1440px] flex-col overflow-hidden px-4 sm:px-6 lg:px-8">
				<div className="-mx-4 mb-3 flex h-12 shrink-0 flex-wrap items-center justify-between gap-3 border-b border-line-1 bg-white px-4 sm:-mx-6 sm:px-6 lg:-mx-8 lg:px-8">
					<Button asChild variant="ghost" size="sm" className="-ml-2 text-ink-500">
						<Link
							to={
								taskId
									? `/assessment/${encodeURIComponent(taskId)}`
									: '/assessment'
							}
						>
							<ArrowLeft />
							返回任务详情
						</Link>
					</Button>
					<div className="flex items-center gap-2">
						<Button
							variant="outline"
							size="sm"
							onClick={() => void refreshReport()}
							disabled={loading}
						>
							<RefreshCw className={loading ? 'animate-spin' : ''} />
							重新读取
						</Button>
						<Button
							size="sm"
							onClick={() => void downloadReport()}
							disabled={!task?.report_available || downloading}
						>
							<Download />
							{downloading ? '正在下载…' : '下载 HTML'}
						</Button>
					</div>
				</div>

				{/* 报告正文自带公司封面（公司名/代码/报告期），页面不再重复展示任务概要框 */}

				{error !== null && (
					<Alert variant="destructive" className="mb-5 bg-white">
						<TriangleAlert />
						<AlertTitle>无法读取研判报告</AlertTitle>
						<AlertDescription>{formatApiErrorForAlert(error)}</AlertDescription>
					</Alert>
				)}

			{loading ? (
				<Card className="mc-stadium">
					<CardContent className="space-y-4 p-8">
							<Skeleton className="h-9 w-2/3" />
							<Skeleton className="h-5 w-full" />
							<Skeleton className="h-5 w-5/6" />
							<Skeleton className="h-40 w-full" />
						</CardContent>
					</Card>
				) : task?.report_available && reportUrl ? (
					<iframe
						key={reportKey}
						title={`${task.company_name}监管问询前瞻研判报告`}
						src={reportUrl}
						sandbox=""
						className="min-h-0 w-full flex-1 border-0 bg-white"
					/>
			) : (
				<Card className="mc-stadium">
					<CardContent className="flex min-h-72 flex-col items-center justify-center text-center">
							<FileText className="mb-4 size-10 text-ink-500/40" />
							<CardTitle className="font-display">报告暂不可用</CardTitle>
							<p className="mt-2 max-w-md text-sm leading-6 text-ink-500">
								请确认任务已经完成报告生成，或稍后重新读取。
							</p>
						</CardContent>
					</Card>
				)}
		</div>
		);
}
