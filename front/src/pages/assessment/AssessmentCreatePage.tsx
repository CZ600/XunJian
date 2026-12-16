import { TriangleAlert } from 'lucide-react';
import { type FormEvent, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { toast } from 'sonner';

import { assessmentTasksApi } from '@/api';
import { CompanyCodeCombobox } from '@/components/assessment/CompanyCodeCombobox';
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert';
import {
	Card,
	CardContent,
	CardHeader,
	CardTitle,
} from '@/components/ui/card';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { useAssessmentTasks } from '@/hooks/useAssessmentTasks';
import { formatApiErrorForAlert } from '@/lib/api-error';

export function AssessmentCreatePage() {
	const navigate = useNavigate();
	const { create, creating } = useAssessmentTasks();
	const [companyCode, setCompanyCode] = useState('');
	const [companyName, setCompanyName] = useState('');
	const [benchmarkYear, setBenchmarkYear] = useState('');
	const [error, setError] = useState<Error | null>(null);

	const handleSubmit = async (event: FormEvent<HTMLFormElement>) => {
		event.preventDefault();
		setError(null);
		if (!companyCode.trim() || !companyName.trim()) {
			setError(new Error('请填写公司代码和公司名称。'));
			return;
		}
		const parsedYear = benchmarkYear.trim() ? Number(benchmarkYear.trim()) : null;
		if (parsedYear !== null && (!Number.isInteger(parsedYear) || parsedYear < 2000 || parsedYear > 2100)) {
			setError(new Error('基准披露年需为 2000-2100 之间的整数。'));
			return;
		}

		try {
			const created = await create({
				company_code: companyCode.trim(),
				company_name: companyName.trim(),
				risk_hypotheses: [],
				benchmark_year: parsedYear,
			});
			try {
				await assessmentTasksApi.run(created.task_id);
				toast.success('研判任务已创建并开始运行');
			} catch (caught) {
				toast.error(
					`任务已创建，但未能自动开始研判：${formatApiErrorForAlert(
						caught instanceof Error ? caught : new Error(String(caught)),
					)}`,
				);
			}
			navigate(`/assessment/${encodeURIComponent(created.task_id)}`, {
				state: { initialTab: 'runtime' },
			});
		} catch (caught) {
			setError(caught instanceof Error ? caught : new Error(String(caught)));
		}
	};

	return (
		<div className="mx-auto flex min-h-full w-full max-w-5xl items-center px-5 py-5 sm:px-8 lg:px-10 lg:py-6">
				<form onSubmit={handleSubmit} className="w-full space-y-5">
					{error && (
						<Alert variant="destructive" className="bg-white">
							<TriangleAlert />
							<AlertTitle>无法创建任务</AlertTitle>
							<AlertDescription>{formatApiErrorForAlert(error)}</AlertDescription>
						</Alert>
					)}

					<Card className="mc-create-task-form">
						<CardHeader className="px-6">
							<CardTitle className="font-display text-lg">公司信息</CardTitle>
						</CardHeader>
						<CardContent className="grid gap-6 px-6 pb-2 sm:grid-cols-2">
							<div className="space-y-2.5">
								<Label htmlFor="company-code">公司代码</Label>
								<CompanyCodeCombobox
									value={companyCode}
									onChange={setCompanyCode}
									onSelectCompany={(company) => setCompanyName(company.name)}
								/>
							</div>
							<div className="space-y-2.5">
								<Label htmlFor="company-name">公司名称</Label>
								<Input
									id="company-name"
									value={companyName}
									onChange={(event) => setCompanyName(event.target.value)}
									placeholder="请输入上市公司全称"
									maxLength={256}
									required
									className="mc-create-task-control h-14"
								/>
							</div>
							<div className="space-y-2.5">
								<Label htmlFor="benchmark-year">基准披露年（可选）</Label>
								<Input
									id="benchmark-year"
									value={benchmarkYear}
									onChange={(event) => setBenchmarkYear(event.target.value)}
									placeholder="如 2023；缺省取该公司最新年报"
									inputMode="numeric"
									className="mc-create-task-control h-14"
								/>
							</div>
						</CardContent>
					</Card>

					<div className="flex justify-center pt-30">
						<div className="mc-create-task-button-well">
							<button
								type="submit"
								disabled={creating}
								className="mc-create-task-button"
							>
								<span>{creating ? '正在' : '创建'}</span>
								<span>{creating ? '创建…' : '任务'}</span>
							</button>
						</div>
					</div>
				</form>
		</div>
	);
}
