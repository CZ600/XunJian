import { ArrowLeft } from 'lucide-react';
import { useCallback, useEffect, useState } from 'react';
import { useNavigate, useParams } from 'react-router-dom';
import { toast } from 'sonner';

import { evolutionApi } from '@/api';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Skeleton } from '@/components/ui/skeleton';
import { Textarea } from '@/components/ui/textarea';
import type { ImprovementProposal, ProposalDetail } from '@/types/evolution';

const PROPOSAL_STATUS_LABELS: Record<string, string> = {
	draft: '草稿',
	submitted: '待审查',
	approved: '已批准',
	rejected: '已驳回',
	applied: '已执行',
};

const PROPOSAL_TYPE_LABELS: Record<string, string> = {
	data: '数据级',
	catalog: '目录级',
	semantic: '语义级',
};

const STAGE_LABELS: Record<string, string> = {
	risk_hypothesis: '风险假设',
	risk_verification: '风险验证',
	evidence_tracing: '证据溯源',
	report_generation: '报告生成',
	workflow: '全流程',
};

function formatNumber(value: unknown): string {
	if (typeof value === 'number') return String(value);
	if (typeof value === 'string' && value) return value;
	return '—';
}

/**
 * 提案详情页：证据链（模式 + 任务摘要）展示与审查操作。
 *
 * 草稿可提交审查；待审查可批准/驳回（意见必填）；已批准/已执行只读。
 */
export function ProposalDetailPage() {
	const { proposalId } = useParams<{ proposalId: string }>();
	const navigate = useNavigate();
	const [detail, setDetail] = useState<ProposalDetail | null>(null);
	const [loading, setLoading] = useState(true);
	const [error, setError] = useState<Error | null>(null);
	const [note, setNote] = useState('');
	const [acting, setActing] = useState(false);

	const load = useCallback(async () => {
		if (!proposalId) return;
		setLoading(true);
		setError(null);
		try {
			const data = await evolutionApi.getProposalDetail(Number(proposalId));
			setDetail(data);
		} catch (caught) {
			setError(
				caught instanceof Error ? caught : new Error(String(caught)),
			);
		} finally {
			setLoading(false);
		}
	}, [proposalId]);

	useEffect(() => {
		void load();
	}, [load]);

	const act = useCallback(
		async (action: 'submit' | 'approve' | 'reject') => {
			if (!detail) return;
			if (action !== 'submit' && !note.trim()) {
				toast.error('审查意见不能为空');
				return;
			}
			setActing(true);
			try {
				let updated: ImprovementProposal;
				if (action === 'submit') {
					updated = await evolutionApi.submitProposal(
						detail.proposal.proposal_id,
					);
				} else {
					updated = await evolutionApi.reviewProposal(
						detail.proposal.proposal_id,
						{ approved: action === 'approve', note: note.trim() },
					);
				}
				toast.success(
					action === 'submit'
						? '已提交审查'
						: action === 'approve'
							? '已批准'
							: '已驳回',
				);
				setNote('');
				await load();
				setDetail((current) =>
					current
						? { ...current, proposal: updated }
						: current,
				);
			} catch {
				// client 层已弹错误 toast，这里只恢复按钮状态。
			} finally {
				setActing(false);
			}
		},
		[detail, note, load],
	);

	if (loading) {
		return (
			<div className="mx-auto max-w-5xl space-y-4 p-6">
				<Skeleton className="h-8 w-48" />
				<Skeleton className="h-32 w-full" />
				<Skeleton className="h-48 w-full" />
			</div>
		);
	}

	if (error || !detail) {
		return (
			<div className="p-6 text-sm text-verdict-risk">
				加载提案失败：{error?.message ?? '未知错误'}
			</div>
		);
	}

	const { proposal, patterns, evidence_tasks: evidenceTasks } = detail;
	const status = proposal.status;
	const canSubmit = status === 'draft';
	const canReview = status === 'submitted';

	return (
		<div className="mx-auto max-w-5xl p-6">
			<button
				type="button"
				onClick={() => navigate('/evolution')}
				className="mb-4 inline-flex items-center gap-1 text-sm text-ink-500 hover:text-ink-900"
			>
				<ArrowLeft className="size-4" />
				返回审查台
			</button>

			<header className="mb-6 rounded-lg bg-white p-5 shadow-card">
				<div className="flex flex-wrap items-center gap-2">
					<h1 className="text-lg font-semibold text-ink-900">
						{String(proposal.content.title ?? `提案 #${proposal.proposal_id}`)}
					</h1>
					<Badge variant={status === 'submitted' ? 'default' : 'secondary'}>
						{PROPOSAL_STATUS_LABELS[status] ?? status}
					</Badge>
					<Badge variant="outline">
						{PROPOSAL_TYPE_LABELS[proposal.proposal_type] ??
							proposal.proposal_type}
					</Badge>
				</div>
				<dl className="mt-3 space-y-2 text-sm">
					<div>
						<dt className="inline text-ink-500">问题：</dt>
						<dd className="inline text-ink-900">
							{String(proposal.content.problem ?? '')}
						</dd>
					</div>
					<div>
						<dt className="inline text-ink-500">建议：</dt>
						<dd className="inline text-ink-900">
							{String(proposal.content.suggestion ?? '')}
						</dd>
					</div>
					<div>
						<dt className="inline text-ink-500">受影响阶段：</dt>
						<dd className="inline text-ink-900">
							{STAGE_LABELS[String(proposal.content.affected_stage ?? '')] ??
								formatNumber(proposal.content.affected_stage)}
						</dd>
					</div>
					<div>
						<dt className="inline text-ink-500">证据来源：</dt>
						<dd className="inline text-ink-900">
							{String(proposal.evidence.source_nature ?? '')} · 模式{' '}
							{String(proposal.evidence.pattern_key ?? '—')}
						</dd>
					</div>
					{proposal.review_note && (
						<div>
							<dt className="inline text-ink-500">审查意见：</dt>
							<dd className="inline text-ink-900">
								{proposal.review_note}
							</dd>
						</div>
					)}
				</dl>

				{(canSubmit || canReview) && (
					<div className="mt-4 space-y-2 border-t border-line-1 pt-4">
						{canReview && (
							<Textarea
								value={note}
								onChange={(event) => setNote(event.target.value)}
								placeholder="审查意见（批准/驳回均必填）"
								className="min-h-20"
							/>
						)}
						<div className="flex gap-2">
							{canSubmit && (
								<Button
									onClick={() => void act('submit')}
									disabled={acting}
								>
									提交审查
								</Button>
							)}
							{canReview && (
								<>
									<Button
										onClick={() => void act('approve')}
										disabled={acting}
									>
										批准
									</Button>
									<Button
										variant="outline"
										onClick={() => void act('reject')}
										disabled={acting}
									>
										驳回
									</Button>
								</>
							)}
						</div>
						{canReview && proposal.proposal_type === 'semantic' && (
							<p className="text-xs text-ink-500">
								语义级提案批准后需人工 PR + 开发 E2E 执行，
								再由 apply_proposal --mark-applied 补记。
							</p>
						)}
						{canReview && proposal.proposal_type === 'data' && (
							<p className="text-xs text-ink-500">
								数据级提案批准后由 apply_proposal 触发重算闭环。
							</p>
						)}
					</div>
				)}
			</header>

			<section className="mb-6">
				<h2 className="mb-2 text-sm font-semibold text-ink-900">
					关联经验模式
				</h2>
				{patterns.length === 0 ? (
					<p className="rounded-lg bg-white p-4 text-sm text-ink-500 shadow-card">
						未找到关联模式（可能已被重新聚合覆写）。
					</p>
				) : (
					<ul className="space-y-2">
						{patterns.map((pattern) => (
							<li
								key={`${pattern.pattern_key}-${pattern.run_kind}`}
								className="rounded-lg bg-white px-4 py-3 shadow-card"
							>
								<div className="flex items-center justify-between gap-3">
									<span className="truncate text-sm text-ink-900">
										{pattern.pattern_key}
									</span>
									<span className="shrink-0 text-sm font-semibold">
										× {pattern.occurrence_count}
									</span>
								</div>
								<div className="mt-0.5 text-xs text-ink-500">
									{pattern.run_kind} · 阶段 {pattern.stage}
								</div>
							</li>
						))}
					</ul>
				)}
			</section>

			<section>
				<h2 className="mb-2 text-sm font-semibold text-ink-900">
					证据任务（{evidenceTasks.length}）
				</h2>
				{evidenceTasks.length === 0 ? (
					<p className="rounded-lg bg-white p-4 text-sm text-ink-500 shadow-card">
						无证据任务。
					</p>
				) : (
					<div className="overflow-x-auto rounded-lg bg-white shadow-card">
						<table className="w-full text-left text-sm">
							<thead className="text-xs text-ink-500">
								<tr className="border-b border-line-1">
									<th className="px-4 py-2">任务</th>
									<th className="px-4 py-2">公司</th>
									<th className="px-4 py-2">真实结局</th>
									<th className="px-4 py-2">窗口核对</th>
									<th className="px-4 py-2">覆盖（中/漏/误）</th>
									<th className="px-4 py-2">引用覆盖</th>
								</tr>
							</thead>
							<tbody>
								{evidenceTasks.map((task) => {
									const coverage = task.coverage ?? {};
									return (
										<tr
											key={task.task_id}
											className="border-b border-line-1 last:border-b-0"
										>
											<td className="px-4 py-2 font-mono text-xs">
												{task.task_id}
											</td>
											<td className="px-4 py-2">
												{task.company_code ?? '—'}
												{task.benchmark_year
													? ` · ${task.benchmark_year}`
													: ''}
											</td>
											<td className="px-4 py-2">
												{task.actual_inquired === null
													? '未知'
													: task.actual_inquired
														? '被问询'
														: '未被问询'}
											</td>
											<td className="px-4 py-2">
												{task.window_check ?? '—'}
											</td>
											<td className="px-4 py-2">
												{formatNumber(coverage.hit)} /{' '}
												{formatNumber(coverage.miss)} /{' '}
												{formatNumber(coverage.false_alarm)}
											</td>
											<td className="px-4 py-2">
												{task.quality?.citation_coverage !==
												undefined
													? formatNumber(
															task.quality
																.citation_coverage,
														)
													: '—'}
											</td>
										</tr>
									);
								})}
							</tbody>
						</table>
					</div>
				)}
			</section>
		</div>
	);
}
