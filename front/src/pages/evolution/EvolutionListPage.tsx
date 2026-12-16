import { FlaskConical, Play } from 'lucide-react';
import { useCallback, useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { toast } from 'sonner';

import { LessonListSection } from './LessonListSection';
import { evolutionApi } from '@/api';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Empty, EmptyMedia, EmptyTitle } from '@/components/ui/empty';
import { Skeleton } from '@/components/ui/skeleton';
import type {
	EvolutionOverview,
	ExperiencePattern,
	ImprovementProposal,
	PipelineRunSummary,
} from '@/types/evolution';

/** 提案状态 → 中文标签与样式。 */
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

const DIMENSION_LABELS: Record<string, string> = {
	coverage: '覆盖',
	calibration: '校准',
	quality: '质量',
};

function ProposalStatusBadge({ status }: { status: string }) {
	const label = PROPOSAL_STATUS_LABELS[status] ?? status;
	return <Badge variant={status === 'submitted' ? 'default' : 'secondary'}>{label}</Badge>;
}

/**
 * 自进化审查台列表页：概览统计 + 待审查提案 + 经验模式。
 *
 * 提案按状态分组展示（待审查优先），点击进入详情查看证据链并审查。
 */
export function EvolutionListPage() {
	const navigate = useNavigate();
	const [overview, setOverview] = useState<EvolutionOverview | null>(null);
	const [proposals, setProposals] = useState<ImprovementProposal[]>([]);
	const [patterns, setPatterns] = useState<ExperiencePattern[]>([]);
	const [lastRun, setLastRun] = useState<PipelineRunSummary | null>(null);
	const [loading, setLoading] = useState(true);
	const [error, setError] = useState<Error | null>(null);
	const [summarizing, setSummarizing] = useState(false);

	const fetch = useCallback(async () => {
		setLoading(true);
		setError(null);
		try {
			const [overviewData, proposalData, patternData, lastRunData] =
				await Promise.all([
					evolutionApi.getOverview(),
					evolutionApi.getProposals(),
					evolutionApi.getPatterns(),
					evolutionApi.getLastPipelineRun(),
				]);
			setOverview(overviewData);
			setProposals(proposalData);
			setPatterns(patternData);
			setLastRun(lastRunData);
		} catch (caught) {
			setError(
				caught instanceof Error ? caught : new Error(String(caught)),
			);
		} finally {
			setLoading(false);
		}
	}, []);

	useEffect(() => {
		void fetch();
	}, [fetch]);

	const runSummary = useCallback(async () => {
		setSummarizing(true);
		try {
			const summary = await evolutionApi.runPipeline();
			if (summary.status === 'failed') {
				toast.error(`总结失败：${summary.error ?? '未知错误'}`);
			} else {
				toast.success(
					`总结完成：live 结局 ${summary.live_recorded} 条、` +
										`模式 ${summary.patterns_total} 条、` +
										`新提案 ${summary.proposals_created} 条`,
				);
			}
			await fetch();
		} catch {
			// client 层已弹错误 toast，这里只恢复按钮状态。
		} finally {
			setSummarizing(false);
		}
	}, [fetch]);

	if (loading) {
		return (
			<div className="mx-auto max-w-5xl space-y-3 p-6">
				{Array.from({ length: 6 }).map((_, i) => (
					<Skeleton key={i} className="h-20 w-full" />
				))}
			</div>
		);
	}

	if (error) {
		return (
			<div className="p-6 text-sm text-verdict-risk">
				加载自进化数据失败：{error.message}
			</div>
		);
	}

	const statusOrder = ['submitted', 'draft', 'approved', 'applied', 'rejected'];
	const sortedProposals = [...proposals].sort(
		(a, b) =>
			statusOrder.indexOf(a.status) - statusOrder.indexOf(b.status) ||
			b.proposal_id - a.proposal_id,
	);
	const topPatterns = [...patterns]
		.sort((a, b) => b.occurrence_count - a.occurrence_count)
		.slice(0, 12);

	return (
		<div className="mx-auto max-w-5xl p-6">
			<header className="mb-6 flex items-start justify-between gap-3">
				<div className="flex items-center gap-3">
					<FlaskConical className="size-6 text-ink-700" />
					<div>
						<h1 className="text-lg font-semibold text-ink-900">
							自进化审查台
						</h1>
						<p className="text-xs text-ink-500">
							离线经验回路：结局核验 → 原因比对 → 复盘 → 经验模式 →
							改进提案（人工审查后生效）
						</p>
					</div>
				</div>
				<div className="flex shrink-0 flex-col items-end gap-1">
					<Button
						onClick={() => void runSummary()}
						disabled={summarizing}
						className="gap-1.5"
					>
						<Play className="size-4" />
						{summarizing ? '总结中…' : '立即总结'}
					</Button>
					{lastRun?.started_at ? (
						<span className="text-xs text-ink-500">
							上次：{lastRun.started_at.slice(0, 19).replace('T', ' ')}
							（{lastRun.triggered_by === 'daily' ? '每日自动' : '手动'}·
							{lastRun.status === 'completed' ? '成功' : '失败'}）
						</span>
					) : (
						<span className="text-xs text-ink-500">
							尚未运行过总结（每日自动 + 手动触发）
						</span>
					)}
				</div>
			</header>

			{overview && (
				<section className="mb-6 grid grid-cols-2 gap-3 sm:grid-cols-4">
					{overview.stats.map((stats) => (
						<div
							key={stats.run_kind}
							className="rounded-lg bg-white p-4 shadow-card"
						>
							<div className="text-xs text-ink-500">
								{stats.run_kind}
							</div>
							<div className="mt-1 text-sm text-ink-900">
								结局 {stats.task_outcomes} · 复盘{' '}
								{stats.postmortems}
							</div>
							<div className="mt-0.5 text-xs text-ink-500">
								模式 {stats.experience_patterns} · 比对{' '}
								{stats.reason_diffs}
							</div>
						</div>
					))}
					{overview.stats.length === 0 && (
						<div className="col-span-full rounded-lg bg-white p-4 text-sm text-ink-500 shadow-card">
							暂无任务结局入账：先运行回测或 live 结局采集。
						</div>
					)}
				</section>
			)}

			<LessonListSection />

			<section className="mb-6">
				<h2 className="mb-2 text-sm font-semibold text-ink-900">
					改进提案（{proposals.length}）
				</h2>
				{proposals.length === 0 ? (
					<Empty>
						<EmptyMedia>
							<FlaskConical className="size-8 text-ink-500" />
						</EmptyMedia>
						<EmptyTitle>暂无提案</EmptyTitle>
					</Empty>
				) : (
					<ul className="space-y-2">
						{sortedProposals.map((proposal) => (
							<li key={proposal.proposal_id}>
								<button
									type="button"
									onClick={() =>
										navigate(
											`/evolution/proposals/${proposal.proposal_id}`,
										)
									}
									className="flex w-full items-start justify-between gap-3 rounded-lg bg-white px-4 py-3 text-left shadow-card transition-colors hover:bg-paper-1"
								>
									<div className="min-w-0 flex-1">
										<div className="flex flex-wrap items-center gap-2">
											<span className="text-sm font-medium text-ink-900">
												{String(
													proposal.content.title ??
														`提案 #${proposal.proposal_id}`,
												)}
											</span>
											<ProposalStatusBadge
												status={proposal.status}
											/>
											<Badge variant="outline">
												{PROPOSAL_TYPE_LABELS[
													proposal.proposal_type
												] ?? proposal.proposal_type}
											</Badge>
										</div>
										<div className="mt-0.5 truncate text-xs text-ink-500">
											#{proposal.proposal_id} · 证据{' '}
											{String(
												proposal.evidence
													.occurrence_count ?? '—',
											)}{' '}
											个任务 ·{' '}
											{String(
												proposal.evidence
													.source_nature ?? '',
											)}
										</div>
									</div>
									<Button
										variant="ghost"
										size="sm"
										className="shrink-0 text-ink-500"
									>
										查看
									</Button>
								</button>
							</li>
						))}
					</ul>
				)}
			</section>

			<section>
				<h2 className="mb-2 text-sm font-semibold text-ink-900">
					经验模式（出现次数前 {topPatterns.length}）
				</h2>
				{topPatterns.length === 0 ? (
					<p className="rounded-lg bg-white p-4 text-sm text-ink-500 shadow-card">
						暂无经验模式：结局/比对/复盘入账后运行经验聚合器。
					</p>
				) : (
					<ul className="space-y-2">
						{topPatterns.map((pattern) => (
							<li
								key={`${pattern.pattern_key}-${pattern.run_kind}`}
								className="flex items-center justify-between gap-3 rounded-lg bg-white px-4 py-3 shadow-card"
							>
								<div className="min-w-0 flex-1">
									<div className="flex flex-wrap items-center gap-2">
										<Badge variant="secondary">
											{DIMENSION_LABELS[
												pattern.dimension
											] ?? pattern.dimension}
										</Badge>
										<span className="truncate text-sm text-ink-900">
											{pattern.pattern_key}
										</span>
									</div>
									<div className="mt-0.5 text-xs text-ink-500">
										{pattern.run_kind} · 证据任务{' '}
										{pattern.evidence_task_ids.length}
									</div>
								</div>
								<span className="shrink-0 text-sm font-semibold text-ink-900">
									× {pattern.occurrence_count}
								</span>
							</li>
						))}
					</ul>
				)}
			</section>
		</div>
	);
}
