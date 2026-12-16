import { BookOpen } from 'lucide-react';
import { useCallback, useEffect, useState } from 'react';

import { evolutionApi } from '@/api';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Empty, EmptyMedia, EmptyTitle } from '@/components/ui/empty';
import { Skeleton } from '@/components/ui/skeleton';
import { Textarea } from '@/components/ui/textarea';
import type { Lesson } from '@/types/evolution';

const LESSON_STATUS_LABELS: Record<string, string> = {
	draft: '待审查',
	active: '生效中',
	rejected: '已驳回',
	retired: '已退休',
};

const DIMENSION_LABELS: Record<string, string> = {
	coverage: '覆盖',
	calibration: '校准',
	quality: '质量',
};

const STAGE_LABELS: Record<string, string> = {
	risk_hypothesis: '风险假设',
	risk_verification: '风险验证',
	evidence_tracing: '证据溯源',
	report_generation: '报告生成',
};

function statusBadgeVariant(status: string): 'default' | 'secondary' | 'outline' {
	if (status === 'draft') return 'default';
	if (status === 'active') return 'secondary';
	return 'outline';
}

/**
 * 记忆条目（lesson）区：总结步起草的教训经人工批准进入注入集，
 * 生效中条目可退休；回测来源默认不注入真实任务，需逐条放行。
 */
export function LessonListSection() {
	const [lessons, setLessons] = useState<Lesson[]>([]);
	const [loading, setLoading] = useState(true);
	const [error, setError] = useState<Error | null>(null);
	const [actingId, setActingId] = useState<number | null>(null);
	const [draftNote, setDraftNote] = useState<Record<number, string>>({});

	const load = useCallback(async () => {
		setLoading(true);
		setError(null);
		try {
			setLessons(await evolutionApi.getLessons());
		} catch (caught) {
			setError(
				caught instanceof Error ? caught : new Error(String(caught)),
			);
		} finally {
			setLoading(false);
		}
	}, []);

	useEffect(() => {
		void load();
	}, [load]);

	const act = useCallback(
		async (lessonId: number, action: () => Promise<unknown>) => {
			setActingId(lessonId);
			try {
				await action();
				await load();
			} catch {
				// client 层已弹错误 toast。
			} finally {
				setActingId(null);
			}
		},
		[load],
	);

	if (loading) {
		return (
			<section>
				<h2 className="mb-2 text-sm font-semibold text-ink-900">
					记忆条目
				</h2>
				<Skeleton className="h-20 w-full" />
			</section>
		);
	}

	if (error) {
		return (
			<section>
				<h2 className="mb-2 text-sm font-semibold text-ink-900">
					记忆条目
				</h2>
				<p className="rounded-lg bg-white p-4 text-sm text-verdict-risk shadow-card">
					加载记忆条目失败：{error.message}
				</p>
			</section>
		);
	}

	const order = ['draft', 'active', 'rejected', 'retired'];
	const sorted = [...lessons].sort(
		(a, b) =>
			order.indexOf(a.status) - order.indexOf(b.status) ||
			b.lesson_id - a.lesson_id,
	);

	const renderActions = (lesson: Lesson) => {
		const busy = actingId === lesson.lesson_id;
		const note = (draftNote[lesson.lesson_id] ?? '').trim();
		return (
			<div className="mt-2 flex flex-wrap items-center gap-2">
				{lesson.status === 'draft' && (
					<>
						<Button
							size="sm"
							disabled={busy}
							onClick={() =>
								void act(lesson.lesson_id, () =>
									evolutionApi.approveLesson(lesson.lesson_id),
								)
							}
						>
							批准生效
						</Button>
						<Button
							size="sm"
							variant="outline"
							disabled={busy || !note}
							title={
								note
									? undefined
									: '先在下方输入驳回意见'
							}
							onClick={() =>
								void act(lesson.lesson_id, () =>
									evolutionApi.rejectLesson(lesson.lesson_id, {
										note,
									}),
								)
							}
						>
							驳回
						</Button>
					</>
				)}
				{lesson.status === 'active' && (
					<>
						{lesson.run_kind !== 'live' && (
							<Button
								size="sm"
								variant="outline"
								disabled={busy}
								onClick={() =>
									void act(lesson.lesson_id, () =>
										evolutionApi.setLessonLiveAllowed(
											lesson.lesson_id,
											{ allowed: !lesson.live_allowed },
										),
									)
								}
							>
								{lesson.live_allowed
									? '收回 live 放行'
									: '放行注入 live'}
							</Button>
						)}
						<Button
							size="sm"
							variant="outline"
							disabled={busy || !note}
							title={note ? undefined : '先在下方输入退休原因'}
							onClick={() =>
								void act(lesson.lesson_id, () =>
									evolutionApi.retireLesson(lesson.lesson_id, {
										reason: note,
									}),
								)
							}
						>
							退休
						</Button>
					</>
				)}
				{(lesson.status === 'draft' || lesson.status === 'active') && (
					<Textarea
						value={draftNote[lesson.lesson_id] ?? ''}
						onChange={(event) =>
							setDraftNote((prev) => ({
								...prev,
								[lesson.lesson_id]: event.target.value,
							}))
						}
						placeholder={
							lesson.status === 'draft'
								? '驳回意见（驳回时必填）'
								: '退休原因（退休时必填，如：注入后计数未改善）'
						}
						rows={1}
						className="min-h-8 flex-1 text-xs"
					/>
				)}
			</div>
		);
	};

	return (
		<section className="mb-6">
			<h2 className="mb-2 text-sm font-semibold text-ink-900">
				记忆条目（{lessons.length}）
			</h2>
			<p className="mb-2 text-xs text-ink-500">
				批准生效的教训会在总结导出后注入对应阶段提示上下文（只读参考）；
				回测来源默认不注入真实任务，需逐条放行。
			</p>
			{sorted.length === 0 ? (
				<Empty>
					<EmptyMedia>
						<BookOpen className="size-8 text-ink-500" />
					</EmptyMedia>
					<EmptyTitle>暂无记忆条目</EmptyTitle>
				</Empty>
			) : (
				<ul className="space-y-2">
					{sorted.map((lesson) => (
						<li
							key={lesson.lesson_id}
							className="rounded-lg bg-white px-4 py-3 shadow-card"
						>
							<div className="flex flex-wrap items-center gap-2">
								<Badge variant={statusBadgeVariant(lesson.status)}>
									{LESSON_STATUS_LABELS[lesson.status] ??
										lesson.status}
								</Badge>
								<Badge variant="outline">
									{DIMENSION_LABELS[lesson.dimension] ??
										lesson.dimension}
								</Badge>
								<span className="text-xs text-ink-500">
									{STAGE_LABELS[lesson.stage] ?? lesson.stage}
									{' · '}
									{lesson.tag_key === '*'
										? '通用'
										: `目录「${lesson.tag_key}」`}
									{lesson.run_kind === 'backtest' &&
										!lesson.live_allowed &&
										lesson.status === 'active' &&
										' · 未放行 live'}
								</span>
								{lesson.retire_candidate && (
									<Badge variant="destructive">
										未起效候选
									</Badge>
								)}
							</div>
							<p className="mt-1 text-sm text-ink-900">
								{lesson.statement}
							</p>
							<div className="mt-0.5 text-xs text-ink-500">
								#{lesson.lesson_id} · 证据任务{' '}
								{String(lesson.evidence.occurrence_count ?? '—')}{' '}
								个 · {lesson.run_kind}
								{lesson.retire_reason &&
									` · 退休原因：${lesson.retire_reason}`}
								{lesson.review_note &&
									` · 审查意见：${lesson.review_note}`}
							</div>
							{renderActions(lesson)}
						</li>
					))}
				</ul>
			)}
		</section>
	);
}
