import { ArrowLeft, BookOpen } from 'lucide-react';
import { useCallback, useEffect, useState } from 'react';
import { useNavigate, useParams } from 'react-router-dom';

import { skillApi } from '@/api';
import { SafeReportMarkdown } from '@/components/assessment/SafeReportMarkdown';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Skeleton } from '@/components/ui/skeleton';
import type { SkillDetailResponse } from '@/types/skill';

/**
 * Skill 详情页：展示单个内置核查 Skill 的元信息与指导文件全文。
 *
 * SKILL.md 正文与各 references 指导文件均经 SafeReportMarkdown 安全渲染
 * （元素白名单 + URL 协议白名单，跳过内联 HTML）。
 */
export function SkillDetailPage() {
	const { skillName } = useParams<{ skillName: string }>();
	const navigate = useNavigate();
	const [detail, setDetail] = useState<SkillDetailResponse | null>(null);
	const [loading, setLoading] = useState(true);
	const [error, setError] = useState<Error | null>(null);

	const fetchDetail = useCallback(async () => {
		if (!skillName) return;
		setLoading(true);
		setError(null);
		try {
			setDetail(await skillApi.getDetail(skillName));
		} catch (caught) {
			setError(
				caught instanceof Error ? caught : new Error(String(caught)),
			);
		} finally {
			setLoading(false);
		}
	}, [skillName]);

	useEffect(() => {
		void fetchDetail();
	}, [fetchDetail]);

	if (loading) {
		return (
			<div className="mx-auto max-w-3xl space-y-3 p-6">
				<Skeleton className="h-8 w-48" />
				<Skeleton className="h-32 w-full" />
				<Skeleton className="h-64 w-full" />
			</div>
		);
	}

	if (error) {
		return (
			<div className="p-6 text-sm text-verdict-risk">
				加载 Skill 详情失败：{error.message}
			</div>
		);
	}

	if (!detail) return null;

	return (
		<div className="mx-auto max-w-3xl space-y-4 p-6">
			<Button
				variant="ghost"
				size="sm"
				className="-ml-2 gap-1.5 text-ink-500"
				onClick={() => navigate('/skills')}
			>
				<ArrowLeft className="size-4" />
				返回 Skill 库
			</Button>

			<header className="rounded-lg bg-white p-5 shadow-card">
				<div className="flex items-center gap-2">
					<BookOpen className="size-5 text-ink-700" />
					<h1 className="text-lg font-semibold text-ink-900">
						{detail.display_name}
					</h1>
				</div>
				<p className="mt-1 font-mono text-xs text-ink-500">
					{detail.name}
				</p>
				<p className="mt-2 text-sm text-ink-700">{detail.description}</p>
				<div className="mt-3 flex flex-wrap items-center gap-2">
					<Badge variant="outline">{detail.group_label}</Badge>
					{detail.primary_categories.map((category) => (
						<Badge key={category} variant="secondary">
							{category}
						</Badge>
					))}
				</div>
			</header>

			<section className="rounded-lg bg-white p-5 shadow-card">
				<h2 className="mb-3 text-sm font-semibold text-ink-900">
					SKILL.md（核查指引）
				</h2>
				<SafeReportMarkdown content={detail.skill_markdown} />
			</section>

			{detail.references.map((reference) => (
				<section
					key={reference.filename}
					className="rounded-lg bg-white p-5 shadow-card"
				>
					<h2 className="mb-3 font-mono text-sm font-semibold text-ink-900">
						references/{reference.filename}
					</h2>
					<SafeReportMarkdown content={reference.markdown} />
				</section>
			))}
		</div>
	);
}
