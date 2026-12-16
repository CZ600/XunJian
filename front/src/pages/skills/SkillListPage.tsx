import { BookOpen, FileText } from 'lucide-react';
import { useCallback, useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';

import { skillApi } from '@/api';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Empty, EmptyMedia, EmptyTitle } from '@/components/ui/empty';
import { Skeleton } from '@/components/ui/skeleton';
import type { SkillLibraryResponse } from '@/types/skill';

/**
 * Skill 库列表页：浏览风险验证阶段内置的核查 Skill。
 *
 * Skill 由系统按一级风险类型静态绑定并自动挂载给对应的风险验证主 Agent；
 * 本页只读展示各 Skill 的用途、绑定验证组与指导文件清单，点击进入详情。
 */
export function SkillListPage() {
	const navigate = useNavigate();
	const [library, setLibrary] = useState<SkillLibraryResponse | null>(null);
	const [loading, setLoading] = useState(true);
	const [error, setError] = useState<Error | null>(null);

	const fetchLibrary = useCallback(async () => {
		setLoading(true);
		setError(null);
		try {
			setLibrary(await skillApi.getLibrary());
		} catch (caught) {
			setError(
				caught instanceof Error ? caught : new Error(String(caught)),
			);
		} finally {
			setLoading(false);
		}
	}, []);

	useEffect(() => {
		void fetchLibrary();
	}, [fetchLibrary]);

	if (loading) {
		return (
			<div className="mx-auto max-w-5xl space-y-3 p-6">
				{Array.from({ length: 5 }).map((_, i) => (
					<Skeleton key={i} className="h-24 w-full" />
				))}
			</div>
		);
	}

	if (error) {
		return (
			<div className="p-6 text-sm text-verdict-risk">
				加载 Skill 库失败：{error.message}
			</div>
		);
	}

	return (
		<div className="mx-auto max-w-5xl p-6">
			<header className="mb-6 flex items-center gap-3">
				<BookOpen className="size-6 text-ink-700" />
				<div>
					<h1 className="text-lg font-semibold text-ink-900">Skill 库</h1>
					<p className="text-xs text-ink-500">
						内置核查 Skill 由系统按一级风险类型自动挂载给风险验证主
						Agent，核查前 Agent 会先阅读匹配的 Skill 并按其指引执行
					</p>
				</div>
			</header>

			{!library || library.skills.length === 0 ? (
				<Empty>
					<EmptyMedia>
						<BookOpen className="size-8 text-ink-500" />
					</EmptyMedia>
					<EmptyTitle>暂无内置 Skill</EmptyTitle>
				</Empty>
			) : (
				<ul className="space-y-2">
					{library.skills.map((skill) => (
						<li key={skill.name}>
							<button
								type="button"
								onClick={() => navigate(`/skills/${skill.name}`)}
								className="flex w-full items-start justify-between gap-3 rounded-lg bg-white px-4 py-3 text-left shadow-card transition-colors hover:bg-paper-1"
							>
								<div className="min-w-0 flex-1">
									<div className="flex flex-wrap items-center gap-2">
										<span className="text-sm font-medium text-ink-900">
											{skill.display_name}
										</span>
										<Badge variant="outline">
											{skill.group_label}
										</Badge>
										{skill.primary_categories.map(
											(category) => (
												<Badge
													key={category}
													variant="secondary"
												>
													{category}
												</Badge>
											),
										)}
									</div>
									<p className="mt-1 text-xs text-ink-500">
										<span className="font-mono">
											{skill.name}
										</span>
									</p>
									<p className="mt-1 line-clamp-2 text-sm text-ink-700">
										{skill.description}
									</p>
									<p className="mt-1 flex items-center gap-1 text-xs text-ink-500">
										<FileText className="size-3.5" />
										指导文件 {skill.reference_names.length} 篇
									</p>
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

			{library && library.groups_without_skill.length > 0 && (
				<section className="mt-6">
					<h2 className="mb-2 text-sm font-semibold text-ink-900">
						未绑定 Skill 的验证组
					</h2>
					<ul className="space-y-2">
						{library.groups_without_skill.map((group) => (
							<li
								key={group.key}
								className="rounded-lg bg-white px-4 py-3 shadow-card"
							>
								<div className="flex flex-wrap items-center gap-2">
									<span className="text-sm font-medium text-ink-900">
										{group.label}
									</span>
									{group.primary_categories.map((category) => (
										<Badge key={category} variant="secondary">
											{category}
										</Badge>
									))}
								</div>
								<p className="mt-1 text-xs text-ink-500">
									该组的风险点直接由主 Agent 核查，不挂载分类
									Skill。
								</p>
							</li>
						))}
					</ul>
				</section>
			)}
		</div>
	);
}
