import { Check, ChevronDown, ChevronUp, Minus, X } from 'lucide-react';
import { useState } from 'react';

import { AssessmentStatusBadge } from '@/components/assessment/AssessmentStatusBadge';
import { Button } from '@/components/ui/button';
import { cn } from '@/lib/utils';
import type { EvidencePurpose, RiskPointResponse } from '@/types/assessment';

interface RiskCardProps {
	risk: RiskPointResponse;
}

const PURPOSE_META: Record<
	EvidencePurpose,
	{ label: string; color: string; icon: typeof Check }
> = {
	support: { label: '支持', color: 'text-verdict-pass', icon: Check },
	contradict: { label: '反证', color: 'text-verdict-risk', icon: X },
	background: { label: '背景', color: 'text-ink-500', icon: Minus },
};

export function RiskCard({ risk }: RiskCardProps) {
	const latestConclusion = risk.conclusions.at(-1);
	const [collapsed, setCollapsed] = useState(true);
	const expandable = risk.conclusions.length > 0;

	return (
			<section
				className={cn('py-7', collapsed && 'pb-4')}
				aria-labelledby={`risk-${risk.risk_point_id}`}
			>
			<header
				className={cn(
					'flex items-start justify-between gap-5',
					collapsed ? 'mb-0' : 'mb-5',
				)}
			>
				<div className="min-w-0">
					<div className="mb-1 text-xs font-medium text-brand">{risk.risk_type}</div>
					<h2
						id={`risk-${risk.risk_point_id}`}
						className="max-w-4xl text-lg font-semibold leading-7 text-ink-900"
						title={risk.risk_point_id}
					>
						{latestConclusion?.overview ?? '尚未形成风险概述'}
					</h2>
				</div>
				<div className="flex shrink-0 flex-col items-end gap-2">
					<AssessmentStatusBadge value={risk.status} />
					{expandable && (
						<Button
							type="button"
							variant="ghost"
							size="sm"
							onClick={() => setCollapsed((current) => !current)}
							className="text-ink-500"
							aria-expanded={!collapsed}
						>
							{collapsed ? <ChevronDown /> : <ChevronUp />}
							{collapsed ? '展开证据' : '收起证据'}
						</Button>
					)}
				</div>
			</header>

			{risk.conclusions.length === 0 ? (
				<p className="border-l-2 border-line-1 pl-4 text-sm text-ink-500">
					尚未形成结构化结论。
				</p>
			) : collapsed ? (
				null
			) : (
				<div className="space-y-8">
					{risk.conclusions.map((conclusion) => (
						<div key={conclusion.version} className="space-y-6">
							<section className="grid gap-2 sm:grid-cols-[120px_minmax(0,1fr)]">
								<h3 className="text-xs font-medium text-ink-500">
									核验判定 · V{conclusion.version}
								</h3>
								<p className="max-w-[860px] border-l-2 border-verdict-pass pl-4 text-sm leading-7 text-ink-700">
									{conclusion.conclusion}
								</p>
							</section>

							{conclusion.claims.length > 0 && (
								<section className="grid gap-2 sm:grid-cols-[120px_minmax(0,1fr)]">
									<h3 className="text-xs font-medium text-ink-500">事实主张</h3>
									<ol className="divide-y divide-line-1 border-y border-line-1">
										{conclusion.claims.map((claim, index) => (
											<li
												key={claim.claim_id}
												className="grid grid-cols-[24px_1fr] gap-2 py-2.5 text-sm leading-6 text-ink-700"
												title={claim.claim_id}
											>
												<span className="font-mono text-xs text-ink-500">{index + 1}</span>
												<span>{claim.statement}</span>
											</li>
										))}
									</ol>
								</section>
							)}

							{conclusion.claims.some((claim) => claim.citations.length > 0) && (
								<section className="grid gap-2 sm:grid-cols-[120px_minmax(0,1fr)]">
									<h3 className="text-xs font-medium text-ink-500">来源引用</h3>
									<div className="divide-y divide-line-1 border-y border-line-1">
										{conclusion.claims
											.flatMap((claim) => claim.citations)
											.map((citation) => {
												const meta = PURPOSE_META[citation.purpose];
												const Icon = meta.icon;
												return (
													<article
														key={`${citation.source_id}-${citation.content_fingerprint}`}
														className="grid gap-2 py-3 lg:grid-cols-[220px_minmax(0,1fr)] lg:gap-5"
													>
														<div>
															<div className="flex items-center gap-2">
																<span className={cn('inline-flex items-center gap-1 text-xs font-medium', meta.color)}>
																	<Icon className="size-3" aria-hidden="true" />
																	{meta.label}
																</span>
															</div>
															<div className="mt-1 text-sm font-medium leading-5 text-ink-900">
																{citation.title}
															</div>
															<div className="mt-1 text-xs leading-5 text-evidence-link">
																{citation.locator.section ?? citation.locator.document_reference}
																{citation.locator.page_numbers.length > 0
																	? ` · 第 ${citation.locator.page_numbers.join('、')} 页`
																	: ''}
															</div>
														</div>
														<blockquote className="font-[var(--font-quote)] text-sm leading-7 text-ink-700">
															{citation.quote}
														</blockquote>
													</article>
												);
											})}
									</div>
								</section>
							)}
						</div>
					))}
				</div>
			)}
		</section>
	);
}
