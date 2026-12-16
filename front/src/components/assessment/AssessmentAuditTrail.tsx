import { useMemo, useState } from 'react';

import {
	Select,
	SelectContent,
	SelectItem,
	SelectTrigger,
	SelectValue,
} from '@/components/ui/select';
import { cn } from '@/lib/utils';
import type { AuditRecordResponse } from '@/types/assessment';

const eventLabels: Record<string, string> = {
	task_created: '创建任务',
	hypothesis_submitted: '提交风险假设',
	workflow_phase_changed: '推进工作流',
	execution_condition_changed: '更新执行状态',
	execution_interrupted: '中断执行',
	risk_point_state_changed: '更新风险状态',
	risk_hypothesis_processed: '完成风险假设处理',
	risk_hypothesis_discarded: '排除风险假设',
	risk_hypothesis_skipped: '跳过风险假设',
	comprehensive_judgment_submitted: '提交综合研判',
	task_archived: '归档任务',
};

const actorLabels: Record<string, string> = {
	assessment_task_executor: '任务执行器',
	live_risk_hypothesis_agent: '风险假设 Agent',
	scripted_fixture_verification: '静态案例验证器',
	scripted_fixture_evidence_tracing: '静态案例证据溯源器',
	scripted_fixture_report: '静态案例报告生成器',
	live_risk_verification_agent: '风险验证 Agent',
	live_evidence_tracing_agent: '证据溯源 Agent',
	live_report_generation_agent: '报告生成 Agent',
	script_report_generation_adapter: '报告生成器',
	api_user: '用户',
};

const stateLabels: Record<string, string> = {
	risk_hypothesis: '风险假设',
	risk_verification: '风险验证',
	evidence_tracing: '证据溯源',
	report_generation: '报告生成',
	completed: '已完成',
	ready: '就绪',
	running: '运行中',
	retryable_failure: '可重试失败',
	human_intervention: '需要人工干预',
	pending: '待处置',
	provisionally_confirmed: '初步确认',
	accepted: '已采信',
	returned: '已打回',
	discarded: '已排除',
	skipped: '已跳过',
	archived: '已归档',
	medium: '中等',
	high: '高',
	low: '低',
};

type AuditSort = 'time' | 'type';

function sortRecords(records: AuditRecordResponse[], sort: AuditSort) {
	const indexed = records.map((record, index) => ({ record, index }));
	indexed.sort((left, right) => {
		if (sort === 'type') {
			const difference = left.record.event_type.localeCompare(
				right.record.event_type,
			);
			if (difference !== 0) return difference;
		}
		return right.index - left.index;
	});
	return indexed.map(({ record }) => record);
}

function stateLabel(value: string | null) {
	if (value === null) return '—';
	return stateLabels[value] ?? value;
}

function toneFor(record: AuditRecordResponse) {
	if (record.event_type.includes('risk')) return 'bg-verdict-pass';
	if (record.event_type.includes('execution')) return 'bg-brand';
	if (record.event_type.includes('workflow')) return 'bg-ink-900';
	return 'bg-ink-500';
}

export function AssessmentAuditTrail({
	records,
}: {
	records: AuditRecordResponse[];
}) {
	const [sort, setSort] = useState<AuditSort>('time');
	const sortedRecords = useMemo(() => sortRecords(records, sort), [records, sort]);

	return (
		<section aria-labelledby="audit-title">
			<div className="mb-3 flex items-center justify-between gap-4 border-b border-line-1 pb-3">
				<div>
					<h2 id="audit-title" className="text-base font-semibold text-ink-900">
						业务审计
					</h2>
					<p className="mt-0.5 text-xs text-ink-500">
						{records.length} 条状态与决策记录
					</p>
				</div>
				<Select value={sort} onValueChange={(value) => setSort(value as AuditSort)}>
					<SelectTrigger className="h-8 w-32 bg-white text-xs" aria-label="审计记录排序方式">
						<SelectValue />
					</SelectTrigger>
					<SelectContent>
						<SelectItem value="time">最新优先</SelectItem>
						<SelectItem value="type">按类型</SelectItem>
					</SelectContent>
				</Select>
			</div>

			<ol className="divide-y divide-line-1 border-y border-line-1">
				{sortedRecords.map((record, index) => (
					<li
						key={`${record.event_type}-${record.object_id}-${record.revision}-${index}`}
						className="grid gap-x-4 gap-y-1 px-1 py-3 sm:grid-cols-[56px_minmax(170px,0.8fr)_minmax(120px,0.55fr)_minmax(280px,1.7fr)] sm:items-start"
						title={record.object_id}
					>
						<div className="flex items-center gap-2 font-mono text-xs text-ink-500">
							<span className={cn('size-1.5 rounded-full', toneFor(record))} />
							R{record.revision}
						</div>
						<div className="min-w-0">
							<div className="text-sm font-medium text-ink-900">
								{eventLabels[record.event_type] ?? '业务状态更新'}
							</div>
							<div className="mt-0.5 text-xs text-ink-500">
								{stateLabel(record.from_code)} → {stateLabel(record.to_code)}
							</div>
						</div>
						<div className="text-xs leading-5 text-ink-500">
							{actorLabels[record.actor] ?? '系统组件'}
						</div>
						<p className="text-sm leading-5 text-ink-700">{record.reason}</p>
					</li>
				))}
			</ol>
		</section>
	);
}
