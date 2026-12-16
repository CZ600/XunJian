import type { RiskPointStatus, WorkflowPhase } from '@/types/assessment';

const phaseLabels: Record<WorkflowPhase, string> = {
	risk_hypothesis: '风险假设',
	risk_verification: '风险验证',
	evidence_tracing: '证据溯源',
	report_generation: '报告生成',
	completed: '已完成',
};

const riskLabels: Record<RiskPointStatus, string> = {
	provisionally_confirmed: '初步确认',
	accepted: '已采信',
	returned: '已打回',
	discarded: '已排除',
};

export function workflowPhaseLabel(phase: WorkflowPhase): string {
	return phaseLabels[phase];
}

export function riskStatusLabel(status: RiskPointStatus): string {
	return riskLabels[status];
}
