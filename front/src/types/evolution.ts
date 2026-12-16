/**
 * 自进化审查台相关的响应类型，与后端 schemas.py 的 evolution 模型一一对应。
 */

/** 单条任务结局核验记录。 */
export interface EvolutionTaskOutcome {
	task_id: string;
	run_kind: string;
	company_code: string;
	benchmark_report_type: string;
	benchmark_year: number;
	actual_inquired: boolean;
	window_check: string;
	outcome_evidence: Record<string, unknown>;
	window_letters: Array<Record<string, unknown>>;
	created_at: string;
}

/** 按 run_kind 的记录条数统计。 */
export interface EvolutionRunKindStats {
	run_kind: string;
	task_outcomes: number;
	reason_diffs: number;
	postmortems: number;
	experience_patterns: number;
}

/** 看板概览。 */
export interface EvolutionOverview {
	stats: EvolutionRunKindStats[];
	pattern_counts: Record<string, number>;
	proposal_counts: Record<string, number>;
}

/** 单条经验模式。 */
export interface ExperiencePattern {
	pattern_id: number;
	pattern_key: string;
	dimension: string;
	stage: string;
	run_kind: string;
	occurrence_count: number;
	evidence_task_ids: string[];
	stats: Record<string, unknown>;
	created_at: string;
}

/** 单条改进提案。 */
export interface ImprovementProposal {
	proposal_id: number;
	proposal_type: string;
	content: Record<string, unknown>;
	evidence: Record<string, unknown>;
	proposal_key: string;
	status: string;
	review_note: string;
	created_at: string;
	updated_at: string;
}

/** 提案证据链中的任务摘要。 */
export interface ProposalEvidenceTaskSummary {
	task_id: string;
	run_kind: string | null;
	company_code: string | null;
	benchmark_year: number | null;
	actual_inquired: boolean | null;
	window_check: string | null;
	calibration: Record<string, unknown> | null;
	coverage: Record<string, unknown> | null;
	quality: Record<string, unknown> | null;
}

/** 提案详情 + 证据链。 */
export interface ProposalDetail {
	proposal: ImprovementProposal;
	patterns: ExperiencePattern[];
	evidence_tasks: ProposalEvidenceTaskSummary[];
}

/** 总结管线运行摘要（手动触发/每日自动共用）。 */
export interface PipelineRunSummary {
	run_id: number | null;
	status: string | null;
	triggered_by: string | null;
	started_at: string | null;
	finished_at: string | null;
	live_recorded: number | null;
	live_pending: number | null;
	patterns_total: number | null;
	proposals_created: number | null;
	lessons_created: number | null;
	error: string | null;
}

/** 单条记忆条目（lesson）：由经验模式总结出的、经人工批准的教训。 */
export interface Lesson {
	lesson_id: number;
	pattern_key: string;
	dimension: string;
	stage: string;
	tag_key: string;
	statement: string;
	evidence: Record<string, unknown>;
	run_kind: string;
	status: string;
	live_allowed: boolean;
	review_note: string;
	retire_reason: string;
	retire_candidate: boolean;
	approved_at: string;
	retired_at: string;
	created_at: string;
	updated_at: string;
}
