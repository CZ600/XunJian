import {
	AlertTriangle,
	Check,
	Loader2,
	Minus,
	PauseCircle,
	PlayCircle,
	X,
	XCircle,
} from 'lucide-react';
import type { LucideIcon } from 'lucide-react';

import { cn } from '@/lib/utils';
import type {
	ExecutionCondition,
	RiskPointStatus,
	TaskRunState,
} from '@/types/assessment';

const conditionLabels: Record<ExecutionCondition, string> = {
	ready: '就绪',
	running: '执行中',
	retryable_failure: '可重试',
	human_intervention: '等待人工处理',
};

const riskLabels: Record<RiskPointStatus, string> = {
	provisionally_confirmed: '初步确认',
	accepted: '已采信',
	returned: '已打回',
	discarded: '已排除',
};

const runLabels: Record<TaskRunState, string> = {
	queued: '排队中',
	running: '运行中',
	interrupting: '中断中',
	interrupted: '已中断',
	succeeded: '运行成功',
	failed: '运行失败',
};

interface BadgeTone {
	/** 徽章样式：浅色淡底胶囊 */
	className: string;
	/** 叠加图标，确保「颜色不靠裸色传义」 */
	icon: LucideIcon;
}

/*
 * 语义色全站唯一映射（浅色淡底 + 语义色文字 + 图标）：
 * - 绿 verdict-pass：成功、已收敛
 * - 品牌蓝 brand：已采信（确认语义）
 * - 琥珀 verdict-warn：运行中、可重试、需关注
 * - 红 verdict-risk：失败、中断、打回
 * - 中性 ink：就绪、排队、待定、排除
 */
const toneClasses: Record<string, BadgeTone> = {
	// —— 执行状态 ——
	ready: {
		className: 'border-line-1 bg-paper-1 text-ink-500',
		icon: PlayCircle,
	},
	running: {
		className: 'border-verdict-warn/25 bg-verdict-warn/10 text-verdict-warn',
		icon: Loader2,
	},
	retryable_failure: {
		className: 'border-verdict-warn/25 bg-verdict-warn/10 text-verdict-warn',
		icon: AlertTriangle,
	},
	human_intervention: {
		className: 'border-verdict-warn/25 bg-verdict-warn/10 text-verdict-warn',
		icon: AlertTriangle,
	},
	// —— 运行状态 ——
	queued: {
		className: 'border-line-1 bg-paper-1 text-ink-500',
		icon: Minus,
	},
	interrupting: {
		className: 'border-verdict-warn/25 bg-verdict-warn/10 text-verdict-warn',
		icon: Loader2,
	},
	interrupted: {
		className: 'border-verdict-risk/25 bg-verdict-risk/10 text-verdict-risk',
		icon: PauseCircle,
	},
	succeeded: {
		// 运行成功 = 绿色淡底 + ✓
		className: 'border-verdict-pass/25 bg-verdict-pass/10 text-verdict-pass',
		icon: Check,
	},
	failed: {
		// 运行失败 = 红色淡底 + ✕
		className: 'border-verdict-risk/25 bg-verdict-risk/10 text-verdict-risk',
		icon: X,
	},
	// —— 风险状态 ——
	pending: {
		className: 'border-line-1 bg-paper-1 text-ink-500',
		icon: Minus,
	},
	provisionally_confirmed: {
		className: 'border-verdict-warn/25 bg-verdict-warn/10 text-verdict-warn',
		icon: AlertTriangle,
	},
	accepted: {
		// 已采信 = 品牌蓝淡底 + ✓（确认语义）
		className: 'border-brand/25 bg-brand/10 text-brand',
		icon: Check,
	},
	returned: {
		className: 'border-verdict-risk/25 bg-verdict-risk/10 text-verdict-risk',
		icon: XCircle,
	},
	discarded: {
		className: 'border-line-1 bg-paper-1 text-ink-500',
		icon: Minus,
	},
};

interface StatusBadgeProps {
	value: ExecutionCondition | RiskPointStatus | TaskRunState;
	className?: string;
}

export function AssessmentStatusBadge({ value, className }: StatusBadgeProps) {
	const label =
		conditionLabels[value as ExecutionCondition] ??
		riskLabels[value as RiskPointStatus] ??
		runLabels[value as TaskRunState] ??
		value;
	const tone = toneClasses[value] ?? {
		className: 'border-line-1 bg-paper-1 text-ink-500',
		icon: Minus,
	};
	const Icon = tone.icon;
	// running / interrupting 的 Loader2 转动表示进行中
	const spinIcon =
		value === 'running' || value === 'interrupting' ? 'animate-spin' : '';
	return (
		<span
			className={cn(
				'inline-flex h-5 items-center gap-1 rounded-md border px-2 text-[11px] font-semibold',
				tone.className,
				className,
			)}
		>
			<Icon className={cn('size-3 shrink-0', spinIcon)} aria-hidden="true" />
			{label}
		</span>
	);
}
