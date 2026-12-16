import { motion, useReducedMotion } from 'framer-motion';
import { Check } from 'lucide-react';

import { workflowPhaseLabel } from './labels';
import { cn } from '@/lib/utils';
import type { WorkflowPhase } from '@/types/assessment';

const phases: WorkflowPhase[] = [
	'risk_hypothesis',
	'risk_verification',
	'evidence_tracing',
	'report_generation',
	'completed',
];

interface WorkflowStepperProps {
	current: WorkflowPhase;
	running?: boolean;
}

export function WorkflowStepper({ current, running = false }: WorkflowStepperProps) {
	const currentIndex = phases.indexOf(current);
	const reduceMotion = useReducedMotion();
	const showRunningAnimation =
		running && current !== 'completed' && currentIndex >= 0;

	return (
		<ol aria-label="研判工作流阶段" className="grid grid-cols-5">
			{phases.map((phase, index) => {
				const complete = index < currentIndex || current === 'completed';
				const active = phase === current;
				const sendsBeam = showRunningAnimation && active && index < phases.length - 1;
				return (
					<li key={phase} className="relative min-w-0">
						{index < phases.length - 1 && (
							<span
								aria-hidden="true"
								className={cn(
									'absolute top-2.5 left-1/2 h-px w-full overflow-hidden',
									index < currentIndex || current === 'completed'
										? 'bg-verdict-pass/50'
										: sendsBeam
											? 'bg-brand/20'
											: 'bg-line-1',
								)}
							>
								{sendsBeam && !reduceMotion && (
									<motion.span
										className="absolute inset-y-0 w-8 rounded-full bg-brand shadow-[0_0_7px_rgba(65,118,230,0.55)]"
										animate={{ left: ['-15%', '100%'] }}
										transition={{
											duration: 1.25,
											ease: 'linear',
											repeat: Number.POSITIVE_INFINITY,
										}}
									/>
								)}
							</span>
						)}
						<div className="relative z-10 flex flex-col items-center gap-1.5">
							<span
								className={cn(
									'relative flex size-5 shrink-0 items-center justify-center rounded-full border bg-white font-mono text-[10px]',
									complete && 'border-verdict-pass bg-verdict-pass text-white',
									active && !complete && 'border-brand text-brand',
									!complete && !active && 'border-line-1 text-ink-500',
								)}
								aria-current={active ? 'step' : undefined}
							>
								{active && showRunningAnimation && !reduceMotion && (
									<span className="mc-progress-beam" aria-hidden="true" />
								)}
								{complete ? (
									<Check className="size-3" />
								) : active && showRunningAnimation ? (
									<motion.span
										className="size-1.5 rounded-full bg-brand"
										animate={
											reduceMotion
												? undefined
												: { scale: [1, 1.45, 1], opacity: [1, 0.55, 1] }
										}
										transition={{
											duration: 1.6,
											ease: 'easeInOut',
											repeat: Number.POSITIVE_INFINITY,
										}}
									/>
								) : (
									index + 1
								)}
							</span>
							<span
								className={cn(
									'w-full truncate text-center text-xs',
									active ? 'font-semibold text-ink-900' : 'text-ink-500',
								)}
							>
								{workflowPhaseLabel(phase)}
							</span>
						</div>
					</li>
				);
			})}
		</ol>
	);
}
