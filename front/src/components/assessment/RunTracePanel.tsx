/**
 * 运行追踪面板：详情页"运行追踪"tab 的内容。
 *
 * 结构：泳道时间总览 → 台账（阶段→Agent→调用三层）。
 * 事件来自 useAssessmentEvents 的 SSE 流；本组件只做展示投影，业务状态
 * 仍以 REST 重拉为准（front/AGENTS.md 数据流约定）。
 */

import { useMemo, useState } from 'react';

import { RunTraceLanes } from './RunTraceLanes';
import { RunTraceLedger } from './RunTraceLedger';
import { buildRunTrace } from './runTraceModel';
import type { AssessmentEventConnectionState } from '@/hooks/useAssessmentEvents';
import type { AssessmentTaskEvent } from '@/types/assessment';

interface RunTracePanelProps {
	taskId: string;
	events: AssessmentTaskEvent[];
	connectionState: AssessmentEventConnectionState;
	focusMode?: boolean;
}
export function RunTracePanel({
	taskId,
	events,
	connectionState,
	focusMode = false,
}: RunTracePanelProps) {
	const [selectedKey, setSelectedKey] = useState<string | null>(null);
	// 连接已结束 = 事件流终态：未配对的调用按未知终局呈现，不再闪烁。
	const finalized = connectionState === 'closed';
	// 泳道需要投影模型；台账内部也会构建，两处共享一次构建结果。
	const trace = useMemo(() => buildRunTrace(events, { finalized }), [events, finalized]);

	return (
		<div className="space-y-4">
			{events.length > 0 && trace.timeline.endMs > 0 && (
				<RunTraceLanes
					laneItems={trace.laneItems}
					timeline={trace.timeline}
					selectedKey={selectedKey}
					onSelect={setSelectedKey}
				/>
			)}

			<RunTraceLedger
				taskId={taskId}
				events={events}
				selectedKey={selectedKey}
				finalized={finalized}
				focusMode={focusMode}
			/>
		</div>
	);
}
