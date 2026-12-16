"""通过唯一受控工具提交综合研判的报告生成 Agent。"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

from agentscope.agent import Agent, ReActConfig
from agentscope.agent._utils import Acting, Exit, Reasoning
from agentscope.event import ReplyEndEvent
from agentscope.message import AssistantMsg, Msg
from agentscope.types import ReplyFinishedReason
from agentscope.tool import Toolkit

from xunjianagent.agent_runtime import (
    AgentRunLifecycle,
    build_chat_model,
    build_safe_middlewares,
    drain_async_client_cleanup,
    emit_observation,
)
from xunjianagent.config import RuntimeConfig
from xunjianagent.middlewares import CallSequenceAllocator, RawAgentRecordSink
from xunjianagent.report_generation.judgment_prompts import (
    SYSTEM_PROMPT,
    workflow_message,
)
from xunjianagent.report_generation.types import ACTOR, AGENT_NAME, AgentRunEvent
from xunjianagent.tools import submit_comprehensive_judgment_tool
from xunjianagent.tools.context import current_context, tool_context
from xunjianagent.workflow import (
    AssessmentTaskView,
    ComprehensiveJudgmentCommitter,
    RiskPointStatus,
    WorkflowStateError,
)


class _SubmissionTerminatingAgent(Agent):
    """受控提交成功后以正常完成事件结束 ReAct，不再调用模型。"""

    def _next_action(
        self,
        final_msg: Msg | None = None,
    ) -> Reasoning | Acting | Exit:
        try:
            submitted = bool(current_context().submitted)
        except RuntimeError:
            submitted = False
        if submitted:
            return Exit(
                exit_events=[
                    ReplyEndEvent(
                        session_id=self.state.session_id,
                        reply_id=self.state.reply_id,
                        finished_reason=ReplyFinishedReason.COMPLETED,
                    ),
                ],
                exit_msg=AssistantMsg(
                    id=self.state.reply_id,
                    name=self.name,
                    content="综合研判已成功提交。",
                    finished_reason=ReplyFinishedReason.COMPLETED,
                ),
            )
        return super()._next_action(final_msg)


class LiveReportGenerationAgent:
    """读取收敛状态并提交任务级综合研判的真实 Agent。"""

    def __init__(
        self,
        *,
        config: RuntimeConfig,
        observe: Callable[[AgentRunEvent], None] | None = None,
        record_agent_conversation: RawAgentRecordSink | None = None,
        call_sequence: CallSequenceAllocator | None = None,
        agent_factory: Callable[..., Any] = _SubmissionTerminatingAgent,
        tracing_middleware_factory: Callable[[], Any] | None = None,
    ) -> None:
        self._config = config
        self._observe_callback = observe
        self._record_agent_conversation = record_agent_conversation
        self._call_sequence = call_sequence or CallSequenceAllocator()
        self._agent_factory = agent_factory
        self._tracing_middleware_factory = tracing_middleware_factory
        self.agent_name = AGENT_NAME
        self._run_attempt = 0

    def set_execution_attempt(self, execution_attempt: int) -> None:
        """为工作流注入当前阶段内的 Agent 执行序号。"""

        if execution_attempt < 1:
            raise ValueError("Agent 执行序号必须为正整数")
        self._run_attempt = execution_attempt - 1

    def run(
        self,
        task: AssessmentTaskView,
        submit: ComprehensiveJudgmentCommitter,
    ) -> None:
        """运行至首次成功提交；自然语言回复没有业务效果。"""

        if any(
            risk.status not in {
                RiskPointStatus.ACCEPTED,
                RiskPointStatus.DISCARDED,
            }
            for risk in task.risk_points
        ):
            raise WorkflowStateError("报告生成 Agent 只能读取已经收敛的业务状态")
        asyncio.run(self._run(task, submit))

    async def _run(
        self,
        task: AssessmentTaskView,
        submit: ComprehensiveJudgmentCommitter,
    ) -> None:
        self._observe(
            "agent",
            AGENT_NAME,
            f"读取业务修订号 {task.revision} 的收敛状态，开始综合研判。",
        )
        context = None
        agent = None
        finished_reason: str | None = None
        self._run_attempt += 1
        lifecycle = AgentRunLifecycle(
            AGENT_NAME,
            6,
            self._run_attempt,
            self._observe,
        )
        lifecycle.start()
        context_values = {
            "actor": ACTOR,
            "submit": submit,
            "submitted": False,
            "observe": self._observe,
        }
        try:
            with tool_context(**context_values) as context:
                agent = self._agent_factory(
                    name=AGENT_NAME,
                    system_prompt=SYSTEM_PROMPT,
                    model=self._model(),
                    toolkit=Toolkit(
                        tools=[submit_comprehensive_judgment_tool],
                    ),
                    middlewares=self._safe_middlewares(),
                    react_config=ReActConfig(max_iters=6),
                )
                async for event in agent.reply_stream(
                    workflow_message(task),
                ):
                    if isinstance(event, ReplyEndEvent):
                        value = getattr(
                            event.finished_reason,
                            "value",
                            event.finished_reason,
                        )
                        finished_reason = str(value)
        except Exception as error:  # noqa: BLE001 - 交给 Agent 边界恢复
            # 工具提交是业务完成点；其后的流收尾或中间件异常不能把已落库的
            # 成功结果改判为失败，更不能触发第二次提交。
            if context is not None and context.submitted:
                lifecycle.finish(
                    agent=agent,
                    submission_count=1,
                    finished_reason=finished_reason or "completed",
                )
            else:
                lifecycle.finish(
                    agent=agent,
                    submission_count=0,
                    error=error,
                    finished_reason=finished_reason,
                )
                raise
        except BaseException as error:
            lifecycle.finish(
                agent=agent,
                submission_count=int(bool(context and context.submitted)),
                error=error,
                finished_reason=finished_reason,
            )
            raise
        else:
            lifecycle.finish(
                agent=agent,
                submission_count=int(bool(context and context.submitted)),
                finished_reason=finished_reason,
            )
        await drain_async_client_cleanup()
        if context is not None and context.submitted:
            self._observe("agent", AGENT_NAME, "综合研判已提交，Agent 阶段完成。")

    def _model(self) -> Any:
        return build_chat_model(self._config)

    def _safe_middlewares(self) -> list[Any]:
        return build_safe_middlewares(
            record_agent_conversation=self._record_agent_conversation,
            call_sequence=self._call_sequence,
            workflow_phase="report_generation",
            observe=self._observe,
            tracing_middleware_factory=self._tracing_middleware_factory,
            tracing_failure_suffix="报告生成继续。",
        )

    def _observe(
        self,
        category: str,
        name: str,
        summary: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        emit_observation(
            self._observe_callback,
            category,
            name,
            summary,
            details,
        )
