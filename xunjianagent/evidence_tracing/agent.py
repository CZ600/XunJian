"""通过真实 AgentScope 模型运行证据溯源阶段主 Agent。"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from agentscope.agent import Agent, ReActConfig
from agentscope.tool import Toolkit

from xunjianagent.agent_runtime import (
    AgentRunLifecycle,
    build_chat_model,
    build_safe_middlewares,
    drain_async_client_cleanup,
    emit_observation,
    message_text,
)
from xunjianagent.config import RuntimeConfig
from xunjianagent.evidence_tracing.prompts import SYSTEM_PROMPT, workflow_message
from xunjianagent.evidence_tracing.tools import TOOLS
from xunjianagent.evidence_tracing.types import (
    ACTOR,
    AgentRunEvent,
    LiveEvidenceTracingSummary,
    MAIN_AGENT_NAME,
)
from xunjianagent.middlewares import (
    CallSequenceAllocator,
    RawAgentRecordSink,
)
from xunjianagent.sources import CaseLibraryTool
from xunjianagent.tools.context import CaseSourceAccess, tool_context
from xunjianagent.workflow import (
    AssessmentTaskView,
    RiskPointReviewCommitter,
    RiskPointStatus,
    WorkflowStateError,
)

if TYPE_CHECKING:
    from xunjianagent.sources import RagCaseLibraryTool


class LiveEvidenceTracingAgent:
    """一次执行可逐项复核当前阶段多项风险的真实主 Agent。"""

    def __init__(
        self,
        *,
        config: RuntimeConfig,
        case_library: CaseLibraryTool,
        rag_case_library: RagCaseLibraryTool | None = None,
        observe: Callable[[AgentRunEvent], None] | None = None,
        record_agent_conversation: RawAgentRecordSink | None = None,
        call_sequence: CallSequenceAllocator | None = None,
        agent_factory: Callable[..., Any] = Agent,
        tracing_middleware_factory: Callable[[], Any] | None = None,
    ) -> None:
        self._config = config
        self._case_library = case_library
        self._rag_case_library = rag_case_library
        self._observe_callback = observe
        self._record_agent_conversation = record_agent_conversation
        self._call_sequence = call_sequence or CallSequenceAllocator()
        self._agent_factory = agent_factory
        self._tracing_middleware_factory = tracing_middleware_factory
        self.last_summary: LiveEvidenceTracingSummary | None = None
        self.agent_name = MAIN_AGENT_NAME
        self._run_attempt = 0

    def set_execution_attempt(self, execution_attempt: int) -> None:
        """为工作流注入当前阶段内的 Agent 执行序号。"""

        if execution_attempt < 1:
            raise ValueError("Agent 执行序号必须为正整数")
        self._run_attempt = execution_attempt - 1

    def run(
        self,
        task: AssessmentTaskView,
        submit: RiskPointReviewCommitter,
    ) -> None:
        """运行一次主 Agent；每项采信或打回立即进入权威状态。"""

        self.last_summary = asyncio.run(self._run(task, submit))

    async def _run(
        self,
        task: AssessmentTaskView,
        submit: RiskPointReviewCommitter,
    ) -> LiveEvidenceTracingSummary:
        risks = tuple(
            risk
            for risk in task.risk_points
            if risk.status == RiskPointStatus.PROVISIONALLY_CONFIRMED
        )
        if not risks:
            raise WorkflowStateError("证据溯源主 Agent 没有可复核的风险")
        with tool_context(
            task=task,
            risk_points=risks,
            case_library=self._case_library,
            rag_case_library=self._rag_case_library,
            submit=submit,
            actor=ACTOR,
            observe=self._observe,
            browsed_case_primary_categories=set(),
            browsed_case_secondary_categories=set(),
            case_source_access=CaseSourceAccess(),
            submitted_risk_point_ids=[],
        ) as context:
            self._observe(
                "agent",
                MAIN_AGENT_NAME,
                f"本次可复核 {len(risks)} 项风险。",
            )
            self._run_attempt += 1
            lifecycle = AgentRunLifecycle(
                MAIN_AGENT_NAME,
                40,
                self._run_attempt,
                self._observe,
            )
            lifecycle.start()
            agent = None
            reply = None
            try:
                agent = self._agent_factory(
                    name=MAIN_AGENT_NAME,
                    system_prompt=SYSTEM_PROMPT,
                    model=self._model(),
                    toolkit=Toolkit(tools=TOOLS),
                    middlewares=self._safe_middlewares(),
                    react_config=ReActConfig(max_iters=40),
                )
                reply = await agent.reply(workflow_message(risks))
            except BaseException as error:
                lifecycle.finish(
                    agent=agent,
                    reply=reply,
                    submission_count=len(context.submitted_risk_point_ids),
                    error=error,
                )
                raise
            else:
                lifecycle.finish(
                    agent=agent,
                    reply=reply,
                    submission_count=len(context.submitted_risk_point_ids),
                )
        await drain_async_client_cleanup()
        summary = LiveEvidenceTracingSummary(
            agent_name=MAIN_AGENT_NAME,
            visible_risk_point_ids=tuple(
                risk.risk_point_id for risk in risks
            ),
            submitted_risk_point_ids=tuple(context.submitted_risk_point_ids),
            response=message_text(reply),
        )
        self._observe(
            "agent",
            MAIN_AGENT_NAME,
            f"本次完成 {len(summary.submitted_risk_point_ids)} 项业务提交。",
        )
        return summary

    def _model(self) -> Any:
        return build_chat_model(self._config)

    def _safe_middlewares(self) -> list[Any]:
        return build_safe_middlewares(
            record_agent_conversation=self._record_agent_conversation,
            call_sequence=self._call_sequence,
            workflow_phase="evidence_tracing",
            observe=self._observe,
            tracing_middleware_factory=self._tracing_middleware_factory,
            tracing_failure_suffix="业务执行继续。",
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
