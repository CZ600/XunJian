"""通过真实 AgentScope 模型运行风险假设阶段主 Agent。

仿 ``LiveRiskVerificationAgent``，含前置 LightGBM 确定性调用 + recovery 机制。
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from pathlib import Path
from time import perf_counter
from typing import Any, Literal

from agentscope.agent import Agent, ReActConfig
from agentscope.state import AgentState
from agentscope.tool import Toolkit

from xunjianagent.config import RuntimeConfig
from xunjianagent.agent_runtime import (
    AgentRunLifecycle,
    build_chat_model,
    build_safe_middlewares,
    drain_async_client_cleanup,
    emit_observation,
    message_text,
)
from xunjianagent.evolution.injection import (
    INJECTION_STAGE_HYPOTHESIS,
    build_injection,
)
from xunjianagent.middlewares import (
    CallSequenceAllocator,
    RawAgentRecordSink,
)
from xunjianagent.risk_hypothesis.prompts import (
    SYSTEM_PROMPT,
    subagent_system_prompt,
    workflow_message,
)
from xunjianagent.risk_hypothesis.tools import (
    READ_ONLY_TOOLS,
    SUBMISSION_TOOL_NAMES,
    build_tools,
)
from xunjianagent.risk_hypothesis.types import (
    ACTOR,
    AgentRunEvent,
    LgbmSignal,
    LiveRiskHypothesisSummary,
    MAIN_AGENT_NAME,
)
from xunjianagent.session_diagnostics import (
    observe_session_outcome,
    retry_guidance,
)
from xunjianagent.sources import TocIndexTool
from xunjianagent.session_diagnostics import observe_session_outcome
from xunjianagent.tools.context import (
    CompanyEntryAccess,
    RiskSourceAccess,
    tool_context,
)
from xunjianagent.workflow import (
    AssessmentTaskView,
    AgentStateRecovery,
    WorkflowStateError,
)

# 旧调用点仍可能传入 preview_skill；该历史 Skill 已不再挂载。
DEFAULT_PREVIEW_SKILL: Path | None = None
_CHECKPOINT_LABELS = {
    "business_submission": "业务提交",
    "agent_reply": "Agent 回复",
}
CheckpointSafePoint = Literal["business_submission", "agent_reply"]


class LiveRiskHypothesisAgent:
    """风险假设阶段主 Agent —— 自主生成风险假设。

    一次执行可产出多项风险假设，每条通过受控提交工具写入业务状态。
    内含前置 LightGBM 调用（编排②：只出信号，不出假设）。
    """

    agent_state_key = MAIN_AGENT_NAME

    def __init__(
        self,
        *,
        config: RuntimeConfig,
        toc_index_tool: TocIndexTool,
        preview_skill: Path | None = DEFAULT_PREVIEW_SKILL,
        observe: Callable[[AgentRunEvent], None] | None = None,
        record_agent_conversation: RawAgentRecordSink | None = None,
        call_sequence: CallSequenceAllocator | None = None,
        agent_factory: Callable[..., Any] = Agent,
        tracing_middleware_factory: Callable[[], Any] | None = None,
        lgbm_model_dir: Path | None = None,
        lgbm_feature_csv_path: Path | None = None,
    ) -> None:
        self._config = config
        self._toc_index_tool = toc_index_tool
        del preview_skill
        self._observe_callback = observe
        self._record_agent_conversation = record_agent_conversation
        self._call_sequence = call_sequence or CallSequenceAllocator()
        self._agent_factory = agent_factory
        self._tracing_middleware_factory = tracing_middleware_factory
        self._lgbm_model_dir = lgbm_model_dir
        self._lgbm_feature_csv_path = lgbm_feature_csv_path
        self.last_summary: LiveRiskHypothesisSummary | None = None
        self.agent_name = MAIN_AGENT_NAME
        # 上一轮零提交会话的根因;同实例重跑时转化为 workflow_message
        # 中的针对性引导,成功提交后清空。跨进程恢复时自然缺失。
        self._last_zero_submission_cause: str | None = None
        self._run_attempt = 0

    def set_execution_attempt(self, execution_attempt: int) -> None:
        """为工作流注入当前阶段内的 Agent 执行序号。"""

        if execution_attempt < 1:
            raise ValueError("Agent 执行序号必须为正整数")
        self._run_attempt = execution_attempt - 1

    # ---- 公开入口 ----

    def run(
        self,
        task: AssessmentTaskView,
        submit: Callable[[Any], AssessmentTaskView],
    ) -> None:
        """运行一次主 Agent；成功的单假设提交立即成为权威业务状态。"""
        self.last_summary = asyncio.run(self._run(task, submit))

    def run_with_recovery(
        self,
        task: AssessmentTaskView,
        submit: Callable[[Any], AssessmentTaskView],
        recovery: AgentStateRecovery,
    ) -> None:
        """恢复兼容快照；不可用时以权威业务状态重建本次现场。"""
        self.last_summary = asyncio.run(
            self._run(task, submit, recovery=recovery),
        )

    # ---- 核心运行逻辑 ----

    async def _run(
        self,
        task: AssessmentTaskView,
        submit: Callable[[Any], AssessmentTaskView],
        recovery: AgentStateRecovery | None = None,
    ) -> LiveRiskHypothesisSummary:
        # 1. 前置确定性调用：LightGBM（只出信号）+ 申万行业查表（只出归属）
        #    + 行业统计基准（行业归属之上的统计层，只出读数）
        lgbm_signal = self._prefetch_lgbm_signal(task.company_code)
        industry_signal = self._prefetch_industry_signal(task.company_code)
        industry_benchmark = self._prefetch_industry_benchmark(
            task.company_code,
            report_type=task.benchmark_report_type or "年报",
        )

        # 2. recovery 恢复
        agent_state, company_entry_access = self._restore_agent_state(recovery)
        agent_holder: dict[str, Any] = {}

        # 3. 提交包装（含 checkpoint 保存）
        def submit_and_checkpoint(
            submission: Any,
        ) -> AssessmentTaskView:
            persisted = submit(submission)
            agent = agent_holder.get("agent")
            if agent is not None:
                self._save_agent_state(
                    recovery,
                    agent.state,
                    safe_point="business_submission",
                    entry_access=company_entry_access,
                )
            return persisted

        # 4. 工具上下文注入
        with tool_context(
            task=task,
            # 首跑为空列表；中断恢复时携带已提交假设，供重建会话的
            # 防重复立项引导（workflow_message.existing_hypotheses）使用。
            risk_hypotheses=task.risk_hypotheses,
            toc_index=self._toc_index_tool,
            submit=submit_and_checkpoint,
            actor=ACTOR,
            agent_factory=self._agent_factory,
            model_factory=self._model,
            middlewares_factory=self._safe_middlewares,
            observe=self._observe,
            risk_source_access=RiskSourceAccess(risk_scoped=False),
            company_entry_access=company_entry_access,
            submitted_hypothesis_ids=[],
            phase_completion_submitted=False,
            subagent_tools=READ_ONLY_TOOLS,
            subagent_system_prompt=subagent_system_prompt,
            main_agent_name=MAIN_AGENT_NAME,
        ) as context:
            toolkit = Toolkit(tools=build_tools(), skills_or_loaders=[])
            self._observe(
                "subagent",
                "create_subagent",
                "名称、角色、任务和模型由主 Agent 调用时决定；不授予提交权。",
            )
            if lgbm_signal is not None:
                self._observe(
                    "agent",
                    MAIN_AGENT_NAME,
                    (
                        f"LightGBM 预测概率 {lgbm_signal.prob:.4f}，"
                        f"top features: {[f.get('cn_name', '') for f in lgbm_signal.top_features[1:10]]}"  # 排除最高风险的一项（因为一直是往期被问询加权值）
                    ),
                )
            else:
                self._observe(
                    "agent",
                    MAIN_AGENT_NAME,
                    "LightGBM 信号不可用，Agent 凭风险标签体系 + 公司信息库索引单路工作。",
                )
            if industry_signal is not None:
                self._observe(
                    "agent",
                    MAIN_AGENT_NAME,
                    (
                        f"行业背景：{industry_signal.industry_name}"
                        f"（申万一级 {industry_signal.sw_l1_code}，"
                        f"{industry_signal.source}）。"
                    ),
                )
            else:
                self._observe(
                    "agent",
                    MAIN_AGENT_NAME,
                    "行业背景信号不可用，规划按公司宏观资料单路进行。",
                )
            if industry_benchmark is not None:
                self._observe(
                    "agent",
                    MAIN_AGENT_NAME,
                    (
                        f"行业统计基准已注入：{industry_benchmark.industry_name}"
                        f"（{industry_benchmark.report_type}口径，"
                        f"样本公司 {industry_benchmark.company_n} 家），"
                        "数值型标签立项可对照行业中位数与四分位区间。"
                    ),
                )
            else:
                self._observe(
                    "agent",
                    MAIN_AGENT_NAME,
                    "行业统计基准不可用，异动判断按公司自身读数单路进行。",
                )
            self._observe(
                "agent",
                MAIN_AGENT_NAME,
                f"开始风险假设生成：公司 {task.company_code}。",
            )
            self._run_attempt += 1
            lifecycle = AgentRunLifecycle(
                MAIN_AGENT_NAME,
                50,
                self._run_attempt,
                self._observe,
            )
            lifecycle.start()
            agent = None
            reply = None
            try:
                # 记忆注入（只读参考）：任务开始前尚无风险点，只命中通配条目；
                # lessons.json 缺失时注入块为空串，system_prompt 与现状一致。
                memory_injection = build_injection(
                    stage=INJECTION_STAGE_HYPOTHESIS,
                )
                self._observe(
                    "memory",
                    "lessons_injected",
                    f"风险假设阶段注入记忆条目 {len(memory_injection.injected)} 条。",
                    {"lessons": [dict(item) for item in memory_injection.injected]},
                )
                agent = self._agent_factory(
                    name=MAIN_AGENT_NAME,
                    system_prompt=SYSTEM_PROMPT + memory_injection.block,
                    model=self._model(),
                    toolkit=toolkit,
                    middlewares=self._safe_middlewares(),
                    state=agent_state,
                    # 一级标签综合规划需留出宏观阅读、目录理解和提交预算。
                    react_config=ReActConfig(max_iters=50),
                )
                agent_holder["agent"] = agent
                reply = await agent.reply(
                    workflow_message(
                        task,
                        lgbm_signal,
                        industry_signal,
                        industry_benchmark,
                        retry_note=retry_guidance(
                            self._last_zero_submission_cause,
                        ),
                    ),
                )
                had_submissions = bool(
                    getattr(context, "submitted_hypothesis_ids", None),
                ) or bool(
                    getattr(context, "phase_completion_submitted", False),
                )
                zero_submission = observe_session_outcome(
                    reply,
                    agent.state,
                    had_submissions=had_submissions,
                    submission_tool_names=SUBMISSION_TOOL_NAMES,
                    agent_name=MAIN_AGENT_NAME,
                    emit=self._observe,
                )
                self._last_zero_submission_cause = (
                    zero_submission.cause if zero_submission is not None else None
                )
                has_entry_handles = company_entry_access.has_entries
                # 零提交会话按诊断分流:有提交尝试或实质阅读进展时保留现场
                # 供重跑续接(实测存在"读取→打回→修对提交"的跨轮自愈);
                # 纯死循环/文本逃逸不固化,避免失败痕迹恶化重试条件。
                if had_submissions or has_entry_handles or (
                    zero_submission is not None
                    and zero_submission.should_persist_state
                ):
                    self._save_agent_state(
                        recovery,
                        agent.state,
                        safe_point="agent_reply",
                        entry_access=company_entry_access,
                    )
            except BaseException as error:
                if agent is not None and company_entry_access.has_entries:
                    self._save_agent_state(
                        recovery,
                        agent.state,
                        safe_point="agent_reply",
                        entry_access=company_entry_access,
                    )
                lifecycle.finish(
                    agent=agent,
                    reply=reply,
                    submission_count=len(context.submitted_hypothesis_ids),
                    error=error,
                )
                raise
            else:
                lifecycle.finish(
                    agent=agent,
                    reply=reply,
                    submission_count=len(context.submitted_hypothesis_ids),
                )
        await drain_async_client_cleanup()

        summary = LiveRiskHypothesisSummary(
            agent_name=MAIN_AGENT_NAME,
            company_code=task.company_code,
            lgbm_prob=lgbm_signal.prob if lgbm_signal else None,
            submitted_hypothesis_ids=tuple(
                getattr(context, 'submitted_hypothesis_ids', [])
            ),
            response=message_text(reply),
        )
        self._observe(
            "agent",
            MAIN_AGENT_NAME,
            f"本次生成 {len(summary.submitted_hypothesis_ids)} 项风险假设。",
        )
        return summary

    # ---- LightGBM 前置调用（编排②） ----

    def _prefetch_lgbm_signal(
        self,
        company_code: str,
    ) -> LgbmSignal | None:
        """前置确定性调用：公司代码 → prob + top_features（不生成假设）。

        复用 ``inquiry_prediction.py`` 的底层函数，不重复造轮子。
        公司不在特征表时返回 None（单路降级，Agent 仍可凭清单+索引工作）。
        """
        started_at = perf_counter()
        if not self._lgbm_model_dir or not self._lgbm_feature_csv_path:
            self._observe(
                "lgbm",
                "lgbm_prefetch_skip",
                "LightGBM 路径未配置，跳过前置预测。",
                {"duration_seconds": perf_counter() - started_at},
            )
            return None

        # 读取特征表 + 加载模型 + 预测整体耗时较长，先发"开始"观测事件，
        # 避免前端运行追踪在十几秒内毫无动静而误以为卡住；完成/失败由后续观测收尾。
        self._observe(
            "lgbm",
            "lgbm_prefetch_started",
            "LightGBM 正在计算问询概率，请稍候。",
            {"company_code": company_code, "report_type": "年报"},
        )

        try:
            from xunjianagent.tools.inquiry_prediction import (
                _load_model,
                _select_feature_rows,
                _silence_lgbm_stdout,
                _annotate_top_features,
            )
            import pandas as pd

            df = pd.read_csv(
                str(self._lgbm_feature_csv_path),
                encoding="utf-8-sig",
            )
            rows = _select_feature_rows(
                df,
                company_code=company_code,
                report_type="年报",
            )
            if len(rows) == 0:
                self._observe(
                    "lgbm",
                    "lgbm_prefetch_no_data",
                    f"公司 {company_code} 不在特征表中，无法预测。",
                    {"duration_seconds": perf_counter() - started_at},
                )
                return None

            model = _load_model(
                self._lgbm_model_dir,
                self._lgbm_feature_csv_path,
            )
            with _silence_lgbm_stdout():
                result = model.predict(
                    rows,
                    validate=True,
                    max_nan_ratio=1.0,  # 单行预测必需的放宽
                    return_contrib=10,
                )

            if not result.get("ok"):
                self._observe(
                    "lgbm",
                    "lgbm_prefetch_fail",
                    f"预测失败：{result.get('errors', '未知错误')}",
                    {"duration_seconds": perf_counter() - started_at},
                )
                return None

            pred = result["predictions"][0]
            top_features = _annotate_top_features(
                result.get("top_features", []),
            )

            signal = LgbmSignal(
                prob=pred["prob"],
                pred=pred["pred"],
                threshold=pred["threshold"],
                top_features=top_features,
            )
            self._observe(
                "lgbm",
                "lgbm_prefetch_done",
                (
                    f"公司 {company_code} 预测概率 {signal.prob:.4f}，"
                    f"top-3: {[f.get('cn_name', '') for f in top_features[:3]]}"
                ),
                {
                    "company_code": company_code,
                    "probability": signal.prob,
                    "prediction": signal.pred,
                    "threshold": signal.threshold,
                    "top_features": top_features,
                    "duration_seconds": perf_counter() - started_at,
                },
            )
            return signal

        except Exception as error:
            self._observe(
                "lgbm",
                "lgbm_prefetch_error",
                f"前置预测异常：{type(error).__name__}: {error}",
                {
                    "error_type": type(error).__name__,
                    "error_message": str(error),
                    "duration_seconds": perf_counter() - started_at,
                },
            )
            return None

    # ---- 申万行业前置查表 ----

    def _prefetch_industry_signal(
        self,
        company_code: str,
    ):
        """前置确定性查表：公司代码 → 申万一级行业归属（不生成判断）。

        未命中返回 None（单路降级，规划仍可凭宏观资料进行）；
        表缺失/读表异常同样降级为 None 并观测，不阻塞 Agent。
        """
        from xunjianagent.risk_hypothesis.industry import (
            IndustryMappingError,
            find_industry,
        )

        started_at = perf_counter()
        try:
            signal = find_industry(company_code)
        except IndustryMappingError as error:
            self._observe(
                "industry",
                "industry_prefetch_error",
                f"行业查表异常：{error}",
                {"duration_seconds": perf_counter() - started_at},
            )
            return None
        if signal is None:
            self._observe(
                "industry",
                "industry_prefetch_no_data",
                f"公司 {company_code} 不在申万行业映射表中。",
                {"duration_seconds": perf_counter() - started_at},
            )
            return None
        self._observe(
            "industry",
            "industry_prefetch_done",
            (
                f"公司 {company_code} 所属行业：{signal.industry_name}"
                f"（申万一级 {signal.sw_l1_code}，{signal.source}）。"
            ),
            {
                "company_code": company_code,
                "industry_name": signal.industry_name,
                "sw_l1_code": signal.sw_l1_code,
                "source": signal.source,
                "quality": signal.quality,
                "duration_seconds": perf_counter() - started_at,
            },
        )
        return signal

    # ---- 行业统计基准前置查表 ----

    def _prefetch_industry_benchmark(
        self,
        company_code: str,
        report_type: str = "年报",
    ):
        """前置确定性查表：公司 → 所属行业统计基准（只出读数，不出判断）。

        行业归属未命中、基准表未覆盖该 (行业, 报告类型) 或读表异常时
        均降级为 None 并观测，不阻塞 Agent（规划仍可凭宏观资料进行）。
        """
        from xunjianagent.risk_hypothesis.industry_stats import (
            IndustryBenchmarkError,
            get_company_industry_benchmark,
        )

        started_at = perf_counter()
        try:
            benchmark = get_company_industry_benchmark(
                company_code,
                report_type,
            )
        except IndustryBenchmarkError as error:
            self._observe(
                "industry",
                "industry_benchmark_prefetch_error",
                f"行业统计基准查表异常：{error}",
                {"duration_seconds": perf_counter() - started_at},
            )
            return None
        if benchmark is None:
            self._observe(
                "industry",
                "industry_benchmark_prefetch_no_data",
                (
                    f"公司 {company_code} 无 {report_type} 口径的行业统计基准"
                    "（行业归属未命中或基准表未覆盖）。"
                ),
                {
                    "company_code": company_code,
                    "report_type": report_type,
                    "duration_seconds": perf_counter() - started_at,
                },
            )
            return None
        core = benchmark.core_metrics()
        self._observe(
            "industry",
            "industry_benchmark_prefetch_done",
            (
                f"行业统计基准就绪：{benchmark.industry_name}"
                f"（{report_type}口径，样本公司 {benchmark.company_n} 家，"
                f"核心指标 {len(core)} 项）。"
            ),
            {
                "company_code": company_code,
                "industry_name": benchmark.industry_name,
                "report_type": report_type,
                "company_n": benchmark.company_n,
                "metric_count": len(core),
                "core_metrics": [
                    {
                        "metric": stat.metric,
                        "cn_name": stat.cn_name,
                        "n": stat.n,
                        "median": stat.median,
                        "p25": stat.p25,
                        "p75": stat.p75,
                    }
                    for stat in core
                ],
                "duration_seconds": perf_counter() - started_at,
            },
        )
        return benchmark

    # ---- Recovery 支持 ----

    def _restore_agent_state(
        self,
        recovery: AgentStateRecovery | None,
    ) -> tuple[AgentState, CompanyEntryAccess]:
        if recovery is None or recovery.state_json is None:
            return AgentState(), CompanyEntryAccess()
        try:
            raw_state = json.loads(recovery.state_json)
            if not isinstance(raw_state, dict):
                raise ValueError("AgentState 快照必须是对象")
            state = AgentState.model_validate_json(recovery.state_json)
            middle_context = raw_state.get("middle_context")
            if not isinstance(middle_context, dict) or not isinstance(
                middle_context.get("company_entry_handle_registry"),
                dict,
            ):
                raise ValueError("AgentState 缺少公告条目句柄注册表")
            entry_access = CompanyEntryAccess.from_snapshot(
                middle_context["company_entry_handle_registry"],
            )
        except Exception as error:
            self._observe(
                "recovery",
                "business_state_fallback",
                (
                    "AgentState 快照无法读取"
                    f"（{type(error).__name__}），按权威业务状态重建。"
                ),
            )
            return AgentState(), CompanyEntryAccess()
        self._observe(
            "recovery",
            "agent_state_restored",
            (
                f"已恢复业务修订号 {recovery.business_revision} "
                "对应的 Agent 对话和执行现场。"
            ),
        )
        return state, entry_access

    def _save_agent_state(
        self,
        recovery: AgentStateRecovery | None,
        state: AgentState,
        *,
        safe_point: CheckpointSafePoint,
        entry_access: CompanyEntryAccess | None = None,
    ) -> None:
        if recovery is None:
            return
        safe_point_label = _CHECKPOINT_LABELS[safe_point]
        try:
            state_data = state.model_dump()
            if entry_access is not None:
                middle_context = state_data.setdefault("middle_context", {})
                assert isinstance(middle_context, dict)
                middle_context["company_entry_handle_registry"] = (
                    entry_access.snapshot()
                )
                state = AgentState.model_validate(state_data)
            revision = recovery.save(
                state.model_dump_json(),
                safe_point,
            )
        except Exception as error:
            self._observe(
                "checkpoint",
                "agent_state_save_failed",
                (
                    f"{safe_point_label}后快照保存失败"
                    f"（{type(error).__name__}），业务状态不受影响。"
                ),
            )
            return
        self._observe(
            "checkpoint",
            "agent_state_saved",
            f"{safe_point_label}后已保存业务修订号 {revision} 的快照。",
        )

    # ---- 内部辅助 ----

    def _model(self, model_name: str | None = None) -> Any:
        return build_chat_model(
            self._config,
            model_name=model_name,
        )

    def _safe_middlewares(self) -> list[Any]:
        return build_safe_middlewares(
            record_agent_conversation=self._record_agent_conversation,
            call_sequence=self._call_sequence,
            workflow_phase="risk_hypothesis",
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
    ) -> None:  # 用来向观测者传递实时状态，和程序本身的功能无关
        emit_observation(
            self._observe_callback,
            category,
            name,
            summary,
            details,
        )
