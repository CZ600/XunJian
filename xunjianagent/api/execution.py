"""正式询鉴工作流的延迟装配入口。"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from xunjianagent.api.agent_conversation_log import build_agent_conversation_sink
from xunjianagent.api.settings import ApiSettings
from xunjianagent.api.trace_bridge import TraceEventBridgeSink
from xunjianagent.api.trace_event_log import max_persisted_call_number
from xunjianagent.config import RuntimeConfig
from xunjianagent.metrics import (
    LlmMetricsCollector,
    TeeObserve,
    TeeSink,
    derive_env_label,
)
from xunjianagent.middlewares import CallSequenceAllocator, RawAgentRecordSink
from xunjianagent.runtime_observation import RuntimeObservation
from xunjianagent.workflow import (
    AssessmentTaskExecutor,
    AssessmentTaskView,
    RiskHypothesisInput,
    WorkflowPhase,
)
from xunjianagent.workflow.benchmark import build_benchmark_resolver
from xunjianagent.workflow.storage import SQLiteWorkflowStorage

logger = logging.getLogger(__name__)


class ExecutionUnavailableError(RuntimeError):
    """当前服务配置不足以启动真实工作流。"""


class LiveAssessmentRunner:
    """每次运行创建独立的正式 Agent 执行器。"""

    def __init__(
        self,
        settings: ApiSettings,
        *,
        runtime_config: RuntimeConfig | None = None,
        record_agent_conversation: RawAgentRecordSink | None = None,
        company_info_db: Path | None = None,
    ) -> None:
        self._settings = settings
        self._runtime_config = runtime_config
        self._record_agent_conversation = record_agent_conversation
        # 显式覆盖的公司信息库路径（CLI/测试注入）；None 时用 settings 配置。
        self._company_info_db = company_info_db

    def create_task(
        self,
        *,
        company_code: str,
        company_name: str,
        risk_hypotheses: list[RiskHypothesisInput],
        benchmark_report_type: str = "年报",
        benchmark_year: int | None = None,
    ) -> AssessmentTaskView:
        """通过正式装配创建任务，并由公司信息库解析基准报告期。"""

        self.validate()
        toc_index_tool = self._load_toc_index_tool(
            company_code,
            benchmark_year=benchmark_year,
        )
        if not risk_hypotheses and toc_index_tool is None:
            raise ExecutionUnavailableError(
                "未找到目标公司对应的公司信息库资料："
                f"{company_code}；自主生成模式需要公司公告数据，请先在 MinerU "
                "全文库中补充该公司数据并检查公司信息库配置。"
            )
        executor = self._build_executor(toc_index_tool=toc_index_tool)
        return executor.create_task(
            company_code=company_code,
            company_name=company_name,
            risk_hypotheses=risk_hypotheses,
            benchmark_report_type=benchmark_report_type,
            benchmark_year=benchmark_year,
        )

    def validate(self) -> None:
        """在进入后台前检查模型配置和只读数据源。

        公司信息库不作为全局启动前提；正式运行会在任意起始阶段按任务公司
        代码尝试装载。只有风险假设阶段缺少资料时才阻止执行。
        """

        try:
            self._get_runtime_config()
        except ValueError as error:
            raise ExecutionUnavailableError(str(error)) from error
        info_db = self._company_info_db or self._settings.company_info_db
        if not info_db.is_file():
            logger.warning(
                "公司信息库（MinerU全文库）不存在：%s；"
                "自主生成模式（空起步）任务将无法运行。",
                info_db,
            )
        if not self._settings.case_database.is_file():
            raise ExecutionUnavailableError(
                "历史案例库不存在，请检查 "
                "XUNJIAN_API_CASE_DATABASE",
            )
        try:
            self._build_executor()
        except Exception as error:
            raise ExecutionUnavailableError(
                "后台执行依赖初始化失败："
                f"{type(error).__name__}",
            ) from error

    def run(
        self,
        task_id: str,
        observe: Callable[[RuntimeObservation], None],
        check_cancelled: Callable[[], None],
        *,
        target_phase: WorkflowPhase | None = None,
        publish_trace_event: Callable[..., None] | None = None,
    ) -> AssessmentTaskView:
        """运行指定任务直到完成或首次离开目标阶段。

        无论任务从哪个阶段开始，均按 ``company_code`` 尝试加载公司信息库，
        保证完整运行与中途续跑的 Agent 工具能力一致。风险假设阶段缺少索引时
        无法自主生成假设，因此明确失败；其他阶段保持对旧任务的兼容运行。

        Args:
            publish_trace_event: 可选的运行追踪摘要事件发布器（kwargs 为
                ``event_type`` 与 ``data``），由 RunManager 绑定 task_id /
                run_id 与事件代理；为 ``None`` 时（如 CLI 路径）行为不变。
        """

        check_cancelled()
        self.validate()
        check_cancelled()
        task = SQLiteWorkflowStorage(
            self._settings.state_database,
        ).get_task(task_id)
        # 以任务基准披露年为锚装载资料窗口：窗口固定在基准时点（主年报 =
        # 基准披露年的年报 + 基准年/前一年全部其他公告），不随库内最新数据漂移。
        toc_index_tool = self._load_toc_index_tool(
            task.company_code,
            benchmark_year=task.benchmark_year,
        )
        if (
            task.workflow_phase == WorkflowPhase.RISK_HYPOTHESIS
            and toc_index_tool is None
        ):
            raise ExecutionUnavailableError(
                "未找到目标公司对应的公司信息库资料："
                f"{task.company_code}；自主生成模式需要公司公告数据，请在 "
                "MinerU 全文库中补充该公司数据并检查 "
                "XUNJIAN_API_COMPANY_INFO_DB。",
            )
        config = self._get_runtime_config()
        metrics_collector = LlmMetricsCollector(
            derive_env_label(config.base_url, config.model_name),
        )
        # 用 TeeObserve 包装 observe：原回调（前端 SSE）+ collector（重试聚合）双路。
        teed_observe = TeeObserve(observe, metrics_collector)
        start_monotonic = time.monotonic()
        executor = self._build_executor(
            toc_index_tool=toc_index_tool,
            observe=teed_observe,
            check_cancelled=check_cancelled,
            task_id=task_id,
            metrics_collector=metrics_collector,
            publish_trace_event=publish_trace_event,
        )
        try:
            if target_phase is not None:
                return executor.run_until_phase_exit(task_id, target_phase)
            return executor.run_to_completion(task_id)
        except Exception as error:
            # 阶段/任务级最终失败：注入 task_failure，便于测评统计失败率。
            metrics_collector.record_task_failure(type(error).__name__)
            raise
        finally:
            # 无论成功或失败，都把本次运行的指标落盘，便于测评分析。
            self._persist_llm_metrics(
                task_id,
                metrics_collector,
                wall_clock_seconds=time.monotonic() - start_monotonic,
            )
            self._persist_run_retries(task_id, metrics_collector)

    def _persist_run_retries(
        self,
        task_id: str,
        collector: LlmMetricsCollector,
    ) -> None:
        """把本次运行的重试/错误记录写入 ``agent_run_retries`` 表。

        与 ``_persist_llm_metrics`` 容错约定一致：落盘失败只记日志。
        """

        retry_records = collector.retry_snapshot()
        if not retry_records:
            return
        try:
            SQLiteWorkflowStorage(
                self._settings.state_database,
            ).save_run_retries(
                task_id=task_id,
                env_label=collector.env_label,
                retry_records=retry_records,
            )
        except Exception as error:
            logger.warning(
                "运行重试记录落盘失败（task_id=%s）：%s",
                task_id,
                error,
                exc_info=True,
            )

    def _persist_llm_metrics(
        self,
        task_id: str,
        collector: LlmMetricsCollector,
        *,
        wall_clock_seconds: float,
    ) -> None:
        """把本次运行的 LLM 指标写入 ``llm_run_metrics`` 表。

        与对话记录 sink 的容错约定一致：落盘失败只记日志，不影响业务结果
        （此时业务已经走完 try 块，此处只是后置的指标采集）。
        """

        snapshot = collector.snapshot()
        if not snapshot:
            return
        try:
            SQLiteWorkflowStorage(self._settings.state_database).save_llm_metrics(
                task_id=task_id,
                env_label=collector.env_label,
                agent_metrics=snapshot,
                wall_clock_seconds=wall_clock_seconds,
                workflow_phases=collector.workflow_phases,
            )
        except Exception as error:
            logger.warning(
                "LLM 指标落盘失败（task_id=%s）：%s",
                task_id,
                error,
                exc_info=True,
            )

    def _build_executor(
        self,
        *,
        toc_index_tool: Any | None = None,
        observe: Callable[[RuntimeObservation], None] | None = None,
        check_cancelled: Callable[[], None] | None = None,
        task_id: str | None = None,
        metrics_collector: LlmMetricsCollector | None = None,
        publish_trace_event: Callable[..., None] | None = None,
    ) -> AssessmentTaskExecutor:
        # 延迟导入 AgentScope 运行依赖，使 API 健康检查和任务读取不依赖
        # 模型客户端、MCP 或其他原生扩展是否已经正确安装。
        from xunjianagent.evidence_tracing import LiveEvidenceTracingAgent
        from xunjianagent.report_generation import LiveReportGenerationAgent
        from xunjianagent.risk_hypothesis import LiveRiskHypothesisAgent
        from xunjianagent.risk_verification import (
            LiveRiskVerificationAgent,
            RiskVerificationCoordinator,
        )
        from xunjianagent.risk_verification.agent import (
            LiveRiskVerificationAgent as LiveRiskVerificationWorker,
        )
        from xunjianagent.sources import CaseLibraryTool

        config = self._get_runtime_config()
        lgbm_model_dir = (
            Path(config.lgbm_model_dir) if config.lgbm_model_dir else None
        )
        lgbm_feature_csv_path = (
            Path(config.lgbm_feature_csv_path) if config.lgbm_feature_csv_path
            else None
        )
        quantitative_assessment_storage = SQLiteWorkflowStorage(
            self._settings.state_database,
        )
        # 即时落盘的 Agent 对话记录 sink：按 task_id 写 JSONL，崩溃前事件
        # 已 flush，便于排查失败任务。validate 预热路径（task_id=None）不落盘。
        record_sink = self._record_agent_conversation or (
            build_agent_conversation_sink(
                task_id,
                self._settings.agent_conversation_log_directory,
            )
        )
        # metrics_collector 与 record_sink 并联：明细落盘 + 指标聚合 +
        # 运行追踪摘要发布，互不影响。validate 预热路径（collector=None）
        # 只走明细 sink；publish_trace_event 为 None（如 CLI 路径）时不桥接。
        # 全部下游为 None 时保持 None：不挂对话记录中间件（原语义）。
        sinks = [
            record_sink,
            metrics_collector,
            (
                TraceEventBridgeSink(publish_trace_event)
                if publish_trace_event is not None
                else None
            ),
        ]
        active_sinks = [sink for sink in sinks if sink is not None]
        if not active_sinks:
            teed_sink = None
        elif len(active_sinks) == 1:
            teed_sink = active_sinks[0]
        else:
            teed_sink = TeeSink(active_sinks)
        call_sequence = CallSequenceAllocator(
            initial_value=(
                max_persisted_call_number(
                    task_id,
                    self._settings.trace_event_log_directory,
                )
                if task_id is not None
                else 0
            ),
        )
        # 保留公开 runner 的替换接缝，便于离线/契约测试注入轻量 runner；
        # 正式实现使用协调器把该接缝扩展为单 Agent 或分组并行。
        legacy_risk_verification_runner = LiveRiskVerificationAgent(
            config=config,
            toc_index_tool=toc_index_tool,
            observe=observe,
            record_agent_conversation=teed_sink,
            call_sequence=call_sequence,
            lgbm_model_dir=lgbm_model_dir,
            lgbm_feature_csv_path=lgbm_feature_csv_path,
            save_quantitative_assessment=(
                quantitative_assessment_storage.save_quantitative_assessment
            ),
        )
        if isinstance(
            legacy_risk_verification_runner,
            LiveRiskVerificationWorker,
        ):
            risk_verification_agent = RiskVerificationCoordinator(
                config=config,
                toc_index_tool=toc_index_tool,
                observe=observe,
                record_agent_conversation=teed_sink,
                call_sequence=call_sequence,
                lgbm_model_dir=lgbm_model_dir,
                lgbm_feature_csv_path=lgbm_feature_csv_path,
                save_quantitative_assessment=(
                    quantitative_assessment_storage.save_quantitative_assessment
                ),
                load_task=quantitative_assessment_storage.get_task,
                prepare_recovery=(
                    lambda task_id, agent_state_key: (
                        quantitative_assessment_storage.prepare_agent_state_recovery(
                            task_id=task_id,
                            agent_state_key=agent_state_key,
                        )
                    )
                ),
            )
        else:
            risk_verification_agent = legacy_risk_verification_runner
        quantitative_assessment_prefetch = getattr(
            risk_verification_agent,
            "prefetch_quantitative_assessment",
            None,
        )
        return AssessmentTaskExecutor(
            state_database=self._settings.state_database,
            reports_directory=self._settings.reports_directory,
            risk_hypothesis_runner=(
                LiveRiskHypothesisAgent(
                    config=config,
                    toc_index_tool=toc_index_tool,
                    observe=observe,
                    record_agent_conversation=teed_sink,
                    call_sequence=call_sequence,
                    lgbm_model_dir=lgbm_model_dir,
                    lgbm_feature_csv_path=lgbm_feature_csv_path,
                )
                if toc_index_tool is not None
                else None
            ),
            risk_verification_runner=risk_verification_agent,
            quantitative_assessment_prefetch=quantitative_assessment_prefetch,
            evidence_tracing_runner=LiveEvidenceTracingAgent(
                config=config,
                case_library=CaseLibraryTool(self._settings.case_database),
                rag_case_library=self._build_rag_case_library(observe),
                observe=observe,
                record_agent_conversation=teed_sink,
                call_sequence=call_sequence,
            ),
            report_generation_runner=LiveReportGenerationAgent(
                config=config,
                observe=observe,
                record_agent_conversation=teed_sink,
                call_sequence=call_sequence,
            ),
            observe=observe,
            check_cancelled=check_cancelled,
            benchmark_resolver=(
                build_benchmark_resolver(toc_index_tool)
                if toc_index_tool is not None
                else None
            ),
            workflow_phase_callback=(
                metrics_collector.set_workflow_phase
                if metrics_collector is not None
                else None
            ),
            agent_max_idle_attempts=config.agent_max_idle_attempts,
        )

    def _get_runtime_config(self) -> RuntimeConfig:
        return self._runtime_config or RuntimeConfig.from_env()

    def _build_rag_case_library(
        self,
        observe: Callable[[RuntimeObservation], None] | None,
    ) -> Any | None:
        """按配置构建 RAG 案例检索库；browse 后端或索引缺失时降级为 None。

        索引目录缺失不视为错误：工具层会引导 Agent 回退分类浏览。
        """

        if self._settings.case_search_backend != "rag":
            return None
        from xunjianagent.sources.rag_cases import RagCaseLibraryTool

        try:
            return RagCaseLibraryTool(
                self._settings.case_index_directory,
                model_path=self._settings.rag_model_path,
            )
        except FileNotFoundError as error:
            if observe is not None:
                observe(
                    RuntimeObservation(
                        category="tool",
                        name="rag_case_library",
                        summary="RAG 案例检索索引不可用，证据溯源降级为分类浏览。",
                        details={"fallback": "browse", "reason": str(error)},
                    ),
                )
            return None

    def _load_toc_index_tool(
        self,
        company_code: str,
        *,
        benchmark_year: int | None = None,
    ) -> Any | None:
        """从 MinerU 全文库按公司装载公司信息库；公司无资料（或库缺失）返回 None。

        库文件缺失时仅返回 None（由调用方按"公司无资料"处理并给出明确错误）；
        库结构不符契约时抛 ``ExecutionUnavailableError``（配置错误应显式失败，
        而非伪装成"公司无资料"）。
        """
        from xunjianagent.sources import TocIndexTool
        from xunjianagent.sources.mineru_db import MineruSchemaError

        info_db = self._company_info_db or self._settings.company_info_db
        if not info_db.is_file():
            return None
        try:
            tool = TocIndexTool.from_sqlite(
                info_db,
                company_code=company_code,
                anchor_year=benchmark_year,
            )
        except MineruSchemaError as error:
            raise ExecutionUnavailableError(str(error)) from error
        if not tool.list_doc_types(company_code):
            return None
        return tool
