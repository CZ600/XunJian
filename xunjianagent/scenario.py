"""面向同步调用方的正式研判执行适配层。

本模块保留 ``run_assessment`` 这一便捷函数，但不再装配 Agent、工具或工作流。
所有正式行为均委托给 GUI/API 使用的 :class:`LiveAssessmentRunner`。
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from xunjianagent.api.execution import LiveAssessmentRunner
from xunjianagent.api.settings import ApiSettings
from xunjianagent.config import RuntimeConfig
from xunjianagent.dev.run_log import DevelopmentRunRecorder
from xunjianagent.risk_verification import AgentRunEvent
from xunjianagent.workflow import AssessmentTaskView, RiskHypothesisInput


def _noop_observe(_event: AgentRunEvent) -> None:
    """无观察回调时的默认实现。"""


def run_assessment(
    config: RuntimeConfig,
    *,
    company_code: str,
    company_name: str,
    risk_hypotheses: list[RiskHypothesisInput] | None = None,
    benchmark_report_type: str = "年报",
    benchmark_year: int | None = None,
    case_database_path: Path,
    state_database: Path,
    reports_directory: Path,
    info_db: Path | None = None,
    observations: DevelopmentRunRecorder | None = None,
    observe: Callable[[AgentRunEvent], None] | None = None,
    task_id: str | None = None,
) -> AssessmentTaskView:
    """通过正式系统执行路径新建或续跑研判任务。

    公司信息库（MinerU 全文库）由正式执行器按任务公司代码从库中装载。
    """

    effective_observe = observe or _noop_observe

    def recording_observe(event: AgentRunEvent) -> None:
        effective_observe(event)
        if observations is not None:
            observations.record_concise_observation(event)

    runner = LiveAssessmentRunner(
        ApiSettings(
            host="127.0.0.1",
            port=8000,
            state_database=state_database,
            reports_directory=reports_directory,
            cors_origins=(),
            case_database=case_database_path,
            agent_conversation_log_directory=(
                state_database.parent / "agent-conversations"
            ),
        ),
        runtime_config=config,
        record_agent_conversation=(
            observations.record_agent_conversation
            if observations is not None
            else None
        ),
        company_info_db=info_db,
    )
    if task_id is None:
        task = runner.create_task(
            company_code=company_code,
            company_name=company_name,
            risk_hypotheses=list(risk_hypotheses or []),
            benchmark_report_type=benchmark_report_type,
            benchmark_year=benchmark_year,
        )
        task_id = task.task_id
    return runner.run(task_id, recording_observe, lambda: None)
