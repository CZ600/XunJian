"""MCP 工具的业务处理函数：语义与 ``api/routes/tasks.py`` 的 REST 路由
逐一对齐（prepare 校验、错误消息、状态组合顺序均照抄对应 handler）。

处理函数与 FastMCP 装配解耦：第一个参数是 ``McpRuntime``，便于在测试中
注入临时状态库与假 runner。
"""

from __future__ import annotations

import functools
from collections import Counter
from typing import TYPE_CHECKING, Any, Literal

from xunjianagent.api.run_manager import (
    TaskAlreadyRunningError,
    TaskNotRunningError,
)
from xunjianagent.api.settings import ApiConfigurationError
from xunjianagent.workflow import (
    ExecutionCondition,
    RiskHypothesisInput,
    WorkflowPhase,
    WorkflowStateError,
)

if TYPE_CHECKING:
    from xunjianagent.api.run_manager import RunSnapshot
    from xunjianagent.mcp_server.runtime import McpRuntime
    from xunjianagent.workflow import (
        AssessmentTaskSummaryView,
        AssessmentTaskView,
        RiskPointView,
    )


#: 基准报告期，取值与 ``api/schemas.CreateAssessmentTaskRequest`` 一致。
BenchmarkReportType = Literal["年报", "一季报", "半年报", "三季报"]

#: 状态计数展示顺序（与 workflow/types.py 的枚举定义一致）。
_HYPOTHESIS_STATUSES = ("pending", "processed", "discarded", "skipped")
_RISK_POINT_STATUSES = (
    "provisionally_confirmed",
    "accepted",
    "returned",
    "discarded",
)

#: 单个风险点结论文本进入报告摘要的最大长度；超出部分以省略号截断。
_CONCLUSION_MAX_CHARS = 2000


class McpToolError(RuntimeError):
    """可直达会话模型的工具失败消息。

    对应 REST 层的 4xx/409/503 语义：MCP 协议会把异常消息作为
    ``isError`` 文本返回，因此这里只携带面向模型的中文原因，不带堆栈。
    """


def with_tool_errors(func):
    """把工作流层异常翻译成 ``McpToolError``（消息与 REST 层一致）。"""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        # api.execution 导入链约 10 秒级（agentscope/torch），只在需要
        # 翻译 ExecutionUnavailableError 时才导入。
        from xunjianagent.api.execution import ExecutionUnavailableError

        try:
            return func(*args, **kwargs)
        except (
            WorkflowStateError,
            TaskAlreadyRunningError,
            TaskNotRunningError,
            ExecutionUnavailableError,
            ApiConfigurationError,
        ) as error:
            raise McpToolError(str(error) or type(error).__name__) from error
        except KeyError as error:
            detail = error.args[0] if error.args else ""
            raise McpToolError(f"资源不存在：{detail}") from error

    return wrapper


def _run_snapshot_dict(run: RunSnapshot) -> dict[str, Any]:
    return {
        "run_id": run.run_id,
        "task_id": run.task_id,
        "state": run.state,
        "requested_at": run.requested_at,
        "started_at": run.started_at,
        "finished_at": run.finished_at,
        "error_type": run.error_type,
        "error_message": run.error_message,
        "interruption_requested_at": run.interruption_requested_at,
        "interruption_reason": run.interruption_reason,
    }


def _summary_dict(task: AssessmentTaskSummaryView) -> dict[str, Any]:
    return {
        "task_id": task.task_id,
        "company_code": task.company_code,
        "company_name": task.company_name,
        "workflow_phase": str(task.workflow_phase),
        "execution_condition": str(task.execution_condition),
        "revision": task.revision,
        "archived_at": task.archived_at,
        "report_available": task.report_available,
        "benchmark_report_type": task.benchmark_report_type,
        "benchmark_year": task.benchmark_year,
        "risk_points": [
            {
                "risk_point_id": point.risk_point_id,
                "risk_type": point.risk_type,
                "status": str(point.status),
            }
            for point in task.risk_points
        ],
    }


def _count_by_status(items, statuses: tuple[str, ...]) -> dict[str, int]:
    counts = Counter(str(item.status) for item in items)
    return {
        "total": len(items),
        **{status: counts.get(status, 0) for status in statuses},
    }


def _report_available(task: AssessmentTaskView) -> bool:
    return (
        task.workflow_phase == WorkflowPhase.COMPLETED
        and task.comprehensive_judgment is not None
    )


@with_tool_errors
def create_assessment_task(
    runtime: McpRuntime,
    *,
    company_code: str,
    company_name: str,
    risk_hypotheses: list[dict[str, str]] | None = None,
    benchmark_report_type: BenchmarkReportType = "年报",
    benchmark_year: int | None = None,
) -> dict[str, Any]:
    """创建研判任务（只入库，不执行）。对齐 REST ``POST /assessment-tasks``。"""

    inputs: list[RiskHypothesisInput] = []
    items = risk_hypotheses or []
    if len(items) > 100:
        raise McpToolError("risk_hypotheses 数量不能超过 100 项")
    for item in items:
        if not isinstance(item, dict):
            raise McpToolError("risk_hypotheses 每项必须是含 hypothesis_id 与 description 的对象")
        hypothesis_id = str(item.get("hypothesis_id", "")).strip()
        description = str(item.get("description", "")).strip()
        if not hypothesis_id or not description:
            raise McpToolError(
                "risk_hypotheses 每项必须包含非空的 hypothesis_id 与 description",
            )
        inputs.append(
            RiskHypothesisInput(
                hypothesis_id=hypothesis_id,
                description=description,
            ),
        )
    task = runtime.executor.create_task(
        company_code=company_code,
        company_name=company_name,
        risk_hypotheses=inputs,
        benchmark_report_type=benchmark_report_type,
        benchmark_year=benchmark_year,
    )
    return {
        "task_id": task.task_id,
        "company_code": task.company_code,
        "company_name": task.company_name,
        "workflow_phase": str(task.workflow_phase),
        "execution_condition": str(task.execution_condition),
        "revision": task.revision,
        "guidance": "任务已创建但尚未执行；调用 start_assessment_run 开始研判。",
    }


@with_tool_errors
def start_assessment_run(runtime: McpRuntime, task_id: str) -> dict[str, Any]:
    """后台执行研判任务。对齐 REST ``POST /assessment-tasks/{id}/run``。"""

    def prepare() -> None:
        task = runtime.executor.get_task(task_id)
        if task.archived_at is not None:
            raise WorkflowStateError("已经归档的研判任务不能运行")
        if task.workflow_phase == WorkflowPhase.COMPLETED:
            raise WorkflowStateError("已经完成的研判任务不能再次运行")
        if task.execution_condition != ExecutionCondition.READY:
            raise WorkflowStateError(
                "只有 ready 状态的研判任务可以运行；"
                "可重试失败请使用 retry_assessment_task",
            )

    run = runtime.run_manager.start(task_id, prepare=prepare)
    return {
        "run": _run_snapshot_dict(run),
        "guidance": (
            "任务已进入后台队列；研判通常需要数分钟到数十分钟，"
            "请用 get_assessment_status 以 30~120 秒间隔轮询进度，"
            "不要反复调用。"
        ),
    }


@with_tool_errors
def retry_assessment_task(runtime: McpRuntime, task_id: str) -> dict[str, Any]:
    """恢复失败或进程重启遗留的研判任务。对齐 REST ``.../{id}/retry``。"""

    def prepare() -> None:
        task = runtime.executor.get_task(task_id)
        if task.archived_at is not None:
            raise WorkflowStateError("已经归档的研判任务不能重试")
        if task.execution_condition not in {
            ExecutionCondition.RETRYABLE_FAILURE,
            ExecutionCondition.RUNNING,
        }:
            raise WorkflowStateError(
                "只有 retryable_failure 状态或进程重启遗留的 "
                "running 状态研判任务可以重试",
            )

    run = runtime.run_manager.start(task_id, prepare=prepare)
    return {
        "run": _run_snapshot_dict(run),
        "guidance": "任务已重新排队；请用 get_assessment_status 轮询进度。",
    }


@with_tool_errors
def interrupt_assessment_task(
    runtime: McpRuntime,
    task_id: str,
    reason: str = "由 dsh 会话发起的研判任务中断",
) -> dict[str, Any]:
    """合作式中断研判任务（保留已提交进度）。对齐 REST ``.../{id}/interrupt``。"""

    if not reason.strip():
        raise McpToolError("reason 不能为空")
    runtime.executor.get_task(task_id)

    def persist_interruption() -> None:
        runtime.executor.interrupt(task_id, reason=reason)

    run = runtime.run_manager.interrupt(
        task_id,
        reason=reason,
        persist=persist_interruption,
    )
    return {
        "run": _run_snapshot_dict(run),
        "guidance": "已请求中断；任务会在最近安全点停止，已提交的进度会保留。",
    }


@with_tool_errors
def get_assessment_status(runtime: McpRuntime, task_id: str) -> dict[str, Any]:
    """组合业务权威状态与本进程运行快照。对齐 REST ``.../{id}/status``。

    先读进程内运行快照再读 SQLite 权威状态（与 REST handler 相同的顺序，
    保证观察到终态时业务状态必然包含本次运行的全部提交）。
    """

    run = runtime.run_manager.get(task_id)
    task = runtime.executor.get_task(task_id)
    result: dict[str, Any] = {
        "task_id": task.task_id,
        "workflow_phase": str(task.workflow_phase),
        "execution_condition": str(task.execution_condition),
        "revision": task.revision,
        "run": _run_snapshot_dict(run) if run is not None else None,
        "risk_hypotheses": _count_by_status(
            task.risk_hypotheses,
            _HYPOTHESIS_STATUSES,
        ),
        "risk_points": _count_by_status(task.risk_points, _RISK_POINT_STATUSES),
        "report_available": _report_available(task),
    }
    if run is None and task.execution_condition == ExecutionCondition.RUNNING:
        result["hint"] = (
            "业务状态为 running 但本进程没有运行记录：任务可能正由另一"
            "服务进程（Web UI/CLI）运行，或本服务进程重启过。若确认没有"
            "其他进程在运行，可用 retry_assessment_task 恢复。"
        )
    if result["report_available"]:
        result["guidance"] = "研判已完成；调用 get_assessment_report 获取报告。"
    return result


@with_tool_errors
def list_assessment_tasks(
    runtime: McpRuntime,
    archived: bool = False,
) -> dict[str, Any]:
    """列出研判任务概要。对齐 REST ``GET /assessment-tasks``。"""

    items = runtime.executor.list_task_summaries(archived=archived)
    return {"total": len(items), "items": [_summary_dict(task) for task in items]}


@with_tool_errors
def get_assessment_report(runtime: McpRuntime, task_id: str) -> str:
    """返回已完成任务的 Markdown 研判报告摘要。

    阶段 4 的产物落在结构化业务状态（综合研判 + 风险点结论），本工具
    从任务视图组装 Markdown 供会话模型直接引用；面向人类阅读的完整
    HTML 报告仍由 Web UI 的报告页提供。
    """

    task = runtime.executor.get_task(task_id)
    if not _report_available(task):
        raise WorkflowStateError("研判报告尚未生成")
    return _render_report_markdown(task)


def _render_report_markdown(task: AssessmentTaskView) -> str:
    """从任务视图组装 Markdown 报告摘要（综合研判 + 定量 + 风险点结论）。"""

    judgment = task.comprehensive_judgment
    lines: list[str] = [
        f"# 询鉴研判报告：{task.company_name}（{task.company_code}）",
        "",
        f"- 基准报告期：{task.benchmark_report_type} {task.benchmark_year or ''}".rstrip(),
        f"- 风险点：{len(task.risk_points)} 项",
    ]

    lines += [
        "",
        "## 综合研判",
        "",
        f"- 问询可能性：{judgment.inquiry_likelihood}",
        f"- 综合风险等级：{judgment.overall_risk_level}",
        f"- 量化一致性：{judgment.quantitative_consistency}",
        "",
        "### 研判理由",
        "",
        judgment.reasoning.strip() or "（无）",
    ]

    if task.quantitative_assessments:
        lines += ["", "## 定量评估", ""]
        for assessment in task.quantitative_assessments:
            benchmark = f"（{assessment.benchmark_date}）" if assessment.benchmark_date else ""
            lines.append(
                f"- {assessment.report_type}{benchmark}：问询概率 "
                f"{assessment.probability:.2%}，阈值 {assessment.threshold:.2%}，"
                f"预测 {assessment.prediction}",
            )
            features = assessment.top_features[:5]
            if features:
                rendered = "、".join(
                    f"{feature.cn_name or feature.feature}（增益 {feature.gain}）"
                    for feature in features
                )
                lines.append(f"  - 主要贡献特征：{rendered}")

    lines += ["", "## 风险点结论", ""]
    core_ids = set(judgment.core_risk_point_ids)
    for index, point in enumerate(task.risk_points, start=1):
        core_mark = "（核心风险点）" if point.risk_point_id in core_ids else ""
        lines.append(f"### {index}. [{point.risk_type or '未分类'}] {point.risk_point_id}{core_mark}")
        lines.append("")
        lines.append(f"- 状态：{point.status}")
        conclusion = _latest_conclusion(point)
        if conclusion is None:
            lines.append("- 暂无验证结论")
        else:
            lines.append("")
            lines.append(conclusion.overview.strip() or "（无概述）")
            lines.append("")
            lines.append(_clip(conclusion.conclusion.strip() or "（无结论）"))
        lines.append("")

    lines.append("---")
    lines.append(
        "以上为结构化研判结论摘要；完整排版报告（含引用明细）请通过"
        "询鉴 Web UI 的报告页查看。",
    )
    return "\n".join(lines)


def _latest_conclusion(point: RiskPointView):
    if not point.conclusions:
        return None
    return max(point.conclusions, key=lambda conclusion: conclusion.version)


def _clip(text: str, limit: int = _CONCLUSION_MAX_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "…"
