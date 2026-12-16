"""研判任务 REST 路由。"""

from fastapi import APIRouter, status

from xunjianagent.api.dependencies import (
    RunManagerDependency,
    TaskExecutorDependency,
)
from xunjianagent.api.schemas import (
    AssessmentTaskListResponse,
    AssessmentTaskResponse,
    AssessmentTaskStatusResponse,
    CreateAssessmentTaskRequest,
    InterruptAssessmentTaskRequest,
    TaskRunResponse,
)
from xunjianagent.api.serializers import serialize_run, serialize_task, serialize_task_summary
from xunjianagent.workflow import (
    ExecutionCondition,
    RiskHypothesisInput,
    WorkflowPhase,
    WorkflowStateError,
)


router = APIRouter(prefix="/assessment-tasks", tags=["assessment-tasks"])


@router.post(
    "",
    response_model=AssessmentTaskResponse,
    status_code=status.HTTP_201_CREATED,
    summary="创建研判任务",
)
def create_assessment_task(
    body: CreateAssessmentTaskRequest,
    executor: TaskExecutorDependency,
) -> AssessmentTaskResponse:
    """创建持久化任务；未提交风险时由风险假设 Agent 自主生成。"""

    task = executor.create_task(
        company_code=body.company_code,
        company_name=body.company_name,
        risk_hypotheses=[
            RiskHypothesisInput(
                hypothesis_id=item.hypothesis_id,
                description=item.description,
            )
            for item in body.risk_hypotheses
        ],
        benchmark_report_type=body.benchmark_report_type,
        benchmark_year=body.benchmark_year,
    )
    return serialize_task(task)


@router.get(
    "",
    response_model=AssessmentTaskListResponse,
    summary="列出研判任务",
)
def list_assessment_tasks(
    executor: TaskExecutorDependency,
    archived: bool = False,
) -> AssessmentTaskListResponse:
    """分别返回任务工作台或已归档合集中的持久化任务。"""

    items = [
        serialize_task_summary(task)
        for task in executor.list_task_summaries(archived=archived)
    ]
    return AssessmentTaskListResponse(items=items, total=len(items))


@router.get(
    "/{task_id}",
    response_model=AssessmentTaskResponse,
    summary="读取研判任务详情",
)
def get_assessment_task(
    task_id: str,
    executor: TaskExecutorDependency,
) -> AssessmentTaskResponse:
    """读取任务、风险、结论、引用和审计记录。"""

    return serialize_task(executor.get_task(task_id))


@router.post(
    "/{task_id}/archive",
    response_model=AssessmentTaskResponse,
    summary="归档研判任务",
)
def archive_assessment_task(
    task_id: str,
    executor: TaskExecutorDependency,
    run_manager: RunManagerDependency,
) -> AssessmentTaskResponse:
    """从任务工作台隐藏任务，同时保留全部持久化业务数据。"""

    return serialize_task(
        run_manager.archive(
            task_id,
            persist=lambda: executor.archive_task(task_id),
        ),
    )


@router.post(
    "/{task_id}/run",
    response_model=TaskRunResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="后台执行研判任务",
)
def run_assessment_task(
    task_id: str,
    executor: TaskExecutorDependency,
    run_manager: RunManagerDependency,
) -> TaskRunResponse:
    """对 ready 状态任务触发一次异步执行。"""

    def prepare() -> None:
        task = executor.get_task(task_id)
        if task.archived_at is not None:
            raise WorkflowStateError("已经归档的研判任务不能运行")
        if task.workflow_phase == WorkflowPhase.COMPLETED:
            raise WorkflowStateError("已经完成的研判任务不能再次运行")
        if task.execution_condition != ExecutionCondition.READY:
            raise WorkflowStateError(
                "只有 ready 状态的研判任务可以运行；"
                "可重试失败请使用 retry 接口",
            )

    prepare()
    return serialize_run(run_manager.start(task_id, prepare=prepare))


@router.post(
    "/{task_id}/retry",
    response_model=TaskRunResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="恢复失败或意外中断的研判任务",
)
def retry_assessment_task(
    task_id: str,
    executor: TaskExecutorDependency,
    run_manager: RunManagerDependency,
) -> TaskRunResponse:
    """保留已提交业务进度，重试失败或进程重启遗留的运行中任务。"""

    def prepare() -> None:
        task = executor.get_task(task_id)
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

    prepare()
    return serialize_run(run_manager.start(task_id, prepare=prepare))


@router.post(
    "/{task_id}/interrupt",
    response_model=TaskRunResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="合作式中断研判任务",
)
def interrupt_assessment_task(
    task_id: str,
    body: InterruptAssessmentTaskRequest,
    executor: TaskExecutorDependency,
    run_manager: RunManagerDependency,
) -> TaskRunResponse:
    """保留已提交进度，在最近安全点停止当前后台运行。"""

    executor.get_task(task_id)

    def persist_interruption() -> None:
        executor.interrupt(
            task_id,
            reason=body.reason,
        )

    run = run_manager.interrupt(
        task_id,
        reason=body.reason,
        persist=persist_interruption,
    )
    return serialize_run(run)


@router.get(
    "/{task_id}/status",
    response_model=AssessmentTaskStatusResponse,
    summary="读取研判任务运行状态",
)
def get_assessment_task_status(
    task_id: str,
    executor: TaskExecutorDependency,
    run_manager: RunManagerDependency,
) -> AssessmentTaskStatusResponse:
    """组合 SQLite 权威状态与当前进程最近一次运行记录。"""

    run = run_manager.get(task_id)
    # 先读取进程内运行快照，再读取 SQLite 权威状态。后台管理器只会在
    # Runner 返回后发布终态，因此一旦这里观察到终态，随后读取的业务
    # 状态必然已经包含本次运行的全部持久化提交。
    task = executor.get_task(task_id)
    return AssessmentTaskStatusResponse(
        task_id=task.task_id,
        workflow_phase=task.workflow_phase,
        execution_condition=task.execution_condition,
        revision=task.revision,
        run=serialize_run(run) if run is not None else None,
    )
