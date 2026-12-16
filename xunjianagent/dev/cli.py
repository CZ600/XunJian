"""唯一 ``xunjian`` 入口下的开发 E2E 模式。"""

from __future__ import annotations

from importlib import import_module
from io import TextIOBase
import logging
import os
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from time import monotonic
from typing import Any, TextIO, cast
from uuid import uuid4

from xunjianagent.api.execution import ExecutionUnavailableError, LiveAssessmentRunner
from xunjianagent.api.settings import ApiSettings
from xunjianagent.config import ConfigurationError, RuntimeConfig
from xunjianagent.dev.run_log import DevelopmentRunRecorder, sanitize_for_run
from xunjianagent.dev.stage_cases import StageCaseError, build_stage_case
from xunjianagent.dev.summary import DevelopmentRunSummary
from xunjianagent.dev.terminal import DevelopmentTerminal
from xunjianagent.runtime_observation import RuntimeObservation
from xunjianagent.workflow import (
    AssessmentTaskView,
    RiskHypothesisInput,
    WorkflowPhase,
)
from xunjianagent.workflow.storage import SQLiteWorkflowStorage


FIXED_COMPANY_CODE = "000036.SZ"
FIXED_COMPANY_NAME = "华联控股股份有限公司"
EXIT_OK = 0
EXIT_RUN_FAILURE = 1
EXIT_INPUT_ERROR = 2
EXIT_INTERRUPTED = 130


@dataclass(frozen=True, slots=True)
class DevCliOptions:
    stage: str = "all"
    output_dir: Path = Path("logs/agent-runs")
    info_db: Path | None = None
    case_database: Path | None = None
    source_state_database: Path | None = None
    task_id: str | None = None
    risks_file: Path | None = None
    company_code: str | None = None
    company_name: str | None = None
    benchmark_year: int | None = None


RunnerFactory = Callable[..., LiveAssessmentRunner]


def run_development_cli(
    options: DevCliOptions,
    config: RuntimeConfig | None = None,
    *,
    environment: Mapping[str, str] | None = None,
    output: TextIO | None = None,
    error_output: TextIO | None = None,
    runner_factory: RunnerFactory = LiveAssessmentRunner,
) -> int:
    """运行完整工作流或风险假设阶段，并生成隔离运行现场。"""

    stdout = output or sys.stdout
    stderr = error_output or sys.stderr
    _silence_development_console_logging()
    run_id = uuid4().hex[:8].upper()
    run_dir = _create_run_directory(options.output_dir, options.stage, run_id)
    reports = run_dir / "reports"
    events_path = run_dir / "events.jsonl"
    summary_path = run_dir / "summary.json"
    console_path = run_dir / "console.txt"
    state_database = run_dir / "workflow-state.sqlite3"
    try:
        console_output = console_path.open(
            "w",
            encoding="utf-8",
            newline="\n",
        )
    except OSError as error:
        print(f"输入错误：无法创建开发控制台文本：{error}", file=stderr, flush=True)
        return EXIT_INPUT_ERROR
    stderr = cast(TextIO, _MirroredTextIO(stderr, console_output))
    env = environment or os.environ
    known_secret = (
        config.api_key.get_secret_value()
        if config is not None
        else str(env.get("XUNJIAN_OPENAI_API_KEY", ""))
    )
    secrets = (known_secret,) if known_secret else ()
    terminal = DevelopmentTerminal(
        output=stdout,
        transcript=console_output,
        secrets=secrets,
    )
    summary = DevelopmentRunSummary(
        run_id=run_id,
        selected_stage=options.stage,
        model_name=config.model_name if config is not None else None,
        events_path=events_path,
        secrets=secrets,
    )

    def consume(event: dict[str, Any]) -> None:
        summary.consume(event)
        terminal.handle_event(event)

    try:
        recorder = DevelopmentRunRecorder(
            events_path,
            run_id=run_id,
            selected_stage=options.stage,
            secrets=secrets,
            warning_stream=stderr,
            on_event=consume,
        )
    except OSError as error:
        print(f"输入错误：无法创建开发运行日志：{error}", file=stderr, flush=True)
        console_output.close()
        return EXIT_INPUT_ERROR

    initial_task: AssessmentTaskView | None = None
    final_task: AssessmentTaskView | None = None
    state_storage: SQLiteWorkflowStorage | None = None
    started = monotonic()
    company_code = options.company_code or FIXED_COMPANY_CODE
    company_name = options.company_name or FIXED_COMPANY_NAME
    terminal.print("询鉴开发 E2E")
    terminal.print()
    terminal.print(_mode_line(options.stage))
    if options.stage in {"all", "risk-hypothesis"}:
        terminal.print(f"案例：{company_name} {company_code}")
        if options.benchmark_year is not None:
            terminal.print(f"基准披露年：{options.benchmark_year}")
    terminal.print(f"运行目录：{run_dir}")
    terminal.print()
    recorder.record_event(
        "cli_arguments_parsed",
        {
            "stage": options.stage,
            "output_directory": str(options.output_dir),
            "info_db": str(options.info_db) if options.info_db else None,
            "case_database": str(options.case_database) if options.case_database else None,
            "source_state_database": (
                str(options.source_state_database)
                if options.source_state_database
                else None
            ),
            "task_id": options.task_id,
            "risks_file": str(options.risks_file) if options.risks_file else None,
            "company_code": company_code,
            "company_name": company_name,
            "benchmark_year": options.benchmark_year,
        },
        category="cli",
    )

    try:
        # 由正式存储实现创建隔离库；CLI 不复制或直接编写数据库结构。
        state_storage = SQLiteWorkflowStorage(state_database)
        if config is None:
            config = RuntimeConfig.from_env(env)
            summary.model_name = config.model_name
        _validate_options(options)
        formal_settings = ApiSettings.from_env(env)
        settings = ApiSettings(
            host=formal_settings.host,
            port=formal_settings.port,
            state_database=state_database,
            reports_directory=reports,
            cors_origins=formal_settings.cors_origins,
            case_database=options.case_database or formal_settings.case_database,
            company_info_db=(
                options.info_db
                if options.info_db is not None
                else formal_settings.company_info_db
            ),
            agent_conversation_log_directory=run_dir / "agent-conversations",
        )
        runner = runner_factory(
            settings,
            runtime_config=config,
            record_agent_conversation=recorder.record_agent_conversation,
            company_info_db=(
                options.info_db
                if options.info_db is not None
                else formal_settings.company_info_db
            ),
        )
        recorder.record_event(
            "case_build_started",
            {"stage": options.stage},
            category="cli",
        )
        if options.stage in {"all", "risk-hypothesis"}:
            initial_task = runner.create_task(
                company_code=company_code,
                company_name=company_name,
                risk_hypotheses=[],
                benchmark_year=options.benchmark_year,
            )
        else:
            source_database = options.source_state_database or Path(
                "output/workflow-state.sqlite3",
            )
            custom_risks = (
                _load_risk_inputs(options.risks_file)
                if options.risks_file is not None
                else None
            )
            stage_case = build_stage_case(
                stage=options.stage,
                source_database=source_database,
                target_storage=state_storage,
                source_task_id=options.task_id,
                custom_risks=custom_risks,
            )
            initial_task = stage_case.isolated_task
            summary.case_source = str(stage_case.source_database)
            summary.source_task_id = stage_case.source_task.task_id
            terminal.print(f"源状态库：{stage_case.source_database}")
            terminal.print(f"源任务：{stage_case.source_task.task_id}")
            terminal.print(
                f"案例：{initial_task.company_name} {initial_task.company_code}",
            )
            terminal.print(f"隔离任务：{initial_task.task_id}")
            terminal.print()
        recorder.record_event(
            "case_built",
            {
                "source_task_id": summary.source_task_id,
                "isolated_task_id": initial_task.task_id,
                "initial_phase": initial_task.workflow_phase.value,
            },
            category="cli",
        )
        target = {
            "risk-hypothesis": WorkflowPhase.RISK_HYPOTHESIS,
            "risk-verification": WorkflowPhase.RISK_VERIFICATION,
            "evidence-tracing": WorkflowPhase.EVIDENCE_TRACING,
            "report-generation": WorkflowPhase.REPORT_GENERATION,
        }.get(options.stage)
        displayed_results: set[str] = set()
        stage_entries: dict[str, AssessmentTaskView] = {}
        pending_result_phase: str | None = None

        def observe(event: RuntimeObservation) -> None:
            nonlocal pending_result_phase
            if event.name == "workflow_stage_started" and pending_result_phase:
                try:
                    current = state_storage.get_task(initial_task.task_id)
                except Exception:
                    current = None
                if current is not None:
                    terminal.finish_agents(failed=False)
                    terminal.flush_transition()
                    _print_transition_result(
                        terminal,
                        pending_result_phase,
                        current,
                        previous=stage_entries.get(pending_result_phase),
                    )
                    displayed_results.add(pending_result_phase)
                    stage_entries.pop(pending_result_phase, None)
                pending_result_phase = None
            recorder.record_concise_observation(event)
            if event.name == "workflow_stage_started":
                phase = str(event.details.get("phase") or "")
                try:
                    stage_entries.setdefault(
                        phase,
                        state_storage.get_task(initial_task.task_id),
                    )
                except Exception:
                    pass
                return
            if event.name != "workflow_phase_changed":
                return
            phase = str(event.details.get("from") or "")
            pending_result_phase = phase

        final_task = runner.run(
            initial_task.task_id,
            observe,
            lambda: None,
            target_phase=target,
        )
        terminal.finish_agents(failed=False)
        terminal.flush_transition()
        recorder.record_event(
            "cli_completed",
            {"task_id": final_task.task_id, "final_phase": final_task.workflow_phase.value},
            category="cli",
        )
        _print_stage_result(
            terminal,
            options.stage,
            initial_task,
            final_task,
            displayed_results=displayed_results,
        )
        elapsed = monotonic() - started
        terminal.print()
        terminal.print(f"[运行完成] {_stage_label(options.stage)}  {_duration(elapsed)}")
        _print_artifact_paths(
            terminal,
            events_path,
            summary_path,
            console_path,
            state_database,
        )
        try:
            summary.write(
                summary_path,
                status="completed",
                exit_code=EXIT_OK,
                recorder_event_count=recorder.event_count,
                recorder_last_sequence=recorder.last_sequence,
                log_complete=recorder.log_complete,
                initial_task=initial_task,
                final_task=final_task,
            )
        except OSError as summary_error:
            print(
                f"警告：运行摘要写入失败：{summary_error}",
                file=stderr,
                flush=True,
            )
        return EXIT_OK
    except KeyboardInterrupt as error:
        recorder.record_exception("cli_interrupted", error, category="cli")
        terminal.finish_agents(failed=True, reason="运行被中断")
        print("[运行中断] 已直接停止。", file=stderr, flush=True)
        return EXIT_INTERRUPTED
    except (ConfigurationError, ValueError, FileNotFoundError, ExecutionUnavailableError, StageCaseError) as error:
        recorder.record_exception("cli_configuration_failed", error, category="cli")
        final_task = _reload_final_task(state_storage, initial_task, final_task)
        terminal.finish_agents(failed=True, reason=_safe_error(error, secrets))
        print(f"配置错误：{_safe_error(error, secrets)}", file=stderr, flush=True)
        _write_failure_summary(
            summary,
            summary_path,
            recorder,
            status="configuration_failed",
            exit_code=EXIT_INPUT_ERROR,
            initial_task=initial_task,
            final_task=final_task,
            error=error,
        )
        _print_artifact_paths(
            terminal,
            events_path,
            summary_path,
            console_path,
            state_database,
        )
        return EXIT_INPUT_ERROR
    except Exception as error:  # noqa: BLE001
        recorder.record_exception("cli_failed", error, category="cli")
        final_task = _reload_final_task(state_storage, initial_task, final_task)
        reason = _safe_error(error, secrets)
        terminal.finish_agents(failed=True, reason=reason)
        print(
            f"[运行失败] {_stage_label(options.stage)}  {type(error).__name__}：{reason}",
            file=stderr,
            flush=True,
        )
        _write_failure_summary(
            summary,
            summary_path,
            recorder,
            status="failed",
            exit_code=EXIT_RUN_FAILURE,
            initial_task=initial_task,
            final_task=final_task,
            error=error,
        )
        _print_artifact_paths(
            terminal,
            events_path,
            summary_path,
            console_path,
            state_database,
        )
        return EXIT_RUN_FAILURE
    finally:
        recorder.close()
        console_output.close()


def _validate_options(options: DevCliOptions) -> None:
    if options.stage not in {
        "all",
        "risk-hypothesis",
        "risk-verification",
        "evidence-tracing",
        "report-generation",
    }:
        raise ValueError(f"未知开发阶段：{options.stage}")
    if options.info_db is not None and not options.info_db.is_file():
        raise FileNotFoundError(f"公司信息库（MinerU全文库）不存在：{options.info_db}")
    if options.case_database is not None and not options.case_database.is_file():
        raise FileNotFoundError(f"历史案例库不存在：{options.case_database}")
    if options.risks_file is not None and not options.risks_file.is_file():
        raise FileNotFoundError(f"风险文件不存在：{options.risks_file}")
    if (options.company_code is None) != (options.company_name is None):
        raise ValueError("--company-code 与 --company-name 必须成对提供")
    if options.benchmark_year is not None and not (
        2000 <= options.benchmark_year <= 2100
    ):
        raise ValueError(f"基准披露年超出合理范围：{options.benchmark_year}")


def _load_risk_inputs(path: Path) -> tuple[RiskHypothesisInput, ...]:
    import json

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"风险文件不是合法 JSON：{error}") from error
    records = payload.get("risks") if isinstance(payload, dict) else None
    if not isinstance(records, list) or not records:
        raise ValueError("风险文件缺少非空的 risks 列表")
    risks: list[RiskHypothesisInput] = []
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"第 {index + 1} 项风险不是对象")
        hypothesis_id = record.get("hypothesis_id")
        description = record.get("description")
        if not hypothesis_id or not description:
            raise ValueError(
                f"第 {index + 1} 项风险假设缺少 hypothesis_id 或 description",
            )
        risks.append(RiskHypothesisInput(str(hypothesis_id), str(description)))
    return tuple(risks)


def _create_run_directory(root: Path, stage: str, run_id: str) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    candidate = root / f"{timestamp}-{stage}-{run_id}"
    candidate.mkdir(parents=True, exist_ok=False)
    return candidate


def _mode_line(stage: str) -> str:
    return "模式：完整工作流" if stage == "all" else f"模式：单阶段 / {_stage_label(stage)}"


def _stage_label(stage: str) -> str:
    return {
        "all": "完整工作流",
        "risk-hypothesis": "风险假设",
        "risk-verification": "风险验证",
        "evidence-tracing": "证据溯源",
        "report-generation": "报告生成",
    }.get(stage, stage)


def _print_stage_result(
    terminal: DevelopmentTerminal,
    selected_stage: str,
    initial: AssessmentTaskView,
    final: AssessmentTaskView,
    *,
    displayed_results: set[str],
) -> None:
    initial_phase = initial.workflow_phase.value
    if initial_phase not in displayed_results:
        _print_transition_result(terminal, initial_phase, final, previous=initial)


def _print_transition_result(
    terminal: DevelopmentTerminal,
    phase: str,
    task: AssessmentTaskView,
    *,
    previous: AssessmentTaskView | None,
) -> None:
    target = task.workflow_phase.value
    # 报告完成由正式 report_completed 事件统一显示；HTML 在查看/下载时按需生成。
    if phase == WorkflowPhase.REPORT_GENERATION.value:
        return
    terminal.print()
    terminal.print(
        f"[阶段结果] {_stage_label(phase.replace('_', '-'))}"
        f" → {_stage_label(target.replace('_', '-'))}",
    )
    if phase == WorkflowPhase.RISK_HYPOTHESIS.value:
        terminal.print(f"生成 {len(task.risk_hypotheses)} 条风险假设")
        return
    if phase == WorkflowPhase.RISK_VERIFICATION.value:
        previous_hypotheses = {
            item.hypothesis_id: item.status.value
            for item in previous.risk_hypotheses
        } if previous is not None else {}
        handled_hypotheses = sum(
            previous_hypotheses.get(item.hypothesis_id) != item.status.value
            for item in task.risk_hypotheses
        )
        previous_statuses = _previous_risk_statuses(previous)
        changed_risks = sum(
            previous_statuses.get(risk.risk_point_id) != risk.status.value
            for risk in task.risk_points
        )
        terminal.print(
            f"处置 {handled_hypotheses} 条风险假设，"
            f"形成或更新 {changed_risks} 个风险点",
        )
        return
    if phase == WorkflowPhase.EVIDENCE_TRACING.value:
        previous_statuses = _previous_risk_statuses(previous)
        reviewed = sum(
            previous_statuses.get(risk.risk_point_id) != risk.status.value
            for risk in task.risk_points
        )
        terminal.print(f"复核 {reviewed} 个风险点")


def _previous_risk_statuses(task: AssessmentTaskView | None) -> dict[str, str]:
    if task is None:
        return {}
    return {
        risk.risk_point_id: risk.status.value for risk in task.risk_points
    }
def _reload_final_task(
    storage: SQLiteWorkflowStorage | None,
    initial: AssessmentTaskView | None,
    current: AssessmentTaskView | None,
) -> AssessmentTaskView | None:
    """失败时尽量从隔离库恢复已经由正式流程提交的最终现场。"""

    if storage is None or initial is None:
        return current
    try:
        return storage.get_task(initial.task_id)
    except Exception:  # noqa: BLE001
        return current


def _print_artifact_paths(
    terminal: DevelopmentTerminal,
    events_path: Path,
    summary_path: Path,
    console_path: Path,
    state_database: Path,
) -> None:
    terminal.print(f"[事件日志] {events_path}")
    terminal.print(f"[运行摘要] {summary_path}")
    terminal.print(f"[控制台文本] {console_path}")
    terminal.print(f"[隔离状态] {state_database}")


def _write_failure_summary(
    summary: DevelopmentRunSummary,
    path: Path,
    recorder: DevelopmentRunRecorder,
    **kwargs: Any,
) -> None:
    try:
        summary.write(
            path,
            recorder_event_count=recorder.event_count,
            recorder_last_sequence=recorder.last_sequence,
            log_complete=recorder.log_complete,
            **kwargs,
        )
    except OSError:
        # 日志设施失败不改变正式工作流已经产生的业务结果。
        pass


def _safe_error(error: BaseException, secrets: tuple[str, ...]) -> str:
    value = sanitize_for_run(str(error), secrets)
    return str(value).replace("\r", " ").replace("\n", " ")


def _duration(seconds: float) -> str:
    minutes, remainder = divmod(seconds, 60)
    return f"{int(minutes)}m {remainder:.2f}s" if minutes >= 1 else f"{remainder:.2f}s"


def _silence_development_console_logging() -> None:
    """开发终端只呈现统一事件投影，详细运行信息进入 JSONL。"""

    logging.getLogger("xunjianagent").setLevel(logging.CRITICAL + 1)
    logging.getLogger("as").setLevel(logging.CRITICAL + 1)
    try:
        loguru_logger = import_module("loguru").logger
        loguru_logger.disable("agentscope")
        loguru_logger.disable("_agent")
        loguru_logger.remove()
    except (ImportError, AttributeError, ValueError):
        pass


class _MirroredTextIO(TextIOBase):
    """保留标准错误语义，同时把纯文本追加到本次控制台记录。"""

    def __init__(self, primary: TextIO, transcript: TextIO) -> None:
        self._primary = primary
        self._transcript = transcript

    def write(self, value: str) -> int:
        written = self._primary.write(value)
        self._transcript.write(value)
        return written

    def flush(self) -> None:
        self._primary.flush()
        self._transcript.flush()
