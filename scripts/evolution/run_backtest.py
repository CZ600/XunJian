"""回测装配与运行编排（真实批量模式）。

装配规则（spec"回测管线"）：任务钉死基准报告期（年报/样本披露年）、每 run
独立状态库与报告目录、run 记录标记回测性质并登记版本指纹（提示词源码、
先验表、量化模型元数据的 SHA-256 摘要）。运行复用正式执行路径
（``LiveAssessmentRunner`` / ``AssessmentTaskExecutor``），编排层不修改主线
代码。

真实批量模式：读选样清单（``select_samples`` 产出），批目录
``logs/agent-runs/<UTC>-backtest-batch-<ID>/`` 下每样本独立子 run，失败跳过
不中断批；``--ingest`` 时每成功 run 链式入账 结局核验→原因比对→复盘。
每子 run 经 :class:`_TraceAwareLiveRunner` 把运行追踪摘要事件落入
``<run_dir>/trace-events/<task_id>.jsonl``，与 Web 端运行追踪共享同一数据源
契约（ADR-0019），便于离线回溯单样本的调用/阶段过程。
真实运行调真实模型（真金白银），启动前先看 ``--help`` 与模块 runbook。

全量并行模式：
- ``--shard I/N``：按公司（证券代码）取模分片，多进程各跑一片，口径与
  ``scripts/indexing/batch_build_index.py`` 一致；
- ``--batch-dir <目录>``：显式固定批目录即断点续跑——子 run 已有
  ``summary.json`` 且 ``status == completed`` 的样本直接跳过（不重复耗
  token），有目录但未完成的中断残留改名 ``<run_name>.abandoned-<时间戳>``
  保留现场后重跑；中断后重跑同一条命令即续；
- 进度记录：``progress/shard-<I>.jsonl`` 每路进程追加事件（首行
  ``shard_plan`` 记录本路"需要跑的"清单，随后逐样本
  started/completed/failed/skipped），各路只写自己的文件，无跨进程写冲突；
  ``--progress <批目录>`` 只读聚合显示已完成/失败/待跑。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import secrets
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Protocol

from xunjianagent.workflow import AssessmentTaskExecutor, RiskHypothesisInput
from xunjianagent.workflow.types import AssessmentTaskView, WorkflowPhase

from scripts.evolution.store import (
    DEFAULT_EVOLUTION_DATABASE,
    REPO_ROOT,
    RUN_KIND_BACKTEST,
    RUN_KIND_BACKTEST_REHEARSAL,
)

# 向后兼容别名：第一期测试与文档引用本模块常量。
RUN_KIND_REHEARSAL = RUN_KIND_BACKTEST_REHEARSAL

DEFAULT_RUN_ROOT = REPO_ROOT / "logs" / "agent-runs"
DEFAULT_SELECTION_JSON = REPO_ROOT / "var" / "backtest-selection.json"
DEFAULT_LETTERS_CSV = (
    REPO_ROOT / "xunjianagent" / "LightGBM" / "data" / "问询函列表.csv"
)
DEFAULT_SAMPLES_CSV = (
    REPO_ROOT / "xunjianagent" / "LightGBM" / "data" / "train_samples_v6_clean.csv"
)
DEFAULT_CASE_DATABASE = REPO_ROOT / "results.sqlite3"

SUMMARY_FORMAT_VERSION = 1
_MAX_STEPS = 500

_RUNBOOK = """\
真实回测启动 runbook（前置与口径）：
  1. 建好公司信息库索引后，用 select_samples 生成选样清单：
     `uv run python -m scripts.evolution.select_samples --output var/backtest-selection.json`
     确认正式池非空；
  2. 小规模启动：正例 15-30 + 负例 10-15（spec 已知 trade-off），
     首批建议 --limit 1-3 先验证装配；
  3. 每个样本是一次完整 LLM 工作流，有真实成本，先确认 .env 模型端点；
  4. 装配改动后先跑 `xunjian --dev` 人工验证正式路径（docs/agents/development-e2e.md）；
  5. 宽松回测档（先验含"未来函"），数字只用于新旧版本相对比较。
"""


class SampleRunner(Protocol):
    """真实模式单样本执行器协议（``LiveAssessmentRunner`` 同构）。"""

    def create_task(
        self,
        *,
        company_code: str,
        company_name: str,
        risk_hypotheses: list[RiskHypothesisInput],
        benchmark_report_type: str = "年报",
        benchmark_year: int | None = None,
    ) -> AssessmentTaskView: ...

    def run(
        self,
        task_id: str,
        observe: Callable[[object], None],
        check_cancelled: Callable[[], None],
        *,
        target_phase: WorkflowPhase | None = None,
    ) -> AssessmentTaskView: ...


def collect_version_fingerprint(repo_root: Path = REPO_ROOT) -> dict[str, str]:
    """登记影响研判行为的工件指纹：提示词源码、先验表、量化模型元数据。

    记忆注入源 ``lessons.json`` 与全部 Skill 文件（SKILL.md 与
    references/*.md）随 memory-and-skill-evolution 一期纳入：两者都会改变
    进入模型的指令内容，必须在回测 run 记录中可见（Skill 文件此前是指纹
    盲区——Skill 改了而指纹不变，A/B 对比会失真）。lessons.json 尚未导出
    时跳过（注入零行为，与既有 targets 的缺失跳过一致）。
    """
    targets = {
        "prompt_risk_hypothesis": repo_root
        / "xunjianagent" / "risk_hypothesis" / "prompts.py",
        "prompt_risk_verification": repo_root
        / "xunjianagent" / "risk_verification" / "prompts.py",
        "prompt_evidence_tracing": repo_root
        / "xunjianagent" / "evidence_tracing" / "prompts.py",
        "prompt_report_generation": repo_root
        / "xunjianagent" / "report_generation" / "judgment_prompts.py",
        "risk_prior_csv": repo_root
        / "xunjianagent" / "risk_hypothesis" / "data" / "risk_prior.csv",
        "risk_prior_meta": repo_root
        / "xunjianagent" / "risk_hypothesis" / "data" / "risk_prior.meta.json",
        "lessons_json": repo_root
        / "xunjianagent" / "risk_hypothesis" / "data" / "lessons.json",
        "lightgbm_meta": repo_root
        / "xunjianagent" / "LightGBM" / "models" / "meta.json",
    }
    # Skill 文件动态枚举（键含仓库相对路径，排序保证跨运行稳定）。
    skills_root = repo_root / "xunjianagent" / "skills"
    if skills_root.is_dir():
        skill_files = sorted(skills_root.glob("*/SKILL.md")) + sorted(
            skills_root.glob("*/references/*.md"),
        )
        for path in skill_files:
            relative = path.relative_to(repo_root).as_posix()
            targets[f"skill:{relative}"] = path
    fingerprint: dict[str, str] = {}
    for name, path in targets.items():
        if not path.is_file():
            continue
        fingerprint[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return fingerprint


def _new_run_directory(run_root: Path) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    suffix = secrets.token_hex(4).upper()
    run_dir = run_root / f"{stamp}-backtest-{suffix}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def _new_batch_directory(run_root: Path) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    suffix = secrets.token_hex(4).upper()
    batch_dir = run_root / f"{stamp}-backtest-batch-{suffix}"
    batch_dir.mkdir(parents=True, exist_ok=False)
    return batch_dir


def load_company_names(letters_csv: Path) -> dict[str, str]:
    """从问询函列表取 证券代码 → 公司名（首次出现优先；缺失时调用方退回代码）。"""
    names: dict[str, str] = {}
    try:
        with open(letters_csv, encoding="utf-8-sig", newline="") as handle:
            for raw in csv.DictReader(handle):
                secucode = str(raw.get("证券代码") or "").strip()
                name = str(raw.get("公司名") or "").strip()
                if secucode and name and secucode not in names:
                    names[secucode] = name
    except OSError:
        return {}
    return names


def load_selection_entries(path: Path) -> list[dict[str, Any]]:
    """读选样清单 JSON 的 selected 数组（select_samples 产出）。"""
    report = json.loads(path.read_text(encoding="utf-8"))
    entries = report.get("selected") or []
    if not isinstance(entries, list):
        raise SystemExit(f"选样清单缺少 selected 数组：{path}")
    return entries


def _cost_from_run_database(state_database: Path) -> dict[str, Any]:
    """只读汇总单个 run 的 llm_run_metrics（调用数/token/耗时）。"""
    if not state_database.is_file():
        return {"model_calls": 0, "input_tokens": 0, "output_tokens": 0,
                "cache_creation_tokens": 0, "cache_read_tokens": 0,
                "model_seconds": 0.0, "wall_clock_seconds": 0.0}
    import sqlite3

    totals: dict[str, Any] = {
        "model_calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_creation_tokens": 0,
        "cache_read_tokens": 0,
        "model_seconds": 0.0,
        "wall_clock_seconds": 0.0,
    }
    with sqlite3.connect(f"file:{state_database}?mode=ro", uri=True) as connection:
        rows = connection.execute(
            """
            SELECT model_calls, input_tokens, output_tokens,
                   cache_creation_tokens, cache_read_tokens,
                   model_seconds, wall_clock_seconds
            FROM llm_run_metrics
            """,
        ).fetchall()
    for row in rows:
        for index, key in enumerate(totals):
            value = row[index]
            if value is not None:
                totals[key] = totals[key] + value
    for key in ("model_seconds", "wall_clock_seconds"):
        totals[key] = round(float(totals[key]), 3)
    return totals


def _noop_observe(_observation: object) -> None:
    return None


def _noop_check_cancelled() -> None:
    return None


def shard_selection(
    selection: list[dict[str, Any]],
    shard_index: int,
    shard_count: int,
) -> list[dict[str, Any]]:
    """按公司（证券代码）取模分片，口径与 batch_build_index 的 --shard 一致。

    分片按公司去重排序后的序号 mod N 判定，保证同一家公司的多个样本落在
    同一路进程（各样本独立子 run 目录本就互不影响，这只是让同公司样本
    不跨进程分散，便于按公司排查）。
    """
    companies = sorted({str(entry["secucode"]) for entry in selection})
    picked = {
        code for idx, code in enumerate(companies)
        if idx % shard_count == shard_index
    }
    return [e for e in selection if str(e["secucode"]) in picked]


def _append_progress(progress_path: Path, event: str, **fields: Any) -> None:
    """向本路进度 JSONL 追加一条事件（每路进程独占一个文件，无需加锁）。"""
    record = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "event": event,
        **fields,
    }
    with open(progress_path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _prepare_resume(run_dir: Path, run_name: str) -> dict[str, Any] | None:
    """断点续跑前置检查：已完成返回旧 summary，残留现场改名保留后重跑。

    目录存在且 ``summary.json`` 标记 ``completed`` 视为已完成（返回该
    summary 供批摘要沿用其成本口径）；目录存在但无完成摘要（上次进程在
    该样本上被中断/崩溃）时改名为 ``<run_name>.abandoned-<UTC>`` 保留排查
    现场，调用方随后正常新建目录重跑。
    """
    if not run_dir.exists():
        return None
    summary_path = run_dir / "summary.json"
    if summary_path.is_file():
        try:
            prior = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            prior = None
        if isinstance(prior, dict) and prior.get("status") == "completed":
            return prior
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir.rename(run_dir.with_name(f"{run_name}.abandoned-{stamp}"))
    return None


def summarize_progress(batch_dir: Path) -> dict[str, Any]:
    """只读聚合批目录进度：计划/已完成/失败/跳过/待跑（供 --progress 展示）。

    口径：计划 = 各分片 ``shard_plan`` 事件 items 的并集；已完成 = 批目录
    下子目录 ``summary.json`` 为 completed；失败 = 进度事件 failed 且无完成
    摘要；待跑 = 计划内其余样本。
    """
    planned: list[str] = []
    completed: set[str] = set()
    failed: set[str] = set()
    skipped: set[str] = set()
    progress_dir = batch_dir / "progress"
    if progress_dir.is_dir():
        for jsonl in sorted(progress_dir.glob("shard-*.jsonl")):
            for line in jsonl.read_text(encoding="utf-8").splitlines():
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                event = record.get("event")
                if event == "shard_plan":
                    for item in record.get("items") or []:
                        if item not in planned:
                            planned.append(item)
                elif event == "failed":
                    failed.add(record.get("run_name"))
                elif event == "skipped":
                    skipped.add(record.get("run_name"))
    for summary_path in batch_dir.glob("*/summary.json"):
        try:
            payload = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if payload.get("status") == "completed":
            completed.add(summary_path.parent.name)
    failed -= completed
    pending = [item for item in planned if item not in completed and item not in failed]
    return {
        "batch_dir": str(batch_dir),
        "planned": len(planned),
        "completed": len(completed),
        "failed": len(failed),
        "skipped_resumed": len(skipped & completed),
        "pending": pending,
        "failed_runs": sorted(failed),
    }


def _run_name(entry: dict[str, Any]) -> str:
    return f"{entry['secucode']}-{entry['fy']}"


def _status_counts(values: Any) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return counts


def _ingest_run(
    *,
    run_dir: Path,
    task_id: str,
    evolution_database: Path,
    samples_csv: Path,
    letters_csv: Path,
    case_database: Path,
) -> dict[str, Any]:
    """单个成功 run 的 结局核验→原因比对→复盘 链式入账。"""
    from scripts.evolution.outcome import run_outcome_collection
    from scripts.evolution.postmortem import run_postmortem
    from scripts.evolution.reason_diff import run_reason_diff
    from xunjianagent.workflow.storage import SQLiteWorkflowStorage

    state_database = run_dir / "workflow-state.sqlite3"
    outcome_report = run_outcome_collection(
        workflow_database=state_database,
        evolution_database=evolution_database,
        samples_csv=samples_csv,
        letters_csv=letters_csv,
        run_kind=RUN_KIND_BACKTEST,
    )
    view = SQLiteWorkflowStorage(state_database, read_only=True).get_task(task_id)
    diff_stats = run_reason_diff(
        view=view,
        case_database=case_database,
        evolution_database=evolution_database,
    )
    postmortem = run_postmortem(
        view=view,
        evolution_database=evolution_database,
        run_kind=RUN_KIND_BACKTEST,
    )
    return {
        "outcome": outcome_report[0] if outcome_report else None,
        "diff_stats": diff_stats,
        "postmortem_summary": postmortem.summary,
    }


def run_backtest_batch(
    *,
    selection: list[dict[str, Any]],
    run_root: Path,
    runner_factory: Callable[[str, Path], SampleRunner],
    company_names: dict[str, str] | None = None,
    limit: int | None = None,
    evolution_database: Path | None = None,
    samples_csv: Path = DEFAULT_SAMPLES_CSV,
    letters_csv: Path = DEFAULT_LETTERS_CSV,
    case_database: Path = DEFAULT_CASE_DATABASE,
    shard: tuple[int, int] | None = None,
    batch_dir: Path | None = None,
) -> dict[str, Any]:
    """批量编排真实回测：逐样本独立子 run，失败跳过，汇总批摘要。

    ``runner_factory(company_code, run_dir)`` 返回该样本的执行器（真实模式为
    指向子 run 目录的 ``LiveAssessmentRunner``；确定性测试注入脚本化桩）。

    ``shard=(I, N)`` 时只处理公司序号 mod N == I 的样本；``batch_dir``
    显式指定时复用该目录（断点续跑：已 completed 的子 run 跳过并沿用其
    成本记录，中断残留目录改名 abandoned 保留后重跑）。
    """
    entries = selection[:limit] if limit is not None else selection
    if shard is not None:
        entries = shard_selection(entries, shard[0], shard[1])
    names = company_names or {}
    if batch_dir is None:
        batch_dir = _new_batch_directory(run_root)
    else:
        batch_dir.mkdir(parents=True, exist_ok=True)
    progress_dir = batch_dir / "progress"
    progress_dir.mkdir(exist_ok=True)
    if shard is not None:
        progress_path = progress_dir / f"shard-{shard[0]}.jsonl"
        shard_label = f"{shard[0]}/{shard[1]}"
    else:
        progress_path = progress_dir / "shard-single.jsonl"
        shard_label = None
    fingerprint = collect_version_fingerprint()
    _append_progress(
        progress_path,
        "shard_plan",
        shard=shard_label,
        total_entries=len(entries),
        items=[_run_name(entry) for entry in entries],
    )
    runs: list[dict[str, Any]] = []
    completed = 0
    failed = 0
    skipped = 0

    for entry in entries:
        secucode = str(entry["secucode"])
        fy = int(entry["fy"])
        run_name = f"{secucode}-{fy}"
        run_dir = batch_dir / run_name

        prior = _prepare_resume(run_dir, run_name)
        if prior is not None:
            print(f"[回测] [跳过] {run_name}：已完成（断点续跑沿用）")
            _append_progress(
                progress_path, "skipped", run_name=run_name,
                reason="already_completed",
            )
            skipped += 1
            completed += 1
            runs.append(prior)
            continue

        run_dir.mkdir(parents=True, exist_ok=False)
        state_database = run_dir / "workflow-state.sqlite3"
        _append_progress(progress_path, "started", run_name=run_name)
        run_summary: dict[str, Any] = {
            "run_name": run_name,
            "secucode": secucode,
            "fy": fy,
            "label": entry.get("label"),
            "status": "completed",
            "task_id": None,
            "error": None,
        }
        try:
            runner = runner_factory(secucode, run_dir)
            task = runner.create_task(
                company_code=secucode,
                company_name=names.get(secucode, secucode),
                risk_hypotheses=[],
                benchmark_report_type="年报",
                benchmark_year=fy,
            )
            run_summary["task_id"] = task.task_id
            final = runner.run(
                task.task_id,
                _noop_observe,
                _noop_check_cancelled,
            )
            run_summary["final_phase"] = final.workflow_phase.value
            run_summary["hypothesis_status_counts"] = _status_counts(
                item.status.value for item in final.risk_hypotheses
            )
            run_summary["risk_point_status_counts"] = _status_counts(
                item.status.value for item in final.risk_points
            )
            completed += 1
        except Exception as error:  # noqa: BLE001 - 批处理需捕获一切失败继续
            run_summary["status"] = "failed"
            run_summary["error"] = f"{type(error).__name__}: {error}"
            failed += 1
        _append_progress(
            progress_path, run_summary["status"], run_name=run_name,
        )

        run_summary["cost"] = _cost_from_run_database(state_database)
        trace_event_file = (
            run_dir / "trace-events" / f"{run_summary['task_id']}.jsonl"
        )
        if run_summary["status"] == "completed" and trace_event_file.is_file():
            run_summary["trace_event_file"] = str(trace_event_file)
        if evolution_database is not None and run_summary["status"] == "completed":
            try:
                run_summary["ingest"] = _ingest_run(
                    run_dir=run_dir,
                    task_id=str(run_summary["task_id"]),
                    evolution_database=evolution_database,
                    samples_csv=samples_csv,
                    letters_csv=letters_csv,
                    case_database=case_database,
                )
            except Exception as error:  # noqa: BLE001 - 入账失败不毁批
                run_summary["ingest_error"] = f"{type(error).__name__}: {error}"
        (run_dir / "summary.json").write_text(
            json.dumps(
                {
                    "format_version": SUMMARY_FORMAT_VERSION,
                    "run_kind": RUN_KIND_BACKTEST,
                    **run_summary,
                    "version_fingerprint": fingerprint,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        runs.append(run_summary)

    cost_totals: dict[str, Any] = {
        "model_calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_creation_tokens": 0,
        "cache_read_tokens": 0,
        "model_seconds": 0.0,
        "wall_clock_seconds": 0.0,
    }
    for run_summary in runs:
        for key, value in run_summary["cost"].items():
            cost_totals[key] = cost_totals[key] + value
    for key in ("model_seconds", "wall_clock_seconds"):
        cost_totals[key] = round(float(cost_totals[key]), 3)

    if shard is not None:
        # 多分片共用同一批目录：各写各的分片摘要，避免互相覆盖；批级总览
        # 由 --progress 聚合进度 JSONL 与各子 run summary 得出。
        summary_name = f"batch-summary-shard-{shard[0]}.json"
    else:
        summary_name = "batch-summary.json"
    batch_summary: dict[str, Any] = {
        "format_version": SUMMARY_FORMAT_VERSION,
        "batch_id": batch_dir.name,
        "run_kind": RUN_KIND_BACKTEST,
        "caliber": "宽松回测（当前案例库与先验，先验含未来函；只用于相对比较）",
        "shard": shard_label,
        "selected": len(entries),
        "completed": completed,
        "failed": failed,
        "skipped_resumed": skipped,
        "cost_totals": cost_totals,
        "runs": runs,
        "version_fingerprint": fingerprint,
        "artifacts": {
            "batch_directory": str(batch_dir),
            "batch_summary": str(batch_dir / summary_name),
        },
    }
    (batch_dir / summary_name).write_text(
        json.dumps(batch_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return batch_summary


class _TraceAwareLiveRunner:
    """真实模式执行器包装：让每个回测子 run 保存自己的运行追踪事件文件。

    复用 :class:`LiveAssessmentRunner` 的 ``publish_trace_event`` 接缝（与
    ``RunManager`` 路径一致），把 trace 摘要事件经 :class:`TaskEventBroker`
    即时落盘到子 run 的 ``trace-events/<task_id>.jsonl``，使离线分析与 Web
    端运行追踪共享同一数据源契约（ADR-0019）。
    """

    def __init__(self, inner: Any, run_dir: Path) -> None:
        self._inner = inner
        self._run_dir = run_dir

    def create_task(
        self,
        **kwargs: Any,
    ) -> AssessmentTaskView:
        return self._inner.create_task(**kwargs)

    def run(
        self,
        task_id: str,
        observe: Callable[[object], None],
        check_cancelled: Callable[[], None],
        *,
        target_phase: WorkflowPhase | None = None,
    ) -> AssessmentTaskView:
        # 延迟导入轻量 broker / sink，保持真实模式才加载（同 _live_runner_factory。
        from xunjianagent.api.events import TaskEventBroker
        from xunjianagent.api.trace_event_log import (
            max_persisted_sequence,
            TraceEventLogSink,
        )

        run_id = self._run_dir.name
        trace_dir = self._run_dir / "trace-events"
        sink = TraceEventLogSink(task_id, trace_dir)

        def _publish(event_type: str, data: dict[str, Any]) -> None:
            broker.publish(
                task_id=task_id,
                run_id=run_id,
                event_type=event_type,
                data=data,
            )

        broker = TaskEventBroker(
            on_publish=sink,
            sequence_initializer=lambda _task: max_persisted_sequence(
                _task,
                trace_dir,
            ),
        )
        _publish("run.started", {"state": "running"})
        try:
            result = self._inner.run(
                task_id,
                observe,
                check_cancelled,
                target_phase=target_phase,
                publish_trace_event=_publish,
            )
        except Exception as error:  # noqa: BLE001 - 终态事件须反映失败
            _publish(
                "run.failed",
                {"state": "failed", "error_type": type(error).__name__},
            )
            raise
        _publish("run.succeeded", {"state": "succeeded"})
        return result


def _live_runner_factory() -> Callable[[str, Path], SampleRunner]:
    """真实模式执行器工厂：每样本构造指向独立子 run 目录的正式 Runner。

    返回的 :class:`_TraceAwareLiveRunner` 在正式执行器之上额外落盘各自的
    运行追踪事件文件（Web 端与离线分析共享同一数据源契约）。
    """
    from xunjianagent.api.execution import LiveAssessmentRunner
    from xunjianagent.api.settings import ApiSettings
    from xunjianagent.config import RuntimeConfig

    def factory(company_code: str, run_dir: Path) -> SampleRunner:
        settings = ApiSettings.from_env()
        settings = replace(
            settings,
            state_database=run_dir / "workflow-state.sqlite3",
            reports_directory=run_dir / "reports",
        )
        # RuntimeConfig.from_env 在缺失模型配置时抛 ValueError，工厂内即暴露。
        runner = LiveAssessmentRunner(
            settings,
            runtime_config=RuntimeConfig.from_env(),
        )
        return _TraceAwareLiveRunner(runner, run_dir)

    return factory


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="回测装配与运行编排（真实批量模式）",
        epilog=_RUNBOOK,
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--selection",
        type=Path,
        default=None,
        help="选样清单 JSON（select_samples 产出），进入真实批量模式（调真实模型）",
    )
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument(
        "--shard",
        default=None,
        help="按公司取模分片，格式 I/N（如 0/4）：只处理公司列表中序号 "
             "mod N == I 的公司。多进程各跑一片，配合 --batch-dir 共用批目录",
    )
    parser.add_argument(
        "--batch-dir",
        type=Path,
        default=None,
        help="显式指定批目录（断点续跑）：目录复用，已 completed 的子 run "
             "跳过不重跑，中断残留目录改名 abandoned 保留后重跑",
    )
    parser.add_argument(
        "--progress",
        type=Path,
        default=None,
        metavar="批目录",
        help="只读模式：聚合指定批目录的进度（计划/已完成/失败/待跑）后退出",
    )
    parser.add_argument(
        "--benchmark-year",
        type=int,
        default=None,
        help="任务的基准披露年（默认不固化，由执行层解析）",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="真实模式只跑前 N 个样本（首批试运行用）",
    )
    parser.add_argument(
        "--ingest",
        action="store_true",
        help="真实模式下对成功 run 链式入账 结局核验→原因比对→复盘",
    )
    parser.add_argument("--evolution-db", type=Path, default=DEFAULT_EVOLUTION_DATABASE)
    parser.add_argument("--samples-csv", type=Path, default=DEFAULT_SAMPLES_CSV)
    parser.add_argument("--letters-csv", type=Path, default=DEFAULT_LETTERS_CSV)
    parser.add_argument("--case-database", type=Path, default=DEFAULT_CASE_DATABASE)
    return parser


def _parse_shard(text: str) -> tuple[int, int] | None:
    """解析 ``I/N`` 分片参数；None 或格式非法时给出明确报错。"""
    matched = re.fullmatch(r"(\d+)/(\d+)", text.strip())
    if not matched:
        raise SystemExit(f"错误: --shard 格式应为 I/N，如 0/4（收到 {text!r}）")
    index, count = int(matched.group(1)), int(matched.group(2))
    if not 0 <= index < count:
        raise SystemExit(f"错误: 分片号 {index} 超出范围 0..{count - 1}")
    return index, count


def main() -> None:
    arguments = _parser().parse_args()
    if arguments.progress is not None:
        if not arguments.progress.is_dir():
            raise SystemExit(f"批目录不存在：{arguments.progress}")
        report = summarize_progress(arguments.progress)
        print(
            f"[进度] 批目录 {report['batch_dir']}：计划 {report['planned']}，"
            f"已完成 {report['completed']}（其中断点沿用 "
            f"{report['skipped_resumed']}），失败 {len(report['failed_runs'])}，"
            f"待跑 {len(report['pending'])}",
        )
        for run_name in report["failed_runs"]:
            print(f"[进度] ✗ 失败：{run_name}")
        for run_name in report["pending"][:10]:
            print(f"[进度] · 待跑：{run_name}")
        if len(report["pending"]) > 10:
            print(f"[进度] …… 其余 {len(report['pending']) - 10} 项待跑")
        return

    if arguments.selection is None:
        raise SystemExit(
            "未指定模式。--selection <清单.json> 进入真实批量模式。\n" + _RUNBOOK,
        )

    entries = load_selection_entries(arguments.selection)
    if not entries:
        raise SystemExit(
            f"选样清单为空：{arguments.selection}。先补建索引并重新选样。\n" + _RUNBOOK,
        )
    shard = _parse_shard(arguments.shard) if arguments.shard else None
    if shard is not None and arguments.batch_dir is None:
        raise SystemExit(
            "错误: --shard 需要同时指定 --batch-dir（多分片共用同一批目录，"
            "否则各分片各自新建批目录无法断点续跑）",
        )
    batch_summary = run_backtest_batch(
        selection=entries,
        run_root=arguments.run_root,
        runner_factory=_live_runner_factory(),
        company_names=load_company_names(arguments.letters_csv),
        limit=arguments.limit,
        evolution_database=arguments.evolution_db if arguments.ingest else None,
        samples_csv=arguments.samples_csv,
        letters_csv=arguments.letters_csv,
        case_database=arguments.case_database,
        shard=shard,
        batch_dir=arguments.batch_dir,
    )
    print(
        f"[回测] 批 {batch_summary['batch_id']}"
        + (f" 分片 {batch_summary['shard']}" if batch_summary["shard"] else "")
        + f"：入选 {batch_summary['selected']}，"
        f"完成 {batch_summary['completed']}（断点沿用 "
        f"{batch_summary['skipped_resumed']}），"
        f"失败 {batch_summary['failed']}",
    )
    print(f"[回测] 成本合计：{batch_summary['cost_totals']}")
    for run_summary in batch_summary["runs"]:
        mark = "✓" if run_summary["status"] == "completed" else "✗"
        suffix = (
            f" error={run_summary['error']}" if run_summary.get("error") else ""
        )
        print(f"[回测] {mark} {run_summary['run_name']}{suffix}")
    print(f"[回测] 批摘要已写入 {batch_summary['artifacts']['batch_summary']}")


if __name__ == "__main__":
    main()
