"""自进化总结管线：live 结局采集 → 经验聚合 → 提案生成 → 记忆总结。

对应 ``.scratch/self-evolution`` 第二/三期补强与
``.scratch/memory-and-skill-evolution`` 第一期：控制台手动触发与每日自动
调度共用本入口。各步幂等（结局按任务覆写、聚合全量覆写、提案按键去重、
教训按模式键去重），重复运行安全：

1. ``live_outcomes``：扫描主线任务库，把观察窗口已关闭的 live 任务结局
   写入 ``task_outcomes``（静态快照过渡口径）；
2. ``aggregate``：全量重算 ``experience_patterns``；
3. ``proposals``：达阈值起草提案，``submit=True`` 时自动进入审查队列
   （批准/驳回仍留给审查台的人工门禁）；
4. ``summarize``：负向模式起草记忆条目（lesson）草稿，LLM 离线起草，
   结构字段由代码确定性派生；``draft → active`` 仍留给审查台。

注意：本模块复用 ``scripts/evolution`` 的离线管线实现（CSV 加载与聚合纯
函数），属于开发模式设施；frozen 分发下总结端点不可用时查询功能不受影响。
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scripts.evolution.aggregate import run_aggregation
from scripts.evolution.live_outcomes import run_live_outcome_collection
from scripts.evolution.proposals import GeneratorThresholds, run_proposal_generation
from scripts.evolution.summarize import run_lesson_summarization
from xunjianagent.evolution.store import DEFAULT_EVOLUTION_DATABASE, EvolutionStore

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WORKFLOW_DATABASE = REPO_ROOT / "var" / "workflow-state.sqlite3"
DEFAULT_SAMPLES_CSV = (
    REPO_ROOT / "xunjianagent" / "LightGBM" / "data" / "train_samples_v6_clean.csv"
)
DEFAULT_LETTERS_CSV = (
    REPO_ROOT / "xunjianagent" / "LightGBM" / "data" / "问询函列表.csv"
)

TRIGGERED_BY_MANUAL = "manual"
TRIGGERED_BY_DAILY = "daily"


def run_evolution_summary(
    *,
    evolution_database: Path = DEFAULT_EVOLUTION_DATABASE,
    workflow_database: Path = DEFAULT_WORKFLOW_DATABASE,
    samples_csv: Path = DEFAULT_SAMPLES_CSV,
    letters_csv: Path = DEFAULT_LETTERS_CSV,
    thresholds: GeneratorThresholds | None = None,
    submit: bool = True,
    triggered_by: str = TRIGGERED_BY_MANUAL,
) -> dict[str, Any]:
    """执行一次总结管线并落运行记录；单步失败整批记 failed 不中断其它数据。"""
    started_at = datetime.now(timezone.utc)
    report: dict[str, Any] = {
        "triggered_by": triggered_by,
        "steps": {},
    }
    status = "completed"
    try:
        report["steps"]["live_outcomes"] = run_live_outcome_collection(
            workflow_database=workflow_database,
            evolution_database=evolution_database,
            samples_csv=samples_csv,
            letters_csv=letters_csv,
        )
        report["steps"]["aggregate"] = run_aggregation(
            evolution_database=evolution_database,
        )
        report["steps"]["proposals"] = run_proposal_generation(
            evolution_database=evolution_database,
            thresholds=thresholds,
            submit=submit,
        )
        report["steps"]["summarize"] = run_lesson_summarization(
            evolution_database=evolution_database,
        )
    except Exception as error:  # noqa: BLE001 - 运行记录必须吞掉一切失败
        status = "failed"
        report["error"] = f"{type(error).__name__}: {error}"

    finished_at = datetime.now(timezone.utc)
    report["started_at"] = started_at.isoformat(timespec="seconds")
    report["finished_at"] = finished_at.isoformat(timespec="seconds")
    report["status"] = status
    with EvolutionStore(evolution_database) as store:
        run_id = store.record_pipeline_run(
            triggered_by=triggered_by,
            status=status,
            started_at=report["started_at"],
            finished_at=report["finished_at"],
            report=report,
        )
    report["run_id"] = run_id
    return report


def summarize_report(report: dict[str, Any]) -> dict[str, Any]:
    """把完整运行报告压成前端摘要（步数/状态/关键计数）。"""
    steps = report.get("steps", {})
    live = steps.get("live_outcomes") or {}
    aggregate = steps.get("aggregate") or {}
    proposals = steps.get("proposals") or {}
    summarize = steps.get("summarize") or {}
    return {
        "run_id": report.get("run_id"),
        "status": report.get("status"),
        "triggered_by": report.get("triggered_by"),
        "started_at": report.get("started_at"),
        "finished_at": report.get("finished_at"),
        "live_recorded": len(live.get("recorded", [])),
        "live_pending": len(live.get("pending", [])),
        "patterns_total": aggregate.get("patterns_total", 0),
        "proposals_created": len(proposals.get("created", [])),
        "lessons_created": len(summarize.get("created", [])),
        "error": report.get("error"),
    }
