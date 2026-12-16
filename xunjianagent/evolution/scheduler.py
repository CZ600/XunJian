"""自进化每日总结调度：服务运行期间按天补跑（启动即检查 + 每小时巡检）。

不依赖精确时刻的 cron：服务可能不是全天运行，因此采用 catch-up 语义——
启动时与每小时巡检"今天是否已有成功运行的总结"，没有就跑一次。停机
跨天的情况在下次启动时自动补上。

本模块只接收纯参数（不依赖 ``xunjianagent.api``），由应用装配层
（``app.py`` lifespan）用 ``ApiSettings`` 的取值启动，避免循环导入。
"""

from __future__ import annotations

import logging
import threading
from datetime import datetime, timezone
from pathlib import Path

from xunjianagent.evolution.pipeline import (
    TRIGGERED_BY_DAILY,
    run_evolution_summary,
)
from xunjianagent.evolution.store import EvolutionStore

logger = logging.getLogger(__name__)

# 巡检间隔（秒）：每小时确认一次"今天是否已总结"。
_CHECK_INTERVAL_SECONDS = 3600

# 启动宽限（秒）：服务刚起时先等一小段再补跑，避开短命进程与启动抖动。
_STARTUP_GRACE_SECONDS = 30


def should_run_today(
    evolution_database: Path,
    *,
    today: str | None = None,
) -> bool:
    """今天尚无成功的总结运行时返回 True（按 started_at 日期判断）。"""
    resolved_today = today or datetime.now(timezone.utc).date().isoformat()
    with EvolutionStore(evolution_database) as store:
        last_date = store.last_successful_pipeline_run_date()
    return last_date != resolved_today


def start_daily_summary_scheduler(
    *,
    evolution_database: Path,
    workflow_database: Path,
    enabled: bool = True,
) -> threading.Event:
    """启动每日总结调度线程，返回停止事件（lifespan 关闭时 set）。"""

    stop_event = threading.Event()

    def _tick() -> None:
        if not enabled:
            return
        try:
            if not should_run_today(evolution_database):
                return
            logger.info("[自进化] 每日总结启动（catch-up 检查）")
            report = run_evolution_summary(
                evolution_database=evolution_database,
                workflow_database=workflow_database,
                triggered_by=TRIGGERED_BY_DAILY,
            )
            logger.info(
                "[自进化] 每日总结完成：status=%s live=%s patterns=%s proposals=%s",
                report.get("status"),
                len(
                    (report.get("steps", {}).get("live_outcomes") or {}).get(
                        "recorded",
                        [],
                    ),
                ),
                (report.get("steps", {}).get("aggregate") or {}).get(
                    "patterns_total",
                ),
                len(
                    (report.get("steps", {}).get("proposals") or {}).get(
                        "created",
                        [],
                    ),
                ),
            )
        except Exception:  # noqa: BLE001 - 调度线程绝不能向外抛
            logger.exception("[自进化] 每日总结运行失败（下个小时会重试）")

    def _loop() -> None:
        # 启动宽限后再做第一次 catch-up 检查，之后每小时巡检。
        if stop_event.wait(_STARTUP_GRACE_SECONDS):
            return
        _tick()
        while not stop_event.wait(_CHECK_INTERVAL_SECONDS):
            _tick()

    thread = threading.Thread(
        target=_loop,
        name="evolution-daily-summary",
        daemon=True,
    )
    thread.start()
    return stop_event
