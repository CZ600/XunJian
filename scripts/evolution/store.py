"""自进化独立库存取（向后兼容门面）。

实现已提升至运行时包模块 ``xunjianagent/evolution/store.py``（第三期审查台
API 的消费层需要，见 ``.scratch/self-evolution/issues/08``）。本文件保留
既有 ``scripts.evolution.store`` 导入路径，全部符号再导出。
"""

from __future__ import annotations

from xunjianagent.evolution.store import (
    DEFAULT_EVOLUTION_DATABASE,
    REPO_ROOT,
    RUN_KIND_BACKTEST,
    RUN_KIND_BACKTEST_REHEARSAL,
    RUN_KIND_LIVE,
    WINDOW_CONSISTENT,
    WINDOW_MISMATCH,
    WINDOW_UNCHECKED,
    ExperiencePatternRow,
    EvolutionStore,
    LESSON_STATUSES,
    LESSON_STATUS_ACTIVE,
    LESSON_STATUS_DRAFT,
    LESSON_STATUS_REJECTED,
    LESSON_STATUS_RETIRED,
    LessonRow,
    PostmortemRow,
    PROPOSAL_STATUSES,
    PROPOSAL_STATUS_APPROVED,
    PROPOSAL_STATUS_APPLIED,
    PROPOSAL_STATUS_DRAFT,
    PROPOSAL_STATUS_REJECTED,
    PROPOSAL_STATUS_SUBMITTED,
    PROPOSAL_TYPES,
    PROPOSAL_TYPE_CATALOG,
    PROPOSAL_TYPE_DATA,
    PROPOSAL_TYPE_SEMANTIC,
    ReasonDiffRow,
    TaskOutcomeRow,
)

__all__ = [
    "DEFAULT_EVOLUTION_DATABASE",
    "REPO_ROOT",
    "RUN_KIND_BACKTEST",
    "RUN_KIND_BACKTEST_REHEARSAL",
    "RUN_KIND_LIVE",
    "WINDOW_CONSISTENT",
    "WINDOW_MISMATCH",
    "WINDOW_UNCHECKED",
    "ExperiencePatternRow",
    "EvolutionStore",
    "LESSON_STATUSES",
    "LESSON_STATUS_ACTIVE",
    "LESSON_STATUS_DRAFT",
    "LESSON_STATUS_REJECTED",
    "LESSON_STATUS_RETIRED",
    "LessonRow",
    "PostmortemRow",
    "PROPOSAL_STATUSES",
    "PROPOSAL_STATUS_APPROVED",
    "PROPOSAL_STATUS_APPLIED",
    "PROPOSAL_STATUS_DRAFT",
    "PROPOSAL_STATUS_REJECTED",
    "PROPOSAL_STATUS_SUBMITTED",
    "PROPOSAL_TYPES",
    "PROPOSAL_TYPE_CATALOG",
    "PROPOSAL_TYPE_DATA",
    "PROPOSAL_TYPE_SEMANTIC",
    "ReasonDiffRow",
    "TaskOutcomeRow",
]
