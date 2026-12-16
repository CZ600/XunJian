"""原因比对器：已采信风险点标签集合 ↔ 真实问询条目标签集合。

对应 ``.scratch/self-evolution/issues/05``。两侧统一经
``normalize_tag_name``（``xunjianagent/risk_hypothesis/risk_prior.py`` 的
权威归一）映射到目录标签归一键；归一后不在 54 条目录内的记为"未归类"，
单独计数，不强行映射（与 ``scripts/risk_prior/build_risk_prior.py`` 的
"TAG 命中仅认归一后在目录内的 secondary_type"口径一致）。
"""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from xunjianagent.risk_hypothesis.risk_prior import (
    normalize_tag_name,
    prior_table_path,
)
from xunjianagent.workflow.types import (
    AssessmentTaskView,
    RiskPointStatus,
)

from scripts.evolution.store import (
    DEFAULT_EVOLUTION_DATABASE,
    REPO_ROOT,
    ReasonDiffRow,
    EvolutionStore,
)

DEFAULT_CASE_DATABASE = REPO_ROOT / "results.sqlite3"

CATEGORY_HIT = "hit"
CATEGORY_MISS = "miss"
CATEGORY_FALSE_ALARM = "false_alarm"


@dataclass(frozen=True, slots=True)
class PredictedRisk:
    """预测侧一条已采信风险点的标签信息。"""

    risk_point_id: str
    risk_type: str
    tag_key: str
    classified: bool


@dataclass(frozen=True, slots=True)
class LetterEntry:
    """真实侧一条问询函条目（results 表一行）。

    ``document_id``/``row_index`` 保留案例库原始类型（document_id 为
    ``000038.SZ_2021_szse_<hex>`` 形式的字符串，历史构建批次亦可为整数）。
    """

    document_id: int | str
    row_index: int | str
    secondary_type: str
    tag_key: str
    classified: bool


def load_predicted_from_view(view: AssessmentTaskView) -> list[PredictedRisk]:
    """从任务视图提取已采信风险点的目录标签（含未归类标记）。"""
    predicted: list[PredictedRisk] = []
    for point in view.risk_points:
        if point.status is not RiskPointStatus.ACCEPTED:
            continue
        tag_key = normalize_tag_name(point.risk_type or "")
        predicted.append(
            PredictedRisk(
                risk_point_id=point.risk_point_id,
                risk_type=point.risk_type,
                tag_key=tag_key,
                classified=_is_catalog_tag(tag_key),
            ),
        )
    return predicted


def load_actual_letters(
    case_database: Path,
    *,
    secucode: str,
    benchmark_year: int,
) -> list[LetterEntry]:
    """读取该公司基准窗口相关问询函的全部条目。

    匹配规则：``documents.company_code`` 精确匹配，``letter_year`` 取
    ``[基准年, 基准年+1]``——年报披露于次年年初至年中，问询函的
    ``letter_year`` 绝大多数为基准年+1，含基准年用于防御边界样本。
    """
    query = (
        "SELECT d.document_id AS document_id, r.row_index AS row_index, "
        "r.secondary_type AS secondary_type "
        "FROM documents d JOIN results r ON r.document_id = d.document_id "
        "WHERE d.company_code = ? AND d.letter_year BETWEEN ? AND ?"
    )
    entries: list[LetterEntry] = []
    with sqlite3.connect(f"file:{case_database}?mode=ro", uri=True) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            query,
            (secucode, benchmark_year, benchmark_year + 1),
        ).fetchall()
    for row in rows:
        secondary_type = str(row["secondary_type"] or "").strip()
        tag_key = normalize_tag_name(secondary_type)
        entries.append(
            LetterEntry(
                document_id=row["document_id"],
                row_index=row["row_index"],
                secondary_type=secondary_type,
                tag_key=tag_key,
                classified=_is_catalog_tag(tag_key),
            ),
        )
    return entries


def _catalog_keys() -> frozenset[str]:
    """目录归一键集合（从先验表加载，即 54 条 TAG 的权威键空间）。"""
    keys: set[str] = set()
    with open(prior_table_path(), encoding="utf-8-sig", newline="") as handle:
        for raw in csv.DictReader(handle):
            if (raw.get("kind") or "").strip() == "tag":
                key = (raw.get("tag_key") or "").strip()
                if key:
                    keys.add(key)
    return frozenset(keys)


_CATALOG_CACHE: frozenset[str] | None = None


def _is_catalog_tag(tag_key: str) -> bool:
    global _CATALOG_CACHE
    if _CATALOG_CACHE is None:
        _CATALOG_CACHE = _catalog_keys()
    return tag_key in _CATALOG_CACHE


def diff_reasons(
    task_id: str,
    predicted: list[PredictedRisk],
    actual: list[LetterEntry],
) -> tuple[list[ReasonDiffRow], dict[str, object]]:
    """按目录标签归一键做命中/漏报/误报比对。

    返回 (差异行, 统计)。未归类的预测风险类型单独计入统计
    ``unclassified_predicted``，不参与三类比对。
    """
    predicted_by_key: dict[str, list[str]] = {}
    unclassified_predicted: list[str] = []
    for item in predicted:
        if not item.tag_key:
            continue
        if not item.classified:
            unclassified_predicted.append(item.risk_type)
            continue
        predicted_by_key.setdefault(item.tag_key, []).append(item.risk_point_id)

    actual_by_key: dict[str, list[dict[str, object]]] = {}
    for entry in actual:
        if not entry.tag_key or not entry.classified:
            continue
        actual_by_key.setdefault(entry.tag_key, []).append(
            {
                "document_id": entry.document_id,
                "row_index": entry.row_index,
                "secondary_type": entry.secondary_type,
            },
        )

    diffs: list[ReasonDiffRow] = []
    for tag_key in sorted(set(predicted_by_key) | set(actual_by_key)):
        in_predicted = tag_key in predicted_by_key
        in_actual = tag_key in actual_by_key
        if in_predicted and in_actual:
            category = CATEGORY_HIT
        elif in_actual:
            category = CATEGORY_MISS
        else:
            category = CATEGORY_FALSE_ALARM
        diffs.append(
            ReasonDiffRow(
                task_id=task_id,
                tag_key=tag_key,
                predicted=in_predicted,
                actual=in_actual,
                category=category,
                risk_point_ids=tuple(predicted_by_key.get(tag_key, ())),
                letter_refs=tuple(actual_by_key.get(tag_key, ())),
            ),
        )
    hit_count = sum(row.category == CATEGORY_HIT for row in diffs)
    miss_count = sum(row.category == CATEGORY_MISS for row in diffs)
    false_alarm_count = sum(row.category == CATEGORY_FALSE_ALARM for row in diffs)
    stats: dict[str, object] = {
        "hit": hit_count,
        "miss": miss_count,
        "false_alarm": false_alarm_count,
        "actual_tag_count": len(actual_by_key),
        "predicted_tag_count": len(predicted_by_key),
        "unclassified_predicted": sorted(set(unclassified_predicted)),
    }
    return diffs, stats


def run_reason_diff(
    *,
    view: AssessmentTaskView,
    case_database: Path,
    evolution_database: Path,
) -> dict[str, object]:
    """对单个任务执行比对并写入独立库，返回统计。"""
    predicted = load_predicted_from_view(view)
    actual = load_actual_letters(
        case_database,
        secucode=view.company_code,
        benchmark_year=int(view.benchmark_year or 0),
    )
    diffs, stats = diff_reasons(view.task_id, predicted, actual)
    with EvolutionStore(evolution_database) as store:
        store.record_reason_diffs(view.task_id, diffs)
    return stats


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="原因比对：已采信风险点标签 ↔ 真实问询条目标签",
    )
    parser.add_argument(
        "--workflow-db",
        type=Path,
        required=True,
        help="回测运行的隔离工作流状态库（只读）",
    )
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--case-database", type=Path, default=DEFAULT_CASE_DATABASE)
    parser.add_argument("--evolution-db", type=Path, default=DEFAULT_EVOLUTION_DATABASE)
    return parser


def main() -> None:
    arguments = _parser().parse_args()
    from xunjianagent.workflow.storage import SQLiteWorkflowStorage

    storage = SQLiteWorkflowStorage(arguments.workflow_db, read_only=True)
    view = storage.get_task(arguments.task_id)
    stats = run_reason_diff(
        view=view,
        case_database=arguments.case_database,
        evolution_database=arguments.evolution_db,
    )
    print(f"[比对] {view.task_id}：{json.dumps(stats, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
