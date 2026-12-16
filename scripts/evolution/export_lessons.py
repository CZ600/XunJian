"""记忆导出器（回路第⑧步装配侧）：active lessons → 注入源 lessons.json。

对应 ``.scratch/memory-and-skill-evolution`` 第一期 issues/03。注入的唯一
数据源是 ``xunjianagent/risk_hypothesis/data/lessons.json``（进 git、进
版本指纹）；本导出器把审查台批准生效（active）的条目写出到该文件。

字节稳定：内容不含时间戳，由 active 集合与条目排序完全决定，重复导出
字节不变（git diff 友好；变更即代表注入集确实变化）。排序固定为
stage → tag_key → 计数降序 → lesson_id。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from scripts.evolution.store import (
    DEFAULT_EVOLUTION_DATABASE,
    LESSON_STATUS_ACTIVE,
    REPO_ROOT,
    EvolutionStore,
)

DEFAULT_LESSONS_JSON = (
    REPO_ROOT / "xunjianagent" / "risk_hypothesis" / "data" / "lessons.json"
)

# 导出的 schema 版本；注入侧格式演进时递增。
LESSONS_SCHEMA_VERSION = 1


def _export_item(lesson: dict[str, Any]) -> dict[str, Any]:
    """压缩为注入侧消费的字段（证据细节留在库内，文件保持精简）。"""
    return {
        "lesson_id": lesson["lesson_id"],
        "stage": lesson["stage"],
        "tag_key": lesson["tag_key"],
        "statement": lesson["statement"],
        "occurrence_count": lesson["evidence"].get("occurrence_count", 0),
        "run_kind": lesson["run_kind"],
        "live_allowed": lesson["live_allowed"],
    }


def active_lessons_payload(store: EvolutionStore) -> dict[str, Any]:
    """构造导出 payload；空集也保持合法结构（注入侧零条目即零行为）。"""
    items = [
        _export_item(lesson)
        for lesson in store.list_lessons(status=LESSON_STATUS_ACTIVE)
    ]
    items.sort(
        key=lambda item: (
            item["stage"],
            item["tag_key"],
            -int(item["occurrence_count"]),
            item["lesson_id"],
        ),
    )
    return {"version": LESSONS_SCHEMA_VERSION, "lessons": items}


def export_lessons(
    *,
    evolution_database: Path = DEFAULT_EVOLUTION_DATABASE,
    output_path: Path = DEFAULT_LESSONS_JSON,
) -> dict[str, Any]:
    """导出 active lessons 到注入源文件，返回可序列化运行报告。"""
    with EvolutionStore(evolution_database) as store:
        payload = active_lessons_payload(store)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(
        payload,
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    ) + "\n"
    output_path.write_text(content, encoding="utf-8")
    return {
        "exported": len(payload["lessons"]),
        "output_path": str(output_path),
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="记忆导出器：active lessons → lessons.json（注入源）",
    )
    parser.add_argument("--evolution-db", type=Path, default=DEFAULT_EVOLUTION_DATABASE)
    parser.add_argument("--output", type=Path, default=DEFAULT_LESSONS_JSON)
    return parser


def main() -> None:
    arguments = _parser().parse_args()
    report = export_lessons(
        evolution_database=arguments.evolution_db,
        output_path=arguments.output,
    )
    print(f"[导出] active 记忆条目 {report['exported']} 条 → {report['output_path']}")


if __name__ == "__main__":
    main()
