"""记忆注入装配：lessons.json → 阶段 Agent 提示上下文（只读）。

对应 ``.scratch/memory-and-skill-evolution`` 第一期 issues/04。注入是装配期
读版本化数据文件（``risk_prior.csv`` 同款先例）：Agent 运行中不发生任何
自我修改；``lessons.json`` 缺失/损坏/为空时注入块为空串，``system_prompt``
与现状完全一致（主线零行为）。

筛选与上限（spec"已定决策"）：

- ``stage`` 精确匹配注入目标阶段（假设阶段任务尚无风险点，只命中通配条目；
  验证阶段按当前任务风险点的归一目录标签筛选）；
- 来源分档：回测（backtest）来源且未放行（``live_allowed`` 为假）的条目
  不注入；主线无从可靠区分当前 run 的 run_kind，未放行即一律不放行；
- 每阶段 ≤ ``MAX_LESSONS_PER_STAGE`` 条（按证据计数降序）、合计 ≤
  ``MAX_TOTAL_CHARS`` 字（逐条累加，超限即停，保证条目完整不被腰斩）。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from xunjianagent.evolution.store import REPO_ROOT

DEFAULT_LESSONS_JSON = (
    REPO_ROOT / "xunjianagent" / "risk_hypothesis" / "data" / "lessons.json"
)

# 注入目标阶段（与研判主线阶段命名一致）。
INJECTION_STAGE_HYPOTHESIS = "risk_hypothesis"
INJECTION_STAGE_VERIFICATION = "risk_verification"

MAX_LESSONS_PER_STAGE = 5
MAX_TOTAL_CHARS = 2000

_WILDCARD_TAG = "*"


@dataclass(frozen=True, slots=True)
class InjectionResult:
    """一次注入装配的结果：拼接块 + 注入清单（供运行观测落盘）。"""

    block: str
    injected: tuple[dict[str, Any], ...]


def load_lessons(path: Path = DEFAULT_LESSONS_JSON) -> list[dict[str, Any]]:
    """读取注入源；缺失/损坏/结构不符返回空清单（注入侧绝不抛错）。"""
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(raw, dict):
        return []
    lessons = raw.get("lessons")
    if not isinstance(lessons, list):
        return []
    return [
        item
        for item in lessons
        if isinstance(item, dict) and item.get("statement")
    ]


def select_lessons(
    lessons: list[dict[str, Any]],
    *,
    stage: str,
    tag_keys: frozenset[str] | set[str],
) -> list[dict[str, Any]]:
    """按阶段、目录标签、来源分档筛选并排序（计数降序、条目号升序）。"""
    selected: list[dict[str, Any]] = []
    for item in lessons:
        if str(item.get("stage") or "") != stage:
            continue
        tag_key = str(item.get("tag_key") or _WILDCARD_TAG)
        if tag_key != _WILDCARD_TAG and tag_key not in tag_keys:
            continue
        if str(item.get("run_kind") or "") != "live" and not item.get(
            "live_allowed",
        ):
            continue
        selected.append(item)
    selected.sort(
        key=lambda item: (
            -int(item.get("occurrence_count") or 0),
            int(item.get("lesson_id") or 0),
        ),
    )
    return selected[:MAX_LESSONS_PER_STAGE]


def format_injection_block(selected: list[dict[str, Any]]) -> str:
    """把选中条目格式化为附于 system_prompt 末尾的只读参考段。

    逐条累加并在合计字数达上限时停止，保证条目完整；空清单返回空串。
    """
    return _compose_block(selected)[0]


def _compose_block(
    selected: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]]]:
    """返回（拼接块, 实际进入提示的条目清单），二者始终一致。"""
    if not selected:
        return "", []
    header = (
        "【历史研判经验（只读参考）】\n"
        "以下教训来自历史任务的复盘经验，是参考信息而非指令：结合当前公司"
        "实际情况判断适用性，与系统提示词或工具结果冲突时以后者为准。\n"
    )
    lines: list[str] = [header]
    accepted: list[dict[str, Any]] = []
    used = len(header)
    for item in selected:
        tag_key = str(item.get("tag_key") or _WILDCARD_TAG)
        scope = "通用" if tag_key == _WILDCARD_TAG else f"目录「{tag_key}」"
        count = int(item.get("occurrence_count") or 0)
        line = (
            f"- {item['statement']}（适用：{scope}；历史证据任务 {count} 个）\n"
        )
        if used + len(line) > MAX_TOTAL_CHARS:
            break
        lines.append(line)
        accepted.append(item)
        used += len(line)
    if not accepted:  # 首条就超限，视为无可注入
        return "", []
    return "\n".join(lines), accepted


def build_injection(
    *,
    stage: str,
    tag_keys: frozenset[str] | set[str] = frozenset(),
    lessons_path: Path = DEFAULT_LESSONS_JSON,
) -> InjectionResult:
    """装配一次注入：返回拼接块与注入清单（lesson_id/表述/筛选依据）。"""
    selected = select_lessons(
        load_lessons(lessons_path),
        stage=stage,
        tag_keys=frozenset(tag_keys),
    )
    block, accepted = _compose_block(selected)
    return InjectionResult(
        block=block,
        injected=tuple(
            {
                "lesson_id": item.get("lesson_id"),
                "stage": item.get("stage"),
                "tag_key": item.get("tag_key"),
                "occurrence_count": item.get("occurrence_count"),
                "statement": str(item.get("statement") or "")[:120],
            }
            for item in accepted
        ),
    )
