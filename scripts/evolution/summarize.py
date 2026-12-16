"""记忆总结步（回路第⑦步起草侧）：经验模式 → lesson 草稿。

对应 ``.scratch/memory-and-skill-evolution`` 第一期 issues/02。从
``experience_patterns`` 筛选负向模式，LLM 离线起草一句式教训表述；
``pattern_key``/``stage``/``tag_key``/计数等结构字段全部由代码从模式
确定性派生，LLM 只产出 ``statement`` 文本（候选集外的 pattern_key 一律
丢弃），保证库内结构字段不依赖模型输出质量。

幂等与去重（沿用提案生成器语义）：

- 同 pattern_key 存在未终态（draft/active）lesson → 跳过；
- 同 pattern_key 最新 lesson 已 rejected，但模式计数较该 lesson 证据
  计数增长 → 允许重新起草（系统变更后新证据可翻案），否则跳过。

LLM 调用抽象为 ``drafting: Callable[[str], str]``（prompt → 补全文），
默认实现经 ``build_chat_model`` 走真实模型；确定性测试注入 fake。
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from scripts.evolution.store import (
    DEFAULT_EVOLUTION_DATABASE,
    LESSON_STATUS_DRAFT,
    LESSON_STATUS_REJECTED,
    LESSON_STATUS_RETIRED,
    LessonRow,
    EvolutionStore,
)

# 只有负向方向才值得记教训；hit/correct 等正向模式不产 lesson。
_NEGATIVE_DIRECTIONS = frozenset(
    {
        "miss",
        "false_alarm",
        "overprediction",
        "underprediction",
        "citation_gap",
        "review_gap",
    },
)

# 聚合模式 stage（漏报出口/阶段）→ 注入目标研判阶段。
# "other"（无法定位出口）不产教训：表述无的放矢，翻案风险高。
_STAGE_TARGETS: dict[str, str] = {
    "-": "risk_hypothesis",
    "never_hypothesized": "risk_hypothesis",
    "hypothesis_discarded": "risk_hypothesis",
    "verification_discarded": "risk_verification",
    "risk_verification": "risk_verification",
    "returned_discarded": "evidence_tracing",
    "returned_open": "evidence_tracing",
    "evidence_tracing": "evidence_tracing",
    "report_generation": "report_generation",
}

LessonDraftingCallable = Callable[[str], str]


def _direction(pattern_key: str) -> str:
    return pattern_key.split("/")[1]


def _scope_tag(pattern: dict[str, Any]) -> str:
    """从模式派生注入筛选用的目录标签键；非目录维度的 scope 用通配 ``*``。

    覆盖维度的 scope 是真实目录标签（聚合器 ``_PatternAccumulator`` 的
    ``scope=tag_key``）；质量维度的 ``accepted_risk_claims`` 与校准维度的
    ``quantitative_model`` 是固定范围串，不是标签，一律通配。
    """
    parts = pattern["pattern_key"].split("/")
    scope = parts[3] if len(parts) > 3 else ""
    if pattern["dimension"] == "coverage" and scope:
        return scope
    return "*"


def _target_stage(pattern: dict[str, Any]) -> str | None:
    return _STAGE_TARGETS.get(str(pattern["stage"]))


def candidate_patterns(store: EvolutionStore) -> list[dict[str, Any]]:
    """筛选可起草教训的负向模式，并按去重规则排除已有 lesson 的模式。"""
    candidates: list[dict[str, Any]] = []
    for pattern in store.list_patterns():
        if _direction(pattern["pattern_key"]) not in _NEGATIVE_DIRECTIONS:
            continue
        if _target_stage(pattern) is None:
            continue
        existing = store.find_lessons_by_pattern(pattern["pattern_key"])
        if existing:
            latest = existing[-1]
            if latest["status"] != LESSON_STATUS_REJECTED:
                continue
            recorded = latest["evidence"].get("occurrence_count")
            if recorded is not None and pattern["occurrence_count"] <= recorded:
                continue
        candidates.append(pattern)
    return candidates


def build_draft_prompt(patterns: list[dict[str, Any]]) -> str:
    """构造起草 prompt：逐模式给出键、方向、计数与证据任务，要求回 JSON。"""
    lines = [
        "你是上市公司问询风险研判系统的经验总结器。以下每条是一个跨任务聚合出"
        "的负面经验模式（方向为漏报/误报/预测偏差/证据质量缺口）。请为每条模式"
        "撰写一句给研判 Agent 的教训表述（statement），要求：",
        "1. 用一句中文陈述，不超过 60 字，具体可执行（如提示应关注的信号、"
        "应补充核查的科目或章节），不要空泛套话；",
        "2. 教训面向对应研判阶段的执行改进，不承诺结果（不写\"必须发现\"类"
        "绝对表述）；",
        "3. 只输出 JSON 数组，每项形如 "
        '{"pattern_key": "<原样返回>", "statement": "<教训表述>"}，'
        "不要输出其它文本或代码块标记。",
        "",
        "模式清单：",
    ]
    for pattern in patterns:
        direction = _direction(pattern["pattern_key"])
        lines.append(
            f"- pattern_key: {pattern['pattern_key']} | 方向: {direction}"
            f" | 目标阶段: {_target_stage(pattern)}"
            f" | 计数: {pattern['occurrence_count']}"
            f" | 证据任务: {', '.join(pattern['evidence_task_ids'][:5])}"
            f" | 统计: {json.dumps(pattern['stats'], ensure_ascii=False)}",
        )
    return "\n".join(lines)


def parse_drafts(text: str) -> list[dict[str, Any]]:
    """解析 LLM 输出的 JSON 数组；容忍代码块围栏与前后杂文本。"""
    fenced = re.search(r"```(?:json)?\s*(\[.*?\])\s*```", text, re.DOTALL)
    raw = fenced.group(1) if fenced else text
    start = raw.find("[")
    end = raw.rfind("]")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("起草输出中未找到 JSON 数组")
    parsed = json.loads(raw[start : end + 1])
    if not isinstance(parsed, list):
        raise ValueError("起草输出不是 JSON 数组")
    return [item for item in parsed if isinstance(item, dict)]


def _default_drafting(prompt: str) -> str:
    """默认起草实现：走主线的模型配置（``build_chat_model``）。"""
    from agentscope.message import UserMsg

    from xunjianagent.agent_runtime import build_chat_model, message_text
    from xunjianagent.config import RuntimeConfig

    model = build_chat_model(RuntimeConfig.from_env())
    response = model([UserMsg(name="lesson-drafter", content=prompt)])
    return message_text(response)  # type: ignore[arg-type]


def draft_lessons(
    store: EvolutionStore,
    *,
    drafting: LessonDraftingCallable | None = None,
) -> dict[str, Any]:
    """对候选模式起草 lesson（draft），返回 {created, skipped, candidates}。"""
    patterns = candidate_patterns(store)
    if not patterns:
        return {"created": [], "skipped": 0, "candidates": 0}

    resolved = drafting or _default_drafting
    prompt = build_draft_prompt(patterns)
    drafts = parse_drafts(resolved(prompt))

    by_key: dict[str, dict[str, Any]] = {}
    for item in drafts:
        key = str(item.get("pattern_key") or "")
        statement = str(item.get("statement") or "").strip()
        if key and statement:
            by_key[key] = item

    created: list[dict[str, Any]] = []
    skipped = 0
    for pattern in patterns:
        draft_item = by_key.get(pattern["pattern_key"])
        if draft_item is None:
            skipped += 1
            continue
        lesson_id = store.create_lesson(
            LessonRow(
                pattern_key=pattern["pattern_key"],
                dimension=pattern["dimension"],
                stage=_target_stage(pattern) or "risk_hypothesis",
                tag_key=_scope_tag(pattern),
                statement=str(draft_item["statement"]).strip(),
                evidence={
                    "occurrence_count": pattern["occurrence_count"],
                    "evidence_task_ids": list(pattern["evidence_task_ids"][:20]),
                    "stats": pattern["stats"],
                    "run_kind": pattern["run_kind"],
                    "source_nature": (
                        "真实任务"
                        if pattern["run_kind"] == "live"
                        else "回测样本（宽松档，分布与真实任务有偏移）"
                    ),
                    "direction": _direction(pattern["pattern_key"]),
                },
                run_kind=pattern["run_kind"],
                status=LESSON_STATUS_DRAFT,
            ),
        )
        created.append({"lesson_id": lesson_id, "pattern_key": pattern["pattern_key"]})
    return {
        "created": created,
        "skipped": skipped,
        "candidates": len(patterns),
    }


def run_lesson_summarization(
    *,
    evolution_database: Path = DEFAULT_EVOLUTION_DATABASE,
    drafting: LessonDraftingCallable | None = None,
) -> dict[str, Any]:
    """起草并入库 lesson 草稿，返回可序列化运行报告。

    模型配置不可用（缺 API key 等，典型如确定性测试与 frozen 分发）时
    显式跳过而不是失败：总结步是增量能力，缺席不得拖垮既有三步管线；
    报告以 ``reason`` 说明跳过原因。注入 ``drafting`` 的调用方不受影响。
    """
    if drafting is None:
        try:
            from xunjianagent.config import RuntimeConfig

            RuntimeConfig.from_env()
        except Exception as error:  # noqa: BLE001 - 任何配置问题都降级为跳过
            return {
                "created": [],
                "skipped": 0,
                "candidates": 0,
                "reason": f"模型配置不可用，跳过记忆总结：{error}",
            }
    with EvolutionStore(evolution_database) as store:
        return draft_lessons(store, drafting=drafting)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="记忆总结步：经验模式 → lesson 草稿（draft）",
    )
    parser.add_argument("--evolution-db", type=Path, default=DEFAULT_EVOLUTION_DATABASE)
    return parser


def main() -> None:
    arguments = _parser().parse_args()
    report = run_lesson_summarization(
        evolution_database=arguments.evolution_db,
    )
    print(
        f"[总结] 候选 {report['candidates']} 条，"
        f"新建 {len(report['created'])} 条，跳过 {report['skipped']} 条",
    )
    for item in report["created"]:
        print(f"[总结]   #{item['lesson_id']} {item['pattern_key']}")


if __name__ == "__main__":
    main()
