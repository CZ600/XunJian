"""按行号分页读取 Agent 对话 JSONL 明细。

JSONL 文件每行一条事件（12-40MB，346-986 行/文件），单行最大可达 1-2MB
（模型完整输入输出）。本模块用 ``itertools.islice`` 按行号切片，O(offset +
limit) 内返回，不解析全文件，支撑前端"加载更多"式分页。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

#: 单页默认条数；前端"加载更多"每次拉一页。
DEFAULT_PAGE_SIZE = 50
#: 单页上限，防止客户端传入过大 limit 拖慢响应。
MAX_PAGE_SIZE = 200


class ConversationEvent(BaseModel):
    """单条对话事件的精简视图（原始 JSONL 行的子集）。"""

    line: int
    ts: str | None = None
    kind: str | None = None
    record: Any = None


class ConversationPage(BaseModel):
    """对话明细分页响应。"""

    task_id: str
    total: int
    offset: int
    limit: int
    has_more: bool
    events: list[ConversationEvent]


class ConversationFileNotFound(KeyError):
    """指定任务的对话日志文件不存在（任务从未运行过或日志已清理）。"""


def read_conversation_page(
    task_id: str,
    directory: Path,
    *,
    offset: int = 0,
    limit: int = DEFAULT_PAGE_SIZE,
    kind: str | None = None,
) -> ConversationPage:
    """按行号切片读取 ``<directory>/<task_id>.jsonl``。

    Args:
        task_id: 研判任务编号。
        directory: 对话日志目录（``ApiSettings.agent_conversation_log_directory``）。
        offset: 跳过的起始行数（0 基）。
        limit: 本页最多返回的条数，截断到 ``MAX_PAGE_SIZE``。
        kind: 可选的事件类型过滤（如 ``model_call.output``）。过滤时仍顺序扫描，
            但只解析到收集满 ``limit`` 条匹配项为止。

    Raises:
        ConversationFileNotFound: 文件不存在时。
    """

    path = directory / f"{task_id}.jsonl"
    if not path.is_file():
        raise ConversationFileNotFound(task_id)

    limit = max(1, min(limit, MAX_PAGE_SIZE))
    offset = max(0, offset)

    events: list[ConversationEvent] = []
    total = 0
    with path.open(encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle):
            total += 1
            # 过滤模式：需解析每行判断 kind，不跳过。
            if kind is not None:
                event = _parse_line(raw, line_no)
                if event is None or event.kind != kind:
                    continue
                if line_no < offset:
                    continue
                if len(events) >= limit:
                    continue
                events.append(event)
                continue
            # 无过滤：用 islice 批量跳过，避免逐行解析 offset 之前的内容。
            if line_no < offset:
                continue
            if len(events) >= limit:
                continue
            event = _parse_line(raw, line_no)
            if event is not None:
                events.append(event)

    # has_more：
    # - 无过滤：offset + 本页条数 < 总行数。
    # - 过滤：本页收集满 limit 说明可能还有更多匹配（下一页确认）；
    #   不足说明已扫到文件尾。
    has_more = (
        (offset + len(events)) < total
        if kind is None
        else len(events) >= limit
    )

    return ConversationPage(
        task_id=task_id,
        total=total,
        offset=offset,
        limit=limit,
        has_more=has_more,
        events=events,
    )


def find_call_records(
    task_id: str,
    directory: Path,
    *,
    agent_name: str,
    call: int,
    session_id: str | None = None,
    call_kind: Literal["model", "tool"] | None = None,
    occurrence: int = 1,
) -> list[ConversationEvent]:
    """按调用编号定位该次调用的全部对话记录（input/output/error）。

    供运行追踪视图展开调用详情时精确拉取（ADR-0019）：事件摘要里的
    ``(kind, agent, session, call, occurrence)`` 对应对话 JSONL 中的一次
    具体调用。模型与工具各自计数，Agent 重建后计数器还会归零，因此仅按
    ``(agent, session, call)`` 无法唯一定位。``call_kind`` 为空时保留旧的
    宽松匹配语义；提供时只返回指定类型第 ``occurrence`` 次出现的一组
    input + output/error。

    Raises:
        ConversationFileNotFound: 文件不存在时。
    """

    path = directory / f"{task_id}.jsonl"
    if not path.is_file():
        raise ConversationFileNotFound(task_id)

    if occurrence < 1:
        return []

    matches: list[ConversationEvent] = []
    matched_occurrences = 0
    collecting = call_kind is None
    family_prefix = None if call_kind is None else f"{call_kind}_call."
    with path.open(encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle):
            event = _parse_line(raw, line_no)
            if event is None or not isinstance(event.record, dict):
                continue
            agent = event.record.get("agent")
            if not isinstance(agent, dict):
                continue
            if agent.get("name") != agent_name:
                continue
            if (
                session_id is not None
                and agent.get("session_id") != session_id
            ):
                continue
            if event.record.get("call") != call:
                continue
            if family_prefix is not None:
                if event.kind is None or not event.kind.startswith(family_prefix):
                    continue
                action = event.kind.removeprefix(family_prefix)
                if action == "input":
                    matched_occurrences += 1
                    if matched_occurrences > occurrence:
                        break
                    collecting = matched_occurrences == occurrence
                if not collecting:
                    continue
            matches.append(event)
            if family_prefix is not None and action in {"output", "error"}:
                break
    return matches


def _parse_line(raw: str, line_no: int) -> ConversationEvent | None:
    """解析一行 JSONL 为 ConversationEvent；格式异常时返回 None。"""

    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return ConversationEvent(
        line=line_no,
        ts=payload.get("ts"),
        kind=payload.get("kind"),
        record=payload.get("record"),
    )
