"""数据库类来源的读取回源工具。

风险验证阶段经行业统计/量化预测工具获得来源（调用即登记读取）；
证据溯源阶段用本工具按 source_id 回源重建快照，复核统计类主张。
"""

from __future__ import annotations

import json
from dataclasses import asdict

from agentscope.message import TextBlock, ToolResultState
from agentscope.tool import FunctionTool, ToolChunk


def read_database_source(source_id: str) -> ToolChunk:
    """回源读取数据库类来源（行业统计基准、量化预测快照）。

    Args:
        source_id: db: 前缀的数据库来源身份，来自事实主张引用的 source_id。
    """

    from xunjianagent.sources.database_sources import (
        is_database_source_id,
        read_database_source as _read,
    )

    if not is_database_source_id(source_id):
        return _json_chunk(
            {
                "ok": False,
                "errors": [{
                    "type": "not_database_source",
                    "msg": f"不是数据库类来源（需 db: 前缀）：{source_id}",
                }],
            },
            state=ToolResultState.ERROR,
        )
    try:
        excerpt = _read(source_id)
    except ValueError as error:
        return _json_chunk(
            {"ok": False, "errors": [{"type": "source_unavailable", "msg": str(error)}]},
            state=ToolResultState.ERROR,
        )
    try:
        from xunjianagent.tools.context import current_context

        context = current_context()
        context.observe(
            "tool",
            "read_database_source",
            f"已回源数据库来源 {source_id}。",
        )
    except RuntimeError:
        pass
    return _json_chunk(
        {
            "ok": True,
            "source_id": excerpt.identity.source_id,
            "title": excerpt.title,
            "locator": asdict(excerpt.locator),
            "snapshot_text": excerpt.quoted_text,
            "content_fingerprint": excerpt.content_fingerprint,
        },
    )


def _json_chunk(
    payload: dict,
    *,
    state: ToolResultState = ToolResultState.SUCCESS,
) -> ToolChunk:
    return ToolChunk(
        content=[TextBlock(text=json.dumps(payload, ensure_ascii=False))],
        state=state,
    )


read_database_source_tool = FunctionTool(
    read_database_source,
    is_read_only=True,
)
