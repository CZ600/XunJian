"""把一次 sink 调用广播给多个下游 sink 的分流器。

用途：让 ``JsonlConversationLogSink``（明细落盘）与 ``LlmMetricsCollector``
（指标聚合）并联消费同一份事件流，互不影响。任一下游抛错不影响其他下游，
容错语义与 ``AgentConversationRecordingMiddleware._emit`` 对齐。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from xunjianagent.middlewares import RawAgentRecordSink


class TeeSink:
    """满足 ``RawAgentRecordSink`` 协议的扇出 sink。

    Args:
        sinks: 下游 sink 列表；``None`` 元素会被忽略（便于调用方不区分
            ``record_sink`` 是否为 ``None`` 直接传入）。
    """

    def __init__(self, sinks: Sequence[RawAgentRecordSink | None]) -> None:
        self._sinks: list[RawAgentRecordSink] = [
            sink for sink in sinks if sink is not None
        ]

    def __call__(self, kind: str, value: Any) -> None:
        for sink in self._sinks:
            try:
                sink(kind, value)
            except Exception:
                # 单个下游故障（如 IO 失败）不得波及其他下游或业务执行。
                continue
