"""把 observe 回调广播给原回调 + collector 的分流器。

与 ``TeeSink`` 对 sink 的扇出对称：observe 管道承载重试信号（``category ==
"retry"``），原回调负责向前端/SSE 转发，collector 负责聚合计数。任一路抛错
不影响其他路，容错语义与 ``executor._observe`` 对齐。
"""

from __future__ import annotations

from collections.abc import Callable

from xunjianagent.metrics.llm_collector import LlmMetricsCollector
from xunjianagent.runtime_observation import RuntimeObservation

#: observe 回调的类型签名，与 executor._observe_callback 一致。
ObserveCallback = Callable[[RuntimeObservation], None]


class TeeObserve:
    """满足 observe 回调协议的扇出观察器。

    Args:
        callback: 原始 observe 回调（可为 ``None``，如纯采集场景）。
        collector: ``LlmMetricsCollector``，接收 ``observe`` 调用。
    """

    def __init__(
        self,
        callback: ObserveCallback | None,
        collector: LlmMetricsCollector,
    ) -> None:
        self._callback = callback
        self._collector = collector

    def __call__(self, observation: RuntimeObservation) -> None:
        if self._callback is not None:
            try:
                self._callback(observation)
            except Exception:
                # 原回调故障不得波及 collector 或业务执行。
                pass
        try:
            self._collector.observe(observation)
        except Exception:
            # collector 故障不得波及原回调或业务执行。
            pass
