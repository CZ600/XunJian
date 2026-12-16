"""Agent 测评指标采集基础设施。

本包不修改 AgentScope 中间件或 SDK：原始 token/usage 数据已经由
``AgentConversationRecordingMiddleware`` 经 sink 管道流转。这里只提供一个
与 sink 并联的轻量聚合层，按 agent（即工作流阶段）分桶累加 token 与调用
次数，供任务结束后写入 ``llm_run_metrics`` 表做测评分析。
"""

from xunjianagent.metrics.llm_collector import (
    LlmMetricsCollector,
    derive_env_label,
)
from xunjianagent.metrics.observe_tee import TeeObserve
from xunjianagent.metrics.tee import TeeSink

__all__ = [
    "LlmMetricsCollector",
    "TeeObserve",
    "TeeSink",
    "derive_env_label",
]
