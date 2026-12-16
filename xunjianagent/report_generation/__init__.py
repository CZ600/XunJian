"""真实报告生成 Agent。"""

from xunjianagent.report_generation.agent import LiveReportGenerationAgent
from xunjianagent.report_generation.types import (
    ACTOR,
    AGENT_NAME,
    AgentRunEvent,
)

__all__ = [
    "ACTOR",
    "AGENT_NAME",
    "AgentRunEvent",
    "LiveReportGenerationAgent",
]
