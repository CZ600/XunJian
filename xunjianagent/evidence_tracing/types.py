"""证据溯源 Agent 的公开运行类型。"""

from dataclasses import dataclass

from xunjianagent.runtime_observation import RuntimeObservation


MAIN_AGENT_NAME = "证据溯源主 Agent"
ACTOR = "live_evidence_tracing_agent"
AgentRunEvent = RuntimeObservation


@dataclass(frozen=True, slots=True)
class LiveEvidenceTracingSummary:
    """一次证据溯源主 Agent 执行的精简结果。"""

    agent_name: str
    visible_risk_point_ids: tuple[str, ...]
    submitted_risk_point_ids: tuple[str, ...]
    response: str
