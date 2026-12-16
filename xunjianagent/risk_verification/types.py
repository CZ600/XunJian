"""风险验证 Agent 的公开运行类型。"""

from dataclasses import dataclass
from pathlib import Path

from xunjianagent.runtime_observation import RuntimeObservation


MAIN_AGENT_NAME = "风险验证主 Agent"
ACTOR = "live_risk_verification_agent"
AgentRunEvent = RuntimeObservation


@dataclass(frozen=True, slots=True)
class RiskVerificationScope:
    """一次主 Agent 启动时不可变的风险验证执行范围。"""

    name: str
    agent_state_key: str
    hypothesis_ids: frozenset[str]
    returned_risk_point_ids: frozenset[str]
    allowed_primary_categories: frozenset[str]
    category_skill: Path | None = None
    category_skills: tuple[Path, ...] = ()
    launch_had_required_work: bool = True

    @property
    def object_ids(self) -> frozenset[str]:
        return self.hypothesis_ids | self.returned_risk_point_ids


@dataclass(frozen=True, slots=True)
class LiveRiskVerificationSummary:
    """一次风险验证主 Agent 执行的精简结果。"""

    agent_name: str
    visible_hypothesis_ids: tuple[str, ...]
    visible_returned_risk_point_ids: tuple[str, ...]
    submitted_risk_point_ids: tuple[str, ...]
    response: str
    completion_requested: bool = False
