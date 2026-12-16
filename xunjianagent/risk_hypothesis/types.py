"""风险假设 Agent 的公开运行类型。"""

from dataclasses import dataclass

from xunjianagent.runtime_observation import RuntimeObservation


MAIN_AGENT_NAME = "风险假设主 Agent"
ACTOR = "live_risk_hypothesis_agent"
AgentRunEvent = RuntimeObservation


@dataclass(frozen=True, slots=True)
class LgbmSignal:
    """LightGBM 前置调用的聚合信号（只出信号，不出假设）。

    注意：此数据类仅含概率、阈值、top_features 等聚合统计量，
    不含任何样本级问询标签。标签隔离在 LightGBM 内部。
    """

    prob: float
    """被问询概率分数（0-1）。"""

    pred: int
    """二分类预测（0 或 1）。"""

    threshold: float
    """分类阈值。"""

    top_features: list[dict]
    """top-N 特征贡献度列表。
    每条含 feature/cn_name/meaning/gain。"""


@dataclass(frozen=True, slots=True)
class IndustrySignal:
    """申万一级行业前置查表信号（只出行业归属，不出风险判断）。"""

    industry_name: str
    """申万一级（细分）行业名，如「应用软件」。"""

    sw_l1_code: str
    """申万一级行业代码（取 sw_l1_full 列，Wind 补全行也有值）。"""

    source: str
    """映射来源（申万 / Wind补全）。"""

    quality: str
    """补全质量（申万原始 / 众数补全）。"""


@dataclass(frozen=True, slots=True)
class LiveRiskHypothesisSummary:
    """一次风险假设主 Agent 执行的精简结果。"""

    agent_name: str
    company_code: str
    lgbm_prob: float | None
    submitted_hypothesis_ids: tuple[str, ...]
    response: str
