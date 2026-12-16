"""与业务审计分离的精简运行观测值。"""

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class RuntimeObservation:
    """可供 CLI 筛选展示的运行事件，不具有业务状态语义。"""

    category: str
    name: str
    summary: str
    details: dict[str, Any] = field(default_factory=dict)
