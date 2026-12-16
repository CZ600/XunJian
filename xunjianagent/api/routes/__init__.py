"""询鉴 API 路由集合。"""

from xunjianagent.api.routes.auth import router as auth_router
from xunjianagent.api.routes.conversations import router as conversation_router
from xunjianagent.api.routes.events import router as event_router
from xunjianagent.api.routes.evolution import router as evolution_router
from xunjianagent.api.routes.health import router as health_router
from xunjianagent.api.routes.reports import router as report_router
from xunjianagent.api.routes.skills import router as skill_router
from xunjianagent.api.routes.tasks import router as task_router

__all__ = [
    "auth_router",
    "conversation_router",
    "event_router",
    "evolution_router",
    "health_router",
    "report_router",
    "skill_router",
    "task_router",
]
