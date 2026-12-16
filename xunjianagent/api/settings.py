"""API 服务配置。"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path


def _resource_root() -> Path:
    """只读资源根目录。

    PyInstaller frozen 模式下为临时解压目录 ``sys._MEIPASS``（只读资源随包内嵌）；
    开发模式下回退到项目根目录。二者对只读资源都满足"存在即可读"的语义。
    """

    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass is not None:
            return Path(meipass)
    return Path(__file__).resolve().parents[2]


def _data_root() -> Path:
    """可写数据根目录。

    frozen 模式下为可执行文件所在目录（用户可写，退出不丢失）；
    开发模式下回退到项目根目录，与历史行为一致。
    """

    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


# 项目根：开发模式下既承载只读资源也承载可写数据，故保留供部分默认值使用。
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
# 只读资源根（frozen 下指向 _MEIPASS）。
_RESOURCE_ROOT = _resource_root()


class ApiConfigurationError(ValueError):
    """API 服务配置缺失或无效。"""


@dataclass(frozen=True, slots=True)
class ApiSettings:
    """不含模型密钥的 API 服务配置。"""

    host: str
    port: int
    state_database: Path
    reports_directory: Path
    cors_origins: tuple[str, ...]
    # 用户与会话数据库；与工作流状态库分离，避免认证读写影响业务库。
    auth_database: Path = _PROJECT_ROOT / "var" / "auth.sqlite3"
    # 会话有效期（小时）；默认 7 天。
    auth_session_ttl_hours: int = 168
    # 初始化内置账号时使用的初始口令；只用于创建缺失用户，不会覆盖已改密用户。
    auth_initial_password: str = "Xunjian@2026"
    case_database: Path = _RESOURCE_ROOT / "results.sqlite3"
    # 案例检索后端：rag（语义混合检索，需索引存在）或 browse（分类浏览）。
    case_search_backend: str = "rag"
    # RAG 案例检索索引目录（case_index.sqlite3 + bm25/，由
    # scripts/indexing/build_case_index.py 离线构建）。
    case_index_directory: Path = _PROJECT_ROOT / "var" / "case-index"
    # RAG 查询编码：XUNJIAN_EMBEDDING_* 配置了远程 BGE-M3 时优先远程
    # （见 sources/remote_embedding.py）；此路径仅作本地 bge 回退，
    # None 表示使用索引 meta 中记录的构建机模型路径。
    rag_model_path: str | None = None
    # 公司信息库：MinerU 全文库（单 SQLite 文件，含公告全文与标题层级）。
    company_info_db: Path = (
        _PROJECT_ROOT / "var" / "mineru_testset" / "mineru_testset_content.sqlite3"
    )
    # Agent 对话记录即时落盘目录（JSONL，按 task_id 一文件）。
    agent_conversation_log_directory: Path = (
        _PROJECT_ROOT / "logs" / "agent-conversations"
    )
    # 运行追踪摘要事件落盘目录（JSONL，按 task_id 一文件；ADR-0019）。
    trace_event_log_directory: Path = (
        _PROJECT_ROOT / "logs" / "trace-events"
    )
    # 自进化独立库（结局/比对/复盘/经验模式/提案；与状态库分离）。
    evolution_database: Path = _PROJECT_ROOT / "var" / "evolution.sqlite3"
    # 自进化每日自动总结（live 结局采集→聚合→提案提交）；catch-up 语义，
    # 服务启动即检查、每小时巡检"今天是否已总结"。设 0/false 关闭。
    evolution_daily_summary: bool = True

    @classmethod
    def from_env(
        cls,
        environment: Mapping[str, str] | None = None,
    ) -> ApiSettings:
        values = os.environ if environment is None else environment
        host = values.get("XUNJIAN_API_HOST", "127.0.0.1").strip()
        if not host:
            raise ApiConfigurationError("XUNJIAN_API_HOST 不能为空")

        port_text = values.get("XUNJIAN_API_PORT", "8000").strip()
        try:
            port = int(port_text)
        except ValueError as error:
            raise ApiConfigurationError(
                "XUNJIAN_API_PORT 必须是整数",
            ) from error
        if not 1 <= port <= 65535:
            raise ApiConfigurationError(
                "XUNJIAN_API_PORT 必须在 1 到 65535 之间",
            )

        origins_text = values.get(
            "XUNJIAN_API_CORS_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173",
        )
        cors_origins = tuple(
            origin.strip()
            for origin in origins_text.split(",")
            if origin.strip()
        )
        if not cors_origins:
            raise ApiConfigurationError(
                "XUNJIAN_API_CORS_ORIGINS 至少需要一个来源",
            )

        backend = values.get("XUNJIAN_CASE_SEARCH_BACKEND", "rag").strip().lower()
        if backend not in ("rag", "browse"):
            raise ApiConfigurationError(
                "XUNJIAN_CASE_SEARCH_BACKEND 只支持 rag 或 browse",
            )
        rag_model_path: str | None = values.get(
            "XUNJIAN_RAG_MODEL_PATH",
            "",
        ).strip() or None
        if rag_model_path is not None and not Path(rag_model_path).is_absolute():
            # 相对路径以项目根为基准（与其它路径配置一致），部署时无需
            # 依赖进程启动目录；frozen 模式不设置该变量，不受影响。
            rag_model_path = str((_PROJECT_ROOT / rag_model_path).resolve())

        return cls(
            host=host,
            port=port,
            state_database=_resolve_data_path(
                values.get(
                    "XUNJIAN_API_STATE_DATABASE",
                    "var/workflow-state.sqlite3",
                ),
            ),
            reports_directory=_resolve_data_path(
                values.get(
                    "XUNJIAN_API_REPORTS_DIRECTORY",
                    "reports",
                ),
            ),
            case_database=_resolve_resource_path(
                values.get(
                    "XUNJIAN_API_CASE_DATABASE",
                    "results.sqlite3",
                ),
            ),
            case_search_backend=backend,
            case_index_directory=_resolve_data_path(
                values.get(
                    "XUNJIAN_CASE_INDEX_DIRECTORY",
                    "var/case-index",
                ),
            ),
            rag_model_path=rag_model_path,
            company_info_db=_resolve_data_path(
                values.get(
                    "XUNJIAN_API_COMPANY_INFO_DB",
                    "var/mineru_testset/mineru_testset_content.sqlite3",
                ),
            ),
            agent_conversation_log_directory=_resolve_data_path(
                values.get(
                    "XUNJIAN_AGENT_CONVERSATION_LOG_DIRECTORY",
                    "logs/agent-conversations",
                ),
            ),
            trace_event_log_directory=_resolve_data_path(
                values.get(
                    "XUNJIAN_TRACE_EVENT_LOG_DIRECTORY",
                    "logs/trace-events",
                ),
            ),
            evolution_database=_resolve_data_path(
                values.get(
                    "XUNJIAN_API_EVOLUTION_DATABASE",
                    "var/evolution.sqlite3",
                ),
            ),
            evolution_daily_summary=_parse_bool(
                values.get("XUNJIAN_API_EVOLUTION_DAILY_SUMMARY"),
                default=True,
            ),
            auth_database=_resolve_data_path(
                values.get(
                    "XUNJIAN_API_AUTH_DATABASE",
                    "var/auth.sqlite3",
                ),
            ),
            auth_session_ttl_hours=_parse_session_ttl(
                values.get("XUNJIAN_AUTH_SESSION_TTL_HOURS", "168"),
            ),
            auth_initial_password=_parse_initial_password(
                values.get(
                    "XUNJIAN_AUTH_INITIAL_PASSWORD",
                    "Xunjian@2026",
                ),
            ),
            cors_origins=cors_origins,
        )


def _parse_session_ttl(value: str) -> int:
    try:
        ttl = int(value.strip())
    except ValueError as error:
        raise ApiConfigurationError(
            "XUNJIAN_AUTH_SESSION_TTL_HOURS 必须是整数",
        ) from error
    if ttl < 1:
        raise ApiConfigurationError(
            "XUNJIAN_AUTH_SESSION_TTL_HOURS 必须大于等于 1",
        )
    return ttl


def _parse_initial_password(value: str) -> str:
    password = value.strip()
    # 与认证模块的口令策略保持一致，避免启动时才失败。
    if not 8 <= len(password) <= 128:
        raise ApiConfigurationError(
            "XUNJIAN_AUTH_INITIAL_PASSWORD 长度必须在 8 到 128 个字符之间",
        )
    return password


def _resolve_resource_path(value: str) -> Path:
    """解析只读资源路径：相对路径以 ``_RESOURCE_ROOT``（frozen→_MEIPASS）为基准。"""

    path = Path(value.strip()).expanduser()
    if not value.strip():
        raise ApiConfigurationError("API 文件路径配置不能为空")
    if not path.is_absolute():
        path = _RESOURCE_ROOT / path
    return path.resolve()


def _resolve_optional_resource_path(value: str | None) -> Path | None:
    """解析可选的只读资源路径：未配置或为空返回 None（由调用方落回默认）。"""

    if value is None or not value.strip():
        return None
    return _resolve_resource_path(value)


def _parse_bool(value: str | None, *, default: bool) -> bool:
    """解析可选布尔配置：未配置用默认值；0/false/no/off（不区分大小写）为假。"""

    if value is None or not value.strip():
        return default
    return value.strip().lower() not in ("0", "false", "no", "off")


def _resolve_data_path(value: str) -> Path:
    """解析可写数据路径：相对路径以 ``_data_root()``（frozen→exe 同级）为基准。"""

    path = Path(value.strip()).expanduser()
    if not value.strip():
        raise ApiConfigurationError("API 文件路径配置不能为空")
    if not path.is_absolute():
        path = _data_root() / path
    return path.resolve()


# 向后兼容：旧调用方可能仍引用 ``_resolve_project_path``。
# 现按"可写数据"语义解析（历史调用均为可写路径），行为与改造前开发模式下一致。
_resolve_project_path = _resolve_data_path
