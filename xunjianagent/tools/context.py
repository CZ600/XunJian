"""当前 Agent 运行提供给工具的上下文。"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

from agentscope.state import AgentState
from pydantic import Field

from xunjianagent.tools.runtime_handles import RuntimeHandleRegistry


_SOURCE_LEDGER_SCHEMA_VERSION = 1


class SourceLedgerAgentState(AgentState):
    """风险验证 AgentState 中的内容项级读取账本。

    版本字段是必填的：没有该字段的旧风险验证快照不再恢复，协调器会按
    权威业务状态重建新契约现场。账本只保存 canonical 公司来源身份，
    不把来源原文或定位暴露给 AgentState 之外的工具输入。
    """

    content_item_source_ledger_version: int = Field(
        ...,
        ge=1,
        le=1,
        description="内容项来源读取账本契约版本",
    )
    read_source_ids: set[str] = Field(default_factory=set)
    company_entry_handle_registry: dict[str, Any] = Field(
        default_factory=lambda: RuntimeHandleRegistry(prefix="E").snapshot(),
        description="风险验证执行范围内的公告条目句柄注册表",
    )


def new_source_ledger_state() -> SourceLedgerAgentState:
    """创建当前内容项来源契约的空 AgentState。"""

    return SourceLedgerAgentState(
        content_item_source_ledger_version=_SOURCE_LEDGER_SCHEMA_VERSION,
        company_entry_handle_registry=RuntimeHandleRegistry(
            prefix="E",
        ).snapshot(),
    )


@dataclass
class RiskSourceAccess:
    """集中维护公司来源的读取账本及逐风险作用域约束。"""

    risk_scoped: bool
    read_source_ids: set[str] = field(default_factory=set)
    read_source_ids_by_risk_point: dict[str, set[str]] = field(default_factory=dict)

    def resolve_risk_point_id(
        self,
        risk_point_id: str | None,
        *,
        allowed_risk_point_ids: set[str],
    ) -> str | None:
        if not self.risk_scoped:
            return None
        if risk_point_id is None:
            raise ValueError("证据溯源调用公司工具时必须指定当前风险点")
        if risk_point_id not in allowed_risk_point_ids:
            raise ValueError("本次执行不可复核该风险点")
        return risk_point_id

    def record_read(self, source_id: str, *, risk_point_id: str | None) -> None:
        self.read_source_ids.add(source_id)
        if risk_point_id is not None:
            self.read_source_ids_by_risk_point.setdefault(
                risk_point_id, set(),
            ).add(source_id)

    def was_read(self, source_id: str) -> bool:
        return source_id in self.read_source_ids

    def has_reads_for(self, risk_point_id: str) -> bool:
        return bool(self.read_source_ids_by_risk_point.get(risk_point_id))


def replay_read_ledger(state: SourceLedgerAgentState) -> RiskSourceAccess:
    """从兼容快照回放内容项级读取账本。"""

    access = RiskSourceAccess(risk_scoped=False)
    for source_id in state.read_source_ids:
        access.record_read(source_id, risk_point_id=None)
    return access


@dataclass
class CaseSourceAccess:
    """维护一次证据溯源运行中的候选案例句柄和读取状态。"""

    source_ids_by_ref: dict[int, str] = field(default_factory=dict)
    refs_by_source_id: dict[str, int] = field(default_factory=dict)
    read_refs: set[int] = field(default_factory=set)
    next_ref: int = 1
    _registry: RuntimeHandleRegistry = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._registry = RuntimeHandleRegistry(
            prefix=None,
            source_ids_by_ref=self.source_ids_by_ref,
            refs_by_source_id=self.refs_by_source_id,
            next_ref=self.next_ref,
        )

    def register(self, source_id: str) -> int:
        case_ref = self._registry.register(source_id)
        assert type(case_ref) is int
        self.next_ref = self._registry.next_ref
        return case_ref

    def resolve(self, case_ref: int) -> str:
        try:
            return self._registry.resolve(case_ref)
        except ValueError as error:
            if not self.source_ids_by_ref:
                raise ValueError(
                    "当前没有候选案例句柄；必须先调用 find_case_candidates。",
                ) from error
            raise ValueError(
                f"无效的候选案例句柄：{case_ref}。当前有效范围为 "
                f"1..{max(self.source_ids_by_ref)}；请使用 "
                "find_case_candidates 返回的 case_ref。",
            ) from error

    def record_read(self, case_ref: int) -> str:
        source_id = self.resolve(case_ref)
        self.read_refs.add(case_ref)
        return source_id

    def resolve_read(self, case_ref: int) -> str:
        source_id = self.resolve(case_ref)
        if case_ref not in self.read_refs:
            raise ValueError(
                f"候选案例 {case_ref} 尚未读取，不能作为历史案例支持；"
                f"请先调用 read_historical_case(case_ref={case_ref})。",
            )
        return source_id

    def snapshot(self) -> dict[str, Any]:
        payload = self._registry.snapshot()
        payload["read_refs"] = sorted(self.read_refs)
        return payload

    @classmethod
    def from_snapshot(cls, payload: Any) -> CaseSourceAccess:
        registry = RuntimeHandleRegistry.from_snapshot(payload, prefix=None)
        read_refs = (
            payload.get("read_refs", [])
            if isinstance(payload, Mapping)
            else []
        )
        if not isinstance(read_refs, list) or any(
            type(ref) is not int or ref < 1 for ref in read_refs
        ):
            raise ValueError("案例句柄快照已读状态无效")
        if len(set(read_refs)) != len(read_refs):
            raise ValueError("案例句柄快照已读状态无效")
        if not set(read_refs).issubset(registry.source_ids_by_ref):
            raise ValueError("案例句柄快照已读状态无效")
        return cls(
            source_ids_by_ref=registry.source_ids_by_ref,
            refs_by_source_id=registry.refs_by_source_id,
            read_refs=set(read_refs),
            next_ref=registry.next_ref,
        )


@dataclass
class CompanyEntryAccess:
    """维护一次公司信息库执行范围内的公告条目句柄。"""

    registry: RuntimeHandleRegistry = field(
        default_factory=lambda: RuntimeHandleRegistry(prefix="E"),
    )

    def register(self, canonical_entry_id: str) -> str:
        entry_ref = self.registry.register(canonical_entry_id)
        assert isinstance(entry_ref, str)
        return entry_ref

    def resolve(self, entry_ref: object) -> str:
        resolved = self.registry.resolve(entry_ref)
        assert isinstance(resolved, str)
        return resolved

    @property
    def has_entries(self) -> bool:
        return bool(self.registry.source_ids_by_ref)

    def is_valid_handle(self, entry_ref: object) -> bool:
        try:
            self.registry.parse(entry_ref)
        except ValueError:
            return False
        return True

    def snapshot(self) -> dict[str, Any]:
        return self.registry.snapshot()

    @classmethod
    def from_snapshot(cls, payload: Any) -> CompanyEntryAccess:
        return cls(
            registry=RuntimeHandleRegistry.from_snapshot(
                payload,
                prefix="E",
            ),
        )


class ToolContext(SimpleNamespace):
    """工具共享上下文；稳定的跨工具状态应声明为类型化对象。"""

    risk_source_access: RiskSourceAccess # 类型注解，
    case_source_access: CaseSourceAccess
    company_entry_access: CompanyEntryAccess
    # 风险验证主 Agent 的受控执行范围；由协调器注入，工具层同时校验。
    risk_verification_scope: Any
    # 局部完成回调。风险验证主 Agent 调用完成工具时只结束自己的范围；
    # 全局阶段转换由协调器在所有范围汇合后统一提交。
    complete_risk_verification_scope: Any


_CURRENT_CONTEXT: ContextVar[ToolContext] = ContextVar(
    "xunjianagent_tool_context",
)


def current_context() -> ToolContext:
    """返回当前 Agent 运行的工具上下文。"""

    try:
        return _CURRENT_CONTEXT.get()
    except LookupError as error:
        raise RuntimeError("工具只能在 Agent 运行上下文中调用") from error


@contextmanager
def tool_context(**values: Any) -> Iterator[ToolContext]:
    """在一次 Agent 运行期间提供工具依赖和运行状态。"""

    context = ToolContext(**values)  # 创建一个toolcontext对象
    token = _CURRENT_CONTEXT.set(context)
    try:
        yield context
    finally:
        _CURRENT_CONTEXT.reset(token)
