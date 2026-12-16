"""一次 Agent 执行范围内的短句柄注册与恢复。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from threading import RLock
from typing import Any, NoReturn, cast


RUNTIME_HANDLE_REGISTRY_VERSION = 1
_UNSET_PREFIX = object()


@dataclass
class RuntimeHandleRegistry:
    """把稳定内部身份映射为执行范围内的短句柄。

    ``prefix`` 为 ``"E"`` 时生成 ``E1``、``E2``；不传前缀时生成正整数，
    用于保持历史案例 ``case_ref`` 契约。注册表只保存稳定身份与句柄映射，
    不负责稳定身份对应的领域读取或引用门禁。
    """

    prefix: str | None = None
    source_ids_by_ref: dict[int, str] = field(default_factory=dict)
    refs_by_source_id: dict[str, int] = field(default_factory=dict)
    next_ref: int = 1
    _lock: RLock = field(default_factory=RLock, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.prefix is not None and (
            not isinstance(self.prefix, str) or not self.prefix
        ):
            raise ValueError("运行句柄前缀不能为空")
        if type(self.next_ref) is not int or self.next_ref < 1:
            raise ValueError("运行句柄下一序号必须为正整数")
        if set(self.source_ids_by_ref.values()) != set(
            self.refs_by_source_id,
        ):
            raise ValueError("运行句柄正反向映射不一致")
        for ref, canonical_id in self.source_ids_by_ref.items():
            if type(ref) is not int or ref < 1:
                raise ValueError("运行句柄序号必须为正整数")
            if not isinstance(canonical_id, str) or not canonical_id:
                raise ValueError("运行句柄稳定身份不能为空")
            if self.refs_by_source_id.get(canonical_id) != ref:
                raise ValueError("运行句柄正反向映射不一致")
        if self.source_ids_by_ref:
            self.next_ref = max(
                self.next_ref,
                max(self.source_ids_by_ref) + 1,
            )

    def register(self, canonical_id: str) -> str | int:
        """注册稳定身份并返回同一执行范围内稳定复用的短句柄。"""

        if not isinstance(canonical_id, str) or not canonical_id.strip():
            raise ValueError("运行句柄稳定身份不能为空")
        canonical_id = canonical_id.strip()
        with self._lock:
            existing = self.refs_by_source_id.get(canonical_id)
            if existing is not None:
                return self.render(existing)
            ref = self.next_ref
            self.next_ref += 1
            self.source_ids_by_ref[ref] = canonical_id
            self.refs_by_source_id[canonical_id] = ref
            return self.render(ref)

    def resolve(self, handle: object) -> str:
        """解析短句柄；错误信息只描述句柄，不暴露稳定内部身份。"""

        ref = self.parse(handle)
        with self._lock:
            canonical_id = self.source_ids_by_ref.get(ref)
            if canonical_id is not None:
                return canonical_id
            self._raise_invalid(handle)

    def render(self, ref: int) -> str | int:
        if type(ref) is not int or ref < 1:
            raise ValueError("运行句柄序号必须为正整数")
        if self.prefix is None:
            return ref
        return f"{self.prefix}{ref}"

    def parse(self, handle: object) -> int:
        if self.prefix is None:
            if type(handle) is int and handle > 0:
                return handle
            self._raise_invalid(handle)
        prefix = self.prefix
        assert isinstance(prefix, str)
        if not isinstance(handle, str) or not handle.startswith(prefix):
            self._raise_invalid(handle)
        suffix = handle[len(prefix):]
        if not suffix.isdigit() or suffix.startswith("0"):
            self._raise_invalid(handle)
        ref = int(suffix)
        if ref < 1:
            self._raise_invalid(handle)
        return ref

    def snapshot(self) -> dict[str, Any]:
        """返回可 JSON 序列化的注册表快照。"""

        with self._lock:
            return {
                "runtime_handle_registry_version": (
                    RUNTIME_HANDLE_REGISTRY_VERSION
                ),
                "prefix": self.prefix,
                "next_ref": self.next_ref,
                "entries": [
                    {
                        "handle": self.render(ref),
                        "canonical_id": canonical_id,
                    }
                    for ref, canonical_id in sorted(
                        self.source_ids_by_ref.items(),
                    )
                ],
            }

    @classmethod
    def from_snapshot(
        cls,
        payload: Mapping[str, Any],
        *,
        prefix: str | None | object = _UNSET_PREFIX,
    ) -> RuntimeHandleRegistry:
        """从快照恢复；版本或映射不兼容时明确拒绝而不猜测。"""

        if not isinstance(payload, Mapping):
            raise ValueError("运行句柄快照必须是对象")
        if payload.get("runtime_handle_registry_version") != (
            RUNTIME_HANDLE_REGISTRY_VERSION
        ):
            raise ValueError("运行句柄快照版本不兼容")
        snapshot_prefix = payload.get("prefix")
        expected_prefix = (
            snapshot_prefix if prefix is _UNSET_PREFIX else prefix
        )
        if expected_prefix is not None and not isinstance(expected_prefix, str):
            raise ValueError("运行句柄快照类型不兼容")
        expected_prefix = cast(str | None, expected_prefix)
        if snapshot_prefix != expected_prefix:
            raise ValueError("运行句柄快照类型不兼容")
        next_ref = payload.get("next_ref")
        if type(next_ref) is not int or next_ref < 1:
            raise ValueError("运行句柄快照下一序号无效")
        entries = payload.get("entries")
        if not isinstance(entries, list):
            raise ValueError("运行句柄快照缺少映射")

        source_ids_by_ref: dict[int, str] = {}
        refs_by_source_id: dict[str, int] = {}
        for entry in entries:
            if not isinstance(entry, Mapping):
                raise ValueError("运行句柄快照映射无效")
            handle = entry.get("handle")
            canonical_id = entry.get("canonical_id")
            if not isinstance(canonical_id, str) or not canonical_id:
                raise ValueError("运行句柄快照稳定身份无效")
            try:
                ref = cls(prefix=expected_prefix).parse(handle)
            except ValueError as error:
                raise ValueError("运行句柄快照句柄无效") from error
            if ref in source_ids_by_ref or canonical_id in refs_by_source_id:
                raise ValueError("运行句柄快照包含重复映射")
            source_ids_by_ref[ref] = canonical_id
            refs_by_source_id[canonical_id] = ref

        return cls(
            prefix=expected_prefix,
            source_ids_by_ref=source_ids_by_ref,
            refs_by_source_id=refs_by_source_id,
            next_ref=next_ref,
        )

    def _raise_invalid(self, handle: object) -> NoReturn:
        del handle
        if not self.source_ids_by_ref:
            raise ValueError("当前没有有效运行句柄；请先浏览或搜索来源")
        max_ref = max(self.source_ids_by_ref)
        if self.prefix is None:
            valid_range = f"1..{max_ref}"
        else:
            valid_range = f"{self.prefix}1..{self.prefix}{max_ref}"
        raise ValueError(
            f"无效的运行句柄；当前有效范围为 {valid_range}，"
            "请使用当前执行范围内工具返回的句柄",
        )
