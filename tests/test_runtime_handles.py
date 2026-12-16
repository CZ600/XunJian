"""运行短句柄公共注册逻辑的行为测试。"""

from __future__ import annotations

import pytest

from xunjianagent.tools.runtime_handles import RuntimeHandleRegistry
from xunjianagent.tools.context import CompanyEntryAccess
from xunjianagent.tools.context import CaseSourceAccess


def test_entry_registry_assigns_stable_e_handles_and_restores_them() -> None:
    registry = RuntimeHandleRegistry(prefix="E")

    assert registry.register("toc:doc-a:P10") == "E1"
    assert registry.register("toc:doc-a:P10") == "E1"
    assert registry.register("acc:doc-a:营业收入:P40") == "E2"
    assert registry.resolve("E1") == "toc:doc-a:P10"
    assert registry.resolve("E2") == "acc:doc-a:营业收入:P40"

    restored = RuntimeHandleRegistry.from_snapshot(registry.snapshot())
    assert restored.resolve("E1") == "toc:doc-a:P10"
    assert restored.register("toc:doc-b:P10") == "E3"


def test_entry_registry_rejects_non_e_handles_without_leaking_canonical_ids() -> None:
    registry = RuntimeHandleRegistry(prefix="E")
    registry.register("toc:doc-a:P10")

    for value in ("toc:doc-a:P10", "acc:doc-a:x:P20", "e1", "E0", "E01", 1, True):
        with pytest.raises(ValueError) as error:
            registry.resolve(value)
        assert "toc:" not in str(error.value)
        assert "acc:" not in str(error.value)


def test_integer_registry_keeps_case_ref_contract() -> None:
    registry = RuntimeHandleRegistry()

    assert registry.register("case:a") == 1
    assert registry.register("case:a") == 1
    assert registry.register("case:b") == 2
    assert registry.resolve(1) == "case:a"
    with pytest.raises(ValueError):
        registry.resolve("1")


def test_company_entry_access_uses_the_shared_entry_registry() -> None:
    access = CompanyEntryAccess()

    assert access.register("toc:doc-a:P10") == "E1"
    assert access.resolve("E1") == "toc:doc-a:P10"
    restored = CompanyEntryAccess.from_snapshot(access.snapshot())
    assert restored.resolve("E1") == "toc:doc-a:P10"


def test_case_source_access_uses_shared_snapshot_without_changing_case_refs() -> None:
    access = CaseSourceAccess()
    assert access.register("case:a") == 1
    access.record_read(1)

    restored = CaseSourceAccess.from_snapshot(access.snapshot())
    assert restored.resolve(1) == "case:a"
    assert restored.resolve_read(1) == "case:a"
    assert restored.register("case:b") == 2
