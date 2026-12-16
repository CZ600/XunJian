"""标签体系替换（120 条清单 → 标签体系2）的验收测试。

对应 .scratch/planner-executor-split/issues/02-tag-system-swap.md。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.catalog.generate_tag_catalog import build_entries
from xunjianagent.risk_hypothesis.prompts import _build_risk_catalog_section
from xunjianagent.tools.toc_sources import _load_catalog, get_risk_type_details

DATA_DIR = Path(__file__).parents[1] / "xunjianagent" / "risk_hypothesis" / "data"


def _catalog_entries() -> list[dict]:
    return _load_catalog().get("entries", [])


def test_catalog_is_tag_system_v2() -> None:
    catalog = _load_catalog()
    assert catalog["version"] == "2.0"
    entries = catalog["entries"]
    assert catalog["total"] == len(entries) == 54

    names = [entry["standard_name"] for entry in entries]
    assert len(set(names)) == 54, "standard_name 不应重复"
    assert "其他重大风险" in names, "缺少一级兜底条目"

    categories = {entry["primary_category"] for entry in entries}
    assert len(categories) == 12

    modes = {entry["check_mode"] for entry in entries}
    assert modes <= {"quantitative", "textual", "mixed"}
    assert modes == {"quantitative", "textual", "mixed"}, "三态应齐备"

    # 旧清单专有字段不再出现
    assert all("case_count" not in entry for entry in entries)


def test_check_mode_samples() -> None:
    entries = {e["standard_name"]: e for e in _catalog_entries()}
    assert entries["毛利率异动"]["check_mode"] == "quantitative"
    assert entries["披露不准确"]["check_mode"] == "textual"
    assert entries["研发支出与资本化异常"]["check_mode"] == "mixed"
    # 兜底条目无类型标注，按混合处理
    assert entries["其他重大风险"]["check_mode"] == "mixed"


def test_numbered_definition_split() -> None:
    entries = {e["standard_name"]: e for e in _catalog_entries()}
    members = entries["中介机构执业异常"]["members"]
    assert members[0] == "审计出具非无保留意见"
    assert any("审计费用异常" in m for m in members)
    assert all(not m.startswith(("1、", "2、")) for m in members)


def test_conversion_from_rows_matches_file(tmp_path: Path) -> None:
    """从 xlsx 解析出的条目应与仓库内 JSON 完全一致（幂等）。"""
    from scripts.catalog.generate_tag_catalog import _read_sheet_rows

    rows = _read_sheet_rows(DATA_DIR / "标签体系2.xlsx")
    entries = build_entries(rows)
    with open(DATA_DIR / "risk_catalog.json", encoding="utf-8") as fh:
        persisted = json.load(fh)
    assert entries == persisted["entries"]


def test_catalog_section_renders_type_markers() -> None:
    section = _build_risk_catalog_section()
    assert "[数值型]" in section
    assert "[文本型]" in section
    assert "[数值型/文本型]" in section
    assert "- 毛利率异动 [数值型]  默认核查: 三大表与C区附注科目勾稽" in section
    assert "案例片段" not in section
    assert "## 财务风险" in section and "## 退市风险" in section


def _chunk_payload(chunk: object) -> dict:
    return json.loads(chunk.content[0].text)


def test_get_risk_type_details_by_standard_name() -> None:
    payload = _chunk_payload(get_risk_type_details("毛利率异动"))
    assert payload["ok"] is True
    assert payload["granularity"] == "secondary"
    assert payload["check_mode"] == "quantitative"
    assert payload["primary_category"] == "财务风险"
    assert payload["members"]


def test_get_risk_type_details_old_name_degrades() -> None:
    payload = _chunk_payload(get_risk_type_details("资产受限/冻结/查封"))
    assert payload["ok"] is False
    assert payload["errors"][0]["type"] == "risk_not_found"
