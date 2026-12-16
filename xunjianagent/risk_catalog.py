"""风险标签目录的只读查询。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


CATALOG_PATH = (
    Path(__file__).parent / "risk_hypothesis" / "data" / "risk_catalog.json"
)

_catalog_cache: dict[str, Any] | None = None

_CHECK_MODE_PATHS = {
    "quantitative": "三大表与C区附注科目勾稽",
    "textual": "A区对应章节原文阅读比对",
    "mixed": "三大表/C区勾稽 + A区章节阅读",
}


def load_catalog() -> dict[str, Any]:
    """惰性加载风险标签目录。"""

    global _catalog_cache
    if _catalog_cache is not None:
        return _catalog_cache
    if CATALOG_PATH.is_file():
        with open(CATALOG_PATH, "r", encoding="utf-8") as fh:
            _catalog_cache = json.load(fh)
    else:
        _catalog_cache = {"entries": []}
    return _catalog_cache


def catalog_entries() -> tuple[dict[str, Any], ...]:
    """返回目录中的二级条目。"""

    return tuple(load_catalog().get("entries", ()))


def primary_categories() -> tuple[str, ...]:
    """按目录首次出现顺序返回一级标签。"""

    categories: list[str] = []
    seen: set[str] = set()
    for entry in catalog_entries():
        category = str(entry.get("primary_category", "")).strip()
        if category and category not in seen:
            seen.add(category)
            categories.append(category)
    return tuple(categories)


def entries_for_primary(primary_category: str) -> tuple[dict[str, Any], ...]:
    """返回一级标签下的全部二级条目。"""

    return tuple(
        entry
        for entry in catalog_entries()
        if entry.get("primary_category") == primary_category
    )


def entry_by_secondary_name(standard_name: str) -> dict[str, Any] | None:
    """按二级标签名返回目录条目。"""

    return next(
        (
            entry
            for entry in catalog_entries()
            if entry.get("standard_name") == standard_name
        ),
        None,
    )


def is_primary_category(value: str) -> bool:
    """判断值是否为有效一级标签。"""

    return value in primary_categories()


def primary_for_risk_type(value: str) -> str | None:
    """把一级或二级风险标签解析为所属一级标签。

    自由文本和空值返回 ``None``；调用方可据此决定是否使用历史数据兼容
    回退，而不会把未知标签静默猜成某个风险组。
    """

    normalized = value.strip()
    if not normalized:
        return None
    if is_primary_category(normalized):
        return normalized
    entry = entry_by_secondary_name(normalized)
    if entry is None:
        return None
    primary = str(entry.get("primary_category", "")).strip()
    return primary or None


def navigation_for(entry: dict[str, Any]) -> str:
    """返回条目的默认核查路径，目录未填写时使用类型默认值。"""

    return str(entry.get("navigation") or _CHECK_MODE_PATHS.get(
        str(entry.get("check_mode", "mixed")),
        _CHECK_MODE_PATHS["mixed"],
    ))
