#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""将「标签体系2.xlsx」转换为 risk_catalog.json v2.0。

输入：xunjianagent/risk_hypothesis/data/标签体系2.xlsx
     （表头：一级标签 / 二级标签 / 定义描述 / 类型；一级标签列因合并单元格
       为空时继承上一行；「其他重大风险」无二级标签，作一级兜底条目）
输出：xunjianagent/risk_hypothesis/data/risk_catalog.json

条目 schema 沿用 v1.0 并替换内容：
- primary_category = 一级标签
- standard_name    = 二级标签（兜底条目 = 一级标签名）
- members          = 定义描述按换行与「数字、」编号拆条
- check_mode       = quantitative / textual / mixed（新增字段，来自「类型」列）
- navigation       = 置空（由提示词构建器按 check_mode 合成默认核查路径）
- case_count       = 移除（新体系无案例频次）

仅用标准库解析 xlsx（zipfile + ElementTree），幂等可重跑。
"""

from __future__ import annotations

import json
import re
import sys
import zipfile
from pathlib import Path
from xml.etree import ElementTree

PROJECT_ROOT = Path(__file__).resolve().parents[2]
XLSX_PATH = (
    PROJECT_ROOT / "xunjianagent" / "risk_hypothesis" / "data" / "标签体系2.xlsx"
)
OUTPUT_PATH = (
    PROJECT_ROOT / "xunjianagent" / "risk_hypothesis" / "data" / "risk_catalog.json"
)

_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_CHECK_MODE_MAP = {
    "数值型": "quantitative",
    "文本型": "textual",
    "数值型/文本型": "mixed",
}
_CATCHALL_CATEGORY = "其他重大风险"


def _column_index(cell_ref: str) -> int:
    """A1 式引用 → 0 基列号。"""
    letters = re.match(r"([A-Z]+)", cell_ref).group(1)
    index = 0
    for ch in letters:
        index = index * 26 + (ord(ch) - ord("A") + 1)
    return index - 1


def _load_shared_strings(archive: zipfile.ZipFile) -> list[str]:
    try:
        root = ElementTree.fromstring(archive.read("xl/sharedStrings.xml"))
    except KeyError:
        return []
    values: list[str] = []
    for si in root.findall(f"{_NS}si"):
        values.append("".join(t.text or "" for t in si.iter(f"{_NS}t")))
    return values


def _read_sheet_rows(xlsx_path: Path) -> list[list[str]]:
    """读取第一个工作表，返回每行前 4 列的字符串值（空单元格为 ''）。"""
    with zipfile.ZipFile(xlsx_path) as archive:
        shared = _load_shared_strings(archive)
        sheet_names = sorted(
            name for name in archive.namelist()
            if name.startswith("xl/worksheets/sheet")
        )
        root = ElementTree.fromstring(archive.read(sheet_names[0]))

    rows: list[list[str]] = []
    for row in root.iter(f"{_NS}row"):
        cells = ["", "", "", ""]
        for cell in row.findall(f"{_NS}c"):
            position = _column_index(cell.get("r", "A1"))
            if position >= len(cells):
                continue
            cell_type = cell.get("t")
            if cell_type == "s":
                value = cell.find(f"{_NS}v")
                if value is not None:
                    cells[position] = shared[int(value.text)]
            elif cell_type == "inlineStr":
                inline = cell.find(f"{_NS}is")
                if inline is not None:
                    cells[position] = "".join(
                        t.text or "" for t in inline.iter(f"{_NS}t")
                    )
            else:
                value = cell.find(f"{_NS}v")
                if value is not None:
                    cells[position] = value.text or ""
        rows.append([value.strip() for value in cells])
    return rows


def _split_members(description: str) -> list[str]:
    """定义描述拆条：按换行分段，去掉段首「数字、」编号。"""
    pieces = [piece.strip() for piece in re.split(r"\n+", description)]
    members = []
    for piece in pieces:
        if not piece:
            continue
        members.append(re.sub(r"^\d+、", "", piece))
    return members


def _check_mode_of(type_text: str) -> str:
    normalized = type_text.replace(" ", "").rstrip("/")
    if normalized in _CHECK_MODE_MAP:
        return _CHECK_MODE_MAP[normalized]
    raise ValueError(f"无法识别的类型标注：{type_text!r}")


def build_entries(rows: list[list[str]]) -> list[dict]:
    entries: list[dict] = []
    current_category = ""
    for row in rows:
        category, secondary, description, type_text = (
            row + ["", "", "", ""]
        )[:4]
        if category == "一级标签" and secondary == "二级标签":
            continue  # 表头
        if category:
            current_category = category  # 合并单元格：空值继承上一行
        if not current_category:
            continue
        if not secondary:
            # 兜底条目：仅有一级标签（如「其他重大风险」）
            if current_category != _CATCHALL_CATEGORY or description or type_text:
                print(
                    f"警告：跳过无二级标签的异常行：{row!r}",
                    file=sys.stderr,
                )
                continue
            standard_name, members, check_mode = (
                current_category, [], "mixed",
            )
        else:
            standard_name = secondary
            members = _split_members(description)
            check_mode = _check_mode_of(type_text)
        entries.append({
            "id": f"TAG{len(entries) + 1:03d}",
            "primary_category": current_category,
            "standard_name": standard_name,
            "members": members,
            "check_mode": check_mode,
            "navigation": "",
        })
    return entries


def main() -> int:
    rows = _read_sheet_rows(XLSX_PATH)
    entries = build_entries(rows)

    # ---- 断言（幂等重跑的稳定性保障） ----
    assert len(entries) == 54, f"应为 54 条二级标签，实际 {len(entries)}"
    names = [entry["standard_name"] for entry in entries]
    assert len(set(names)) == len(names), "standard_name 存在重复"
    assert _CATCHALL_CATEGORY in names, "缺少一级兜底条目"
    assert all(
        entry["check_mode"] in _CHECK_MODE_MAP.values() for entry in entries
    ), "check_mode 存在非法值"
    categories = {entry["primary_category"] for entry in entries}
    assert len(categories) == 12, f"应为 12 个一级标签，实际 {len(categories)}"

    payload = {
        "version": "2.0",
        "source": f"标签体系2.xlsx（{_CATCHALL_CATEGORY}为一级兜底条目）",
        "total": len(entries),
        "entries": entries,
    }
    OUTPUT_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"已生成 {OUTPUT_PATH}：{len(entries)} 条 / {len(categories)} 类")
    for category in sorted(categories):
        count = sum(
            1 for entry in entries
            if entry["primary_category"] == category
        )
        print(f"  {category}: {count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
