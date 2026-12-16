"""回测选样的公共读取件：样本表、证券代码补齐、年报索引覆盖扫描。

样本表 ``train_samples_v6_clean.csv`` 的 ``code`` 列为无后缀数字，
``split`` 已内嵌；TOC 索引目录（``output/toc_extract``）为平铺文件，
命名 ``{证券代码}_{年份}_{文档类型}_cn_{公告ID}_索引.json``。本模块把
两侧统一到"证券代码×年份"键空间，供选样器、装配编排与结局核验共用。
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
"""项目根目录（脚本相对路径与 XUNJIAN_API_* 的基准目录口径一致）。"""

DEFAULT_SAMPLES_CSV = (
    REPO_ROOT / "xunjianagent" / "LightGBM" / "data" / "train_samples_v6_clean.csv"
)
DEFAULT_TOC_DIRECTORY = REPO_ROOT / "output" / "toc_extract"

_INDEX_NAME_PATTERN = re.compile(
    r"^(\d{6}\.(?:SZ|SH|BJ))_(\d{4})_annual_report_",
)


@dataclass(frozen=True, slots=True)
class TrainSampleRow:
    """样本表一行的最小投影（仅回测口径需要的列）。"""

    code: str
    secucode: str
    split: str
    fy: int
    report_type: str
    disclosure_date: date
    label: int
    industry: str


def to_secucode(code: str) -> str:
    """无后缀证券代码补齐为 6 位 + 交易所后缀（6 开头沪、8/4 开头北、其余深）。"""
    digits = code.strip().zfill(6)
    if digits.startswith("6"):
        suffix = ".SH"
    elif digits.startswith(("8", "4")):
        suffix = ".BJ"
    else:
        suffix = ".SZ"
    return digits + suffix


def load_train_samples(csv_path: Path) -> list[TrainSampleRow]:
    """读取样本表；跳过日期或数值不合法的行并保持文件序。"""
    rows: list[TrainSampleRow] = []
    with open(csv_path, encoding="utf-8-sig", newline="") as handle:
        for raw in csv.DictReader(handle):
            try:
                rows.append(
                    TrainSampleRow(
                        code=str(raw["code"]).strip(),
                        secucode=to_secucode(str(raw["code"])),
                        split=str(raw["split"]).strip(),
                        fy=int(raw["fy"]),
                        report_type=str(raw["report_type"]).strip(),
                        disclosure_date=date.fromisoformat(str(raw["t"]).strip()),
                        label=int(raw["label"]),
                        industry=str(raw.get("industry") or "").strip(),
                    ),
                )
            except (KeyError, TypeError, ValueError):
                continue
    return rows


def scan_annual_index_coverage(toc_directory: Path) -> dict[str, set[int]]:
    """扫描 TOC 索引目录，返回 证券代码 → 有年报索引的年份集合。"""
    coverage: dict[str, set[int]] = {}
    if not toc_directory.is_dir():
        return coverage
    for entry in toc_directory.iterdir():
        if not entry.is_file():
            continue
        matched = _INDEX_NAME_PATTERN.match(entry.name)
        if matched is None:
            continue
        coverage.setdefault(matched.group(1), set()).add(int(matched.group(2)))
    return coverage
