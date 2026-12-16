"""风险类型先验权重查表（融合打分体系消费的单一事实源）。

读取 ``data/risk_prior.csv``（由 ``scripts/risk_prior/build_risk_prior.py``
离线聚合生成；长表列 kind / tag / tag_key / primary_category / n_docs /
n_companies / p_composition / beta_raw / beta；UTF-8 BOM）。模式对齐
``industry_stats.py``：惰性加载 + 模块级缓存，显式传入路径（测试用）
不污染全局缓存。

``normalize_tag_name`` 的权威定义在本模块：目录 ``资金体外循环 / 占用嫌疑``
（斜杠带空格）与案例库 ``资金体外循环/占用嫌疑``（无空格）必须归一为
同一键，构建脚本与本查表层共用，保证聚合与查询永不漂移。

查表语义：``lookup_risk_prior`` 只按归一键查 TAG 行，未命中返回 None；
一级分类行与全局回退由调用方（融合层）按其聚合语义使用。表缺失或
不可读抛 ``RiskPriorError``，由调用方观测降级。
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

_PRIOR_PATH = Path(__file__).parent / "data" / "risk_prior.csv"

_TABLE_CACHE: dict[str, "RiskPriorEntry"] | None = None
_CATEGORY_CACHE: dict[str, "RiskPriorEntry"] | None = None


class RiskPriorError(RuntimeError):
    """风险先验权重表缺失或不可读。"""


@dataclass(frozen=True, slots=True)
class RiskPriorEntry:
    """先验权重表的一行（TAG 行或一级分类锚行）。"""

    kind: str
    """行类型：tag（54 条目录 TAG）或 category（12 条一级分类锚）。"""

    tag: str
    """展示名；TAG 行为目录 standard_name 原名，分类行为分类名。"""

    tag_key: str
    """归一后的查表键（分类行与 tag 同名）。"""

    primary_category: str
    n_docs: int
    n_companies: int
    beta: float
    """收缩后的构成比对数权重；量纲见 meta.json weight_scale。"""


def normalize_tag_name(name: str) -> str:
    """TAG 名称归一：压缩空白并去掉斜杠两侧空格，用于跨库匹配。"""
    text = re.sub(r"\s+", " ", name.strip())
    return re.sub(r"\s*/\s*", "/", text)


def _load_table(
    csv_path: Path,
) -> tuple[dict[str, RiskPriorEntry], dict[str, RiskPriorEntry]]:
    """解析先验长表，返回 (TAG 键索引, 分类名索引)。"""
    tag_index: dict[str, RiskPriorEntry] = {}
    category_index: dict[str, RiskPriorEntry] = {}
    try:
        with open(csv_path, encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                tag_key = (row.get("tag_key") or "").strip()
                kind = (row.get("kind") or "").strip()
                category = (row.get("primary_category") or "").strip()
                if not tag_key or kind not in {"tag", "category"}:
                    continue
                try:
                    entry = RiskPriorEntry(
                        kind=kind,
                        tag=(row.get("tag") or "").strip(),
                        tag_key=tag_key,
                        primary_category=category,
                        n_docs=int(row.get("n_docs") or 0),
                        n_companies=int(row.get("n_companies") or 0),
                        beta=float(row.get("beta") or 0.0),
                    )
                except (TypeError, ValueError):
                    continue
                if kind == "tag":
                    tag_index[tag_key] = entry
                else:
                    category_index[tag_key] = entry
    except (OSError, csv.Error) as error:
        raise RiskPriorError(
            f"风险先验权重表读取失败：{type(error).__name__}：{error}",
        ) from error
    if not tag_index:
        raise RiskPriorError(f"风险先验权重表为空或缺失：{csv_path}")
    return tag_index, category_index


def _cached_tables(
    csv_path: Path | None,
) -> tuple[dict[str, RiskPriorEntry], dict[str, RiskPriorEntry]]:
    global _TABLE_CACHE, _CATEGORY_CACHE
    path = csv_path or _PRIOR_PATH
    if _TABLE_CACHE is None or csv_path is not None:
        # 显式传入路径（测试用）时不污染全局缓存
        tag_index, category_index = _load_table(path)
        if csv_path is None:
            _TABLE_CACHE = tag_index
            _CATEGORY_CACHE = category_index
        return tag_index, category_index
    assert _CATEGORY_CACHE is not None
    return _TABLE_CACHE, _CATEGORY_CACHE


def lookup_risk_prior(
    risk_type: str,
    csv_path: Path | None = None,
) -> RiskPriorEntry | None:
    """按风险类型名查 TAG 行（归一匹配）；未命中返回 None。"""
    key = normalize_tag_name(risk_type)
    if not key:
        return None
    tag_index, _ = _cached_tables(csv_path)
    return tag_index.get(key)


def lookup_category_prior(
    primary_category: str,
    csv_path: Path | None = None,
) -> RiskPriorEntry | None:
    """按一级分类名查分类锚行；未命中返回 None。"""
    _, category_index = _cached_tables(csv_path)
    return category_index.get(primary_category.strip())


def global_fallback_beta(csv_path: Path | None = None) -> float:
    """全部 TAG 行 beta 的算术平均，用作未命中风险类型的回退权重。"""
    tag_index, _ = _cached_tables(csv_path)
    return sum(entry.beta for entry in tag_index.values()) / len(tag_index)


def prior_table_path() -> Path:
    """默认先验表路径（供诊断与观测输出）。"""
    return _PRIOR_PATH
