"""申万一级行业映射的前置查表（规划者信号）。

读取 ``data/sw_l1_full_mapping.csv``（列：secCode / industry / sw_l1 /
sw_l1_full / 来源 / 补全质量；UTF-8 BOM），按公司代码取行业归属，
注入规划者的 workflow_message。模式对齐 LightGBM 前置确定性调用：
只出信号，不出假设；查不到或读表异常时返回 None / 抛错，由调用方
观测降级，不阻塞 Agent 运行。
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

from xunjianagent.risk_hypothesis.types import IndustrySignal

_MAPPING_PATH = (
    Path(__file__).parent / "data" / "sw_l1_full_mapping.csv"
)

_MAPPING_CACHE: dict[str, dict[str, IndustrySignal]] | None = None

_CODE_PREFIX = re.compile(r"^(\d{6})")


class IndustryMappingError(RuntimeError):
    """行业映射表缺失或不可读。"""


def _load_mapping(csv_path: Path) -> dict[str, IndustrySignal]:
    """惰性加载并按 6 位证券代码建索引（sw_l1_full 恒有值，Wind 补全行
    的 sw_l1 为空，故代码统一取 sw_l1_full）。"""
    if not csv_path.is_file():
        raise IndustryMappingError(f"行业映射表不存在：{csv_path}")
    mapping: dict[str, IndustrySignal] = {}
    try:
        with open(csv_path, encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                sec_code = (row.get("secCode") or "").strip()
                industry = (row.get("industry") or "").strip()
                sw_code = (row.get("sw_l1_full") or "").strip()
                if not sec_code or not industry or not sw_code:
                    continue
                mapping[sec_code] = IndustrySignal(
                    industry_name=industry,
                    sw_l1_code=sw_code,
                    source=(row.get("来源") or "").strip(),
                    quality=(row.get("补全质量") or "").strip(),
                )
    except (OSError, csv.Error, UnicodeError) as error:
        raise IndustryMappingError(
            f"行业映射表读取失败：{type(error).__name__}: {error}",
        ) from error
    return mapping


def find_industry(
    company_code: str,
    csv_path: Path | None = None,
) -> IndustrySignal | None:
    """按公司代码查申万一级行业归属；未命中返回 None。

    company_code 兼容 ``000726.SZ`` / ``000726`` 两种形态，
    统一取 6 位数字前缀与 secCode 匹配。
    """
    global _MAPPING_CACHE
    path = csv_path or _MAPPING_PATH
    if _MAPPING_CACHE is None or csv_path is not None:
        # 显式传入路径（测试用）时不污染全局缓存
        mapping = _load_mapping(path)
        if csv_path is None:
            _MAPPING_CACHE = mapping
    else:
        mapping = _MAPPING_CACHE

    matched = _CODE_PREFIX.match(company_code.strip())
    if matched is None:
        return None
    return mapping.get(matched.group(1))
