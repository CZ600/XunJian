#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
export_company_list.py —— 从公司信息库索引目录生成前端公司选择列表。

扫描 ``output/toc_extract``（可 --dir 指定）下全部 *_索引.json，按公司聚合出
code / name / industry，重写 ``front/src/data/testCompanies.ts``：
- code：索引里的 company_code（去重升序）；
- name：优先取 ``test-dataset/test_case_library_10.csv`` 的官方全称；否则从
  该公司年报等文件的 preview 文本中以“……有限公司”句式投票提取（对已知名单
  验证准确率 100%、覆盖率 358/359）；仍缺失时用代码兜底；
- industry：优先取测试集 CSV 的「行业」列；缺失时回退到申万行业映射表
  ``xunjianagent/risk_hypothesis/data/sw_l1_full_mapping.csv``（按 6 位代码
  secCode 匹配，取可读的 industry 列），使信息库公司基本都能显示行业，
  前端对空值不渲染行业列。

索引库变更后重跑本脚本即可同步前端列表：

    uv run python -m scripts.indexing.export_company_list [--dir output/toc_extract]

每家公司同时导出 ``pinyin``（全拼连写）与 ``pinyin_short``（首字母串，
即分组字母依据），供前端做拼音模糊搜索与 A-Z 筛选，运行时无需再引入
拼音库。
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

from pypinyin import Style, lazy_pinyin

_PROJECT = Path(__file__).resolve().parents[2]
_DEFAULT_DIR = _PROJECT / "output" / "toc_extract"
_CASE_CSV = _PROJECT / "test-dataset" / "test_case_library_10.csv"
_SW_MAPPING_CSV = (
    _PROJECT / "xunjianagent" / "risk_hypothesis" / "data" / "sw_l1_full_mapping.csv"
)
_OUT_TS = _PROJECT / "front" / "src" / "data" / "testCompanies.ts"

# 6 位证券代码（如 000726.SZ / 000726 均取 000726），用于行业映射表匹配。
_RE_CODE6 = re.compile(r"^(\d{6})")

# 公司全称识别：中文/字母数字（含括号）4~28 字，以“股份有限公司/有限责任公司”结尾。
_RE_NAME = re.compile(
    r"([\u4e00-\u9fffA-Za-z0-9（）()]{4,28}?(?:股份|集团)?有限公司)"
)
# 这些前缀会把句子里非名称的部分带进来（如“保证年度报告内容的真实…”），排除。
_RE_JUNK_PREFIX = re.compile(r"^(本公司|该公司|上市公司|保证|报告期内|根据|鉴于)")


def load_case_csv() -> dict[str, dict[str, str]]:
    """读 test_case_library_10.csv：code -> {name, industry}。"""
    import csv

    out: dict[str, dict[str, str]] = {}
    if not _CASE_CSV.is_file():
        return out
    with open(_CASE_CSV, encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            code = (row.get("证券代码") or "").strip()
            if code:
                out[code] = {
                    "name": (row.get("公司名") or "").strip(),
                    "industry": (row.get("行业") or "").strip(),
                }
    return out


def load_sw_industry() -> dict[str, str]:
    """读申万行业映射表：6 位 secCode -> 可读行业名（industry 列）。

    该表行数远多于测试集，作为信息库公司的行业兜底源；读取失败或缺失时
    返回空字典（行业留空），不阻塞导出。
    """
    import csv

    out: dict[str, str] = {}
    if not _SW_MAPPING_CSV.is_file():
        return out
    try:
        with open(_SW_MAPPING_CSV, encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                sec_code = (row.get("secCode") or "").strip()
                industry = (row.get("industry") or "").strip()
                if not sec_code or not industry:
                    continue
                out[sec_code] = industry
    except (OSError, csv.Error, UnicodeError):
        return out
    return out


def guess_name(previews: list[str]) -> str | None:
    """从多条 preview 里投票选出出现最多的公司全称。"""
    votes: collections.Counter[str] = collections.Counter()
    for pv in previews[:400]:
        for m in _RE_NAME.findall(pv):
            m = m.strip()
            if len(m) >= 6 and not _RE_JUNK_PREFIX.match(m):
                votes[m] += 1
    return votes.most_common(1)[0][0] if votes else None


def pinyin_fields(name: str) -> tuple[str, str]:
    """公司全称 -> (全拼连写小写, 拼音首字母串)。非中文原样保留。"""
    py = lazy_pinyin(name)
    full = "".join(p for p in py).lower()
    short = "".join(
        p[0] for p in lazy_pinyin(name, style=Style.FIRST_LETTER)
    ).lower()
    return full, short


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(_DEFAULT_DIR), help="索引 JSON 目录")
    args = ap.parse_args()

    previews_by_company: dict[str, list[str]] = collections.defaultdict(list)
    files = sorted(Path(args.dir).glob("*_索引.json"))
    for f in files:
        try:
            data = json.load(open(f, encoding="utf-8"))
        except Exception as exc:
            print(f"! 跳过坏文件 {f.name}: {exc}", file=sys.stderr)
            continue
        comp = data.get("company_code")
        if not comp:
            continue
        bucket = previews_by_company[comp]
        for e in data.get("toc_entries", []):
            pv = e.get("preview")
            if pv:
                bucket.append(pv)

    case_meta = load_case_csv()
    sw_industry = load_sw_industry()
    rows = []
    named_by_guess = 0
    fallback = 0
    for comp in sorted(previews_by_company):
        meta = case_meta.get(comp, {})
        name = meta.get("name") or ""
        industry = meta.get("industry") or ""
        match6 = _RE_CODE6.match(comp)
        if not industry and match6:
            industry = sw_industry.get(match6.group(1)) or ""
        if not name:
            name = guess_name(previews_by_company[comp]) or ""
            if name:
                named_by_guess += 1
        if not name:
            name = comp  # 代码兜底：宁可显示代码也不空着
            fallback += 1
        rows.append((comp, name, industry))

    lines = [
        "/**",
        " * 公司信息库索引中的全部公司，供「新建研判任务」时下拉选择。",
        " *",
        " * 本文件由 scripts/indexing/export_company_list.py 自动生成，",
        " * 数据源为 output/toc_extract 索引目录；索引库变更后请重跑脚本，",
        " * 不要手工编辑本文件。",
        " */",
        "",
        "export interface TestCompany {",
        "\t/** 证券代码，例如 000038.SZ。 */",
        "\tcode: string;",
        "\t/** 公司全称（从年报 preview 自动提取或来自测试集清单）。 */",
        "\tname: string;",
        "\t/** 所属行业：优先测试集 CSV，缺失回退申万行业映射表；个别无归属为空串。 */",
        "\tindustry: string;",
        "\t/** 名称全拼连写（小写），供拼音模糊搜索。 */",
        "\tpinyin: string;",
        "\t/** 拼音首字母串，同时是其 A-Z 分组依据（首字母大写）。 */",
        "\tpinyinShort: string;",
        "}",
        "",
        "/** 全部公司，按证券代码升序排列。 */",
        "export const TEST_COMPANIES: readonly TestCompany[] = [",
    ]
    for code, name, industry in rows:
        esc = lambda s: s.replace("\\", "\\\\").replace("'", "\\'")
        ind = f", industry: '{esc(industry)}'" if industry else ", industry: ''"
        full, short = pinyin_fields(name)
        lines.append(
            f"\t{{ code: '{esc(code)}', name: '{esc(name)}'{ind}, "
            f"pinyin: '{full}', pinyinShort: '{short}' }},"
        )
    lines += [
        "] as const;",
        "",
        "/** 按证券代码精确匹配公司，找不到返回 null。 */",
        "export function findTestCompanyByCode(code: string): TestCompany | null {",
        "\tconst trimmed = code.trim();",
        "\tif (!trimmed) return null;",
        "\treturn TEST_COMPANIES.find((item) => item.code === trimmed) ?? null;",
        "}",
        "",
    ]
    _OUT_TS.write_text("\n".join(lines), encoding="utf-8")
    with_industry = sum(1 for _, _, ind in rows if ind)
    print(f"已生成 {_OUT_TS}")
    print(f"公司总数 {len(rows)}（含行业标注 {with_industry}，"
          f"preview 自动取名 {named_by_guess}，代码兜底 {fallback}）")


if __name__ == "__main__":
    main()
