"""基准报告期披露年解析。

把任务的基准报告期（报告类型 + 披露年）与文档信息库、量化模型特征表
对齐：披露年即文档信息库索引年份（如 2024 目录的年报 = 2023 年度报告，
披露日 2024-03-29，索引年份 2024），也是特征表样本披露日年份。
"""

from __future__ import annotations

from collections.abc import Callable

from xunjianagent.sources import TocIndexTool

# 报告类型 → 文档信息库索引的 doc_type 映射。
REPORT_TYPE_TO_DOC_TYPE = {
    "年报": "annual_report",
    "一季报": "q1_report",
    "半年报": "semi_report",
    "三季报": "q3_report",
}


def build_benchmark_resolver(
    toc_index: TocIndexTool,
) -> Callable[[str, str], int | None]:
    """构造基准报告期披露年解析器（输入公司代码、报告类型）。

    从文档信息库查该报告类型的最新披露年（索引年份），供执行层在任务
    创建时固化基准、存量任务读取时惰性回填。
    """

    def resolve(company_code: str, report_type: str) -> int | None:
        doc_type = REPORT_TYPE_TO_DOC_TYPE.get(report_type, "annual_report")
        return toc_index.latest_period(company_code, doc_type)

    return resolve
