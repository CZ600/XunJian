"""为案例库公共接口测试创建稳定的最小 SQLite 数据库。"""

from __future__ import annotations

import sqlite3
from pathlib import Path


def create_case_library_database(database: Path) -> Path:
    """创建覆盖分类浏览、候选复用和原文读取行为的案例库。"""

    with sqlite3.connect(database) as connection:
        connection.executescript(
            """
            CREATE TABLE documents (
                document_id TEXT PRIMARY KEY,
                company_code TEXT NOT NULL,
                letter_year INTEGER NOT NULL,
                letter_type TEXT NOT NULL,
                title TEXT NOT NULL,
                status TEXT NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0,
                last_error TEXT,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE results (
                document_id TEXT NOT NULL,
                row_index INTEGER NOT NULL,
                company_code TEXT NOT NULL,
                letter_year INTEGER NOT NULL,
                letter_type TEXT NOT NULL,
                primary_type TEXT NOT NULL,
                secondary_type TEXT NOT NULL,
                performance TEXT NOT NULL,
                original_text TEXT NOT NULL,
                source_pages TEXT NOT NULL,
                PRIMARY KEY (document_id, row_index),
                FOREIGN KEY (document_id) REFERENCES documents(document_id)
                    ON DELETE CASCADE
            );
            """,
        )
        document_id = "000038.SZ_2021_szse_0d10054dfd60442e"
        connection.execute(
            """
            INSERT INTO documents (
                document_id, company_code, letter_year, letter_type, title,
                status, attempts, last_error, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                document_id,
                "000038.SZ",
                2021,
                "年报问询函",
                "关于对深圳大通实业股份有限公司 2020 年年报的问询函",
                "completed",
                0,
                None,
                "2026-01-01T00:00:00+00:00",
            ),
        )
        connection.executemany(
            """
            INSERT INTO results (
                document_id, row_index, company_code, letter_year,
                letter_type, primary_type, secondary_type, performance,
                original_text, source_pages
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                (
                    document_id,
                    7,
                    "000038.SZ",
                    2021,
                    "年报问询函",
                    "财务舞弊风险",
                    "收入与现金流严重背离",
                    "各季度经营活动现金流量净额持续为负且与营业收入变动方向严重背离",
                    "公司各季度经营活动现金流量净额持续为负，且与营业收入变动方向严重背离。",
                    "[7]",
                ),
                (
                    document_id,
                    8,
                    "000038.SZ",
                    2021,
                    "年报问询函",
                    "财务舞弊风险",
                    "商誉减值计提不充分",
                    "商誉减值测试参数和依据披露不充分",
                    "请说明商誉减值测试参数、预测期依据及其合理性。",
                    "[10]",
                ),
                (
                    document_id,
                    9,
                    "000038.SZ",
                    2021,
                    "年报问询函",
                    "财务舞弊风险",
                    "商誉减值计提不充分",
                    "被收购主体亏损但未计提商誉减值",
                    "被收购主体本期亏损，公司仍未计提商誉减值准备。",
                    "[11]",
                ),
            ),
        )
    return database
