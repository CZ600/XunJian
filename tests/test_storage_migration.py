"""SQLite 工作流存储的 schema 兼容性校验。"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from xunjianagent.workflow import WorkflowStateError
from xunjianagent.workflow.storage import SQLiteWorkflowStorage


def test_legacy_risk_schema_is_rejected_without_modifying_database(
    tmp_path: Path,
) -> None:
    database = tmp_path / "legacy.sqlite3"
    with sqlite3.connect(database) as connection:
        connection.execute(
            """
            CREATE TABLE risk_hypotheses (
                task_id TEXT NOT NULL,
                risk_id TEXT NOT NULL,
                description TEXT NOT NULL,
                status TEXT NOT NULL,
                PRIMARY KEY (task_id, risk_id)
            )
            """,
        )
    before = database.read_bytes()

    with pytest.raises(WorkflowStateError, match="重新初始化"):
        SQLiteWorkflowStorage(database=database)

    assert database.read_bytes() == before


def test_new_schema_can_be_created_and_reopened(tmp_path: Path) -> None:
    database = tmp_path / "workflow.sqlite3"
    SQLiteWorkflowStorage(database=database)
    SQLiteWorkflowStorage(database=database)

    with sqlite3.connect(database) as connection:
        assert {
            row[1] for row in connection.execute("PRAGMA table_info(risk_points)")
        } >= {"risk_point_id", "hypothesis_id", "risk_type", "status"}
        assert {
            row[1]
            for row in connection.execute(
                "PRAGMA table_info(verification_conclusions)",
            )
        } >= {"risk_point_id", "overview", "conclusion"}


def test_partial_new_schema_is_rejected_immediately(tmp_path: Path) -> None:
    database = tmp_path / "partial.sqlite3"
    with sqlite3.connect(database) as connection:
        connection.execute(
            "CREATE TABLE assessment_tasks (task_id TEXT PRIMARY KEY)",
        )
        connection.execute(
            """
            CREATE TABLE risk_hypotheses (
                task_id TEXT, hypothesis_id TEXT, description TEXT,
                risk_type TEXT, reason TEXT, status TEXT
            )
            """,
        )

    with pytest.raises(WorkflowStateError, match="不符合当前格式"):
        SQLiteWorkflowStorage(database=database)
