"""自进化独立库（``var/evolution.sqlite3``）的建表与存取。

对应 ``.scratch/self-evolution/spec.md`` 的"数据模型"一节：与工作流状态库
``var/workflow-state.sqlite3`` 分离，进化子系统失败不影响研判主线（对齐
ADR-0005 的分离精神）。三张过程表承载结局核验、原因比对与复盘；
``experience_patterns`` 与 ``improvement_proposals`` 自第二期起承载经验聚合
与提案状态机（draft→submitted→approved/rejected→applied）。

本模块原位于 ``scripts/evolution/store.py``，第三期审查台 API 需要在
``xunjianagent`` 下建消费层时提升为运行时包模块（issues/08）；原路径保留
再导出门面。
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EVOLUTION_DATABASE = REPO_ROOT / "var" / "evolution.sqlite3"

# 审查台 API 的读请求与总结管线/回测的写入并发访问同一库：WAL 让读不被
# 写锁阻塞，busy timeout 吸收写写竞争，避免读以 database is locked 失败。
_CONNECTION_TIMEOUT_SECONDS = 10

WINDOW_CONSISTENT = "consistent"
WINDOW_MISMATCH = "mismatch"
WINDOW_UNCHECKED = "unchecked"

# 任务性质（spec"数据模型"：task_outcomes.run_kind）。
RUN_KIND_BACKTEST = "backtest"
RUN_KIND_BACKTEST_REHEARSAL = "backtest-rehearsal"
RUN_KIND_LIVE = "live"

# 提案状态机（spec"数据模型"）：draft→submitted→approved/rejected→applied。
PROPOSAL_STATUS_DRAFT = "draft"
PROPOSAL_STATUS_SUBMITTED = "submitted"
PROPOSAL_STATUS_APPROVED = "approved"
PROPOSAL_STATUS_REJECTED = "rejected"
PROPOSAL_STATUS_APPLIED = "applied"
PROPOSAL_STATUSES = (
    PROPOSAL_STATUS_DRAFT,
    PROPOSAL_STATUS_SUBMITTED,
    PROPOSAL_STATUS_APPROVED,
    PROPOSAL_STATUS_REJECTED,
    PROPOSAL_STATUS_APPLIED,
)

# 提案类型（spec：数据级/目录级/语义级）。
PROPOSAL_TYPE_DATA = "data"
PROPOSAL_TYPE_CATALOG = "catalog"
PROPOSAL_TYPE_SEMANTIC = "semantic"
PROPOSAL_TYPES = (PROPOSAL_TYPE_DATA, PROPOSAL_TYPE_CATALOG, PROPOSAL_TYPE_SEMANTIC)

# 记忆条目状态机（memory-and-skill-evolution spec"已定决策"）：
# draft → active → retired；draft 亦可被驳回（rejected）。
# active → retired 与 live_allowed 变更均须人工操作；总结步只产 draft。
LESSON_STATUS_DRAFT = "draft"
LESSON_STATUS_ACTIVE = "active"
LESSON_STATUS_REJECTED = "rejected"
LESSON_STATUS_RETIRED = "retired"
LESSON_STATUSES = (
    LESSON_STATUS_DRAFT,
    LESSON_STATUS_ACTIVE,
    LESSON_STATUS_REJECTED,
    LESSON_STATUS_RETIRED,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(frozen=True, slots=True)
class TaskOutcomeRow:
    """一次研判任务（或回测任务）的真实结局核验记录。"""

    task_id: str
    run_kind: str
    company_code: str
    benchmark_report_type: str
    benchmark_year: int
    actual_inquired: bool
    window_check: str
    outcome_evidence: dict[str, Any] = field(default_factory=dict)
    window_letters: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class ReasonDiffRow:
    """单个目录标签归一键上的预测/真实比对结果。"""

    task_id: str
    tag_key: str
    predicted: bool
    actual: bool
    category: str
    risk_point_ids: tuple[str, ...] = ()
    letter_refs: tuple[dict[str, Any], ...] = ()
    note: str = ""


@dataclass(frozen=True, slots=True)
class PostmortemRow:
    """单个任务的复盘记录：三维评分与漏报/误报的阶段归因。"""

    task_id: str
    run_kind: str
    calibration: dict[str, Any]
    coverage: dict[str, Any]
    quality: dict[str, Any]
    attribution: list[dict[str, Any]]
    summary: str


@dataclass(frozen=True, slots=True)
class ExperiencePatternRow:
    """跨任务聚合出的一条经验模式（tag×阶段×维度×方向，按 run_kind 分开统计）。"""

    pattern_key: str
    dimension: str
    stage: str
    run_kind: str
    occurrence_count: int
    evidence_task_ids: tuple[str, ...] = ()
    stats: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class LessonRow:
    """一条记忆条目（lesson）：由经验模式总结出的、待人工批准的教训。"""

    pattern_key: str
    dimension: str
    stage: str
    tag_key: str
    statement: str
    evidence: dict[str, Any]
    run_kind: str
    status: str = LESSON_STATUS_DRAFT
    live_allowed: bool = False


_PROCESS_SCHEMA = """
CREATE TABLE IF NOT EXISTS task_outcomes (
    task_id TEXT PRIMARY KEY,
    run_kind TEXT NOT NULL,
    company_code TEXT NOT NULL,
    benchmark_report_type TEXT NOT NULL,
    benchmark_year INTEGER NOT NULL,
    actual_inquired INTEGER NOT NULL,
    window_check TEXT NOT NULL,
    outcome_evidence TEXT NOT NULL,
    window_letters TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS reason_diffs (
    diff_id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id TEXT NOT NULL,
    tag_key TEXT NOT NULL,
    predicted INTEGER NOT NULL,
    actual INTEGER NOT NULL,
    category TEXT NOT NULL,
    risk_point_ids TEXT NOT NULL,
    letter_refs TEXT NOT NULL,
    note TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_reason_diffs_task
    ON reason_diffs(task_id);
CREATE TABLE IF NOT EXISTS postmortems (
    task_id TEXT PRIMARY KEY,
    run_kind TEXT NOT NULL,
    calibration TEXT NOT NULL,
    coverage TEXT NOT NULL,
    quality TEXT NOT NULL,
    attribution TEXT NOT NULL,
    summary TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""

_PATTERN_TABLE_DDL = """
CREATE TABLE IF NOT EXISTS experience_patterns (
    pattern_id INTEGER PRIMARY KEY AUTOINCREMENT,
    pattern_key TEXT NOT NULL,
    dimension TEXT NOT NULL,
    stage TEXT NOT NULL,
    run_kind TEXT NOT NULL,
    occurrence_count INTEGER NOT NULL,
    evidence_task_ids TEXT NOT NULL,
    stats TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (pattern_key, dimension, run_kind)
);
"""

_PROPOSAL_SCHEMA = """
CREATE TABLE IF NOT EXISTS improvement_proposals (
    proposal_id INTEGER PRIMARY KEY AUTOINCREMENT,
    proposal_type TEXT NOT NULL,
    content TEXT NOT NULL,
    evidence TEXT NOT NULL,
    proposal_key TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL,
    review_note TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""

# proposal_key 索引在迁移补列之后再建，避免旧库（无该列）建索引失败。
_PROPOSAL_KEY_INDEX_DDL = (
    "CREATE INDEX IF NOT EXISTS idx_improvement_proposals_key"
    " ON improvement_proposals(proposal_key)"
)

# 总结管线（live 结局采集→经验聚合→提案生成）的运行记录，供手动触发与
# 每日自动调度的"今天是否已跑"判断。
_PIPELINE_RUNS_SCHEMA = """
CREATE TABLE IF NOT EXISTS pipeline_runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    triggered_by TEXT NOT NULL,
    status TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT NOT NULL,
    report TEXT NOT NULL
);
"""

# 记忆条目（memory-and-skill-evolution spec"第一期·数据模型"）。
# tag_key 允许 "*" 通配（不限目录标签）；approved_at/retired_at 未发生时存空串。
_LESSONS_SCHEMA = """
CREATE TABLE IF NOT EXISTS lessons (
    lesson_id INTEGER PRIMARY KEY AUTOINCREMENT,
    pattern_key TEXT NOT NULL,
    dimension TEXT NOT NULL,
    stage TEXT NOT NULL,
    tag_key TEXT NOT NULL,
    statement TEXT NOT NULL,
    evidence TEXT NOT NULL,
    run_kind TEXT NOT NULL,
    status TEXT NOT NULL,
    live_allowed INTEGER NOT NULL,
    review_note TEXT NOT NULL,
    retire_reason TEXT NOT NULL,
    retire_candidate INTEGER NOT NULL,
    approved_at TEXT NOT NULL,
    retired_at TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_lessons_pattern
    ON lessons(pattern_key);
"""

_SCHEMA = (
    _PROCESS_SCHEMA
    + _PATTERN_TABLE_DDL
    + _PROPOSAL_SCHEMA
    + _PIPELINE_RUNS_SCHEMA
    + _LESSONS_SCHEMA
)


def _migrate_legacy_schema(connection: sqlite3.Connection) -> None:
    """把第一期占位表结构升级到第二期可写结构，保留既有行。

    首期 ``experience_patterns`` 无 ``run_kind``/``stage``/``stats`` 列且唯一键
    不含 ``run_kind``；``CREATE TABLE IF NOT EXISTS`` 不会补列，因此检测到旧
    结构时重建表并按默认值回填（旧库该表恒为空行，回填仅为稳妥）。
    ``improvement_proposals`` 只缺 ``proposal_key`` 列，``ALTER TABLE`` 补列即可。
    """

    columns = {
        row[1] for row in connection.execute(
            "PRAGMA table_info(experience_patterns)",
        )
    }
    if columns and "run_kind" not in columns:
        connection.execute(
            "ALTER TABLE experience_patterns RENAME TO experience_patterns_legacy",
        )
        connection.execute(_PATTERN_TABLE_DDL)
        connection.execute(
            """
            INSERT INTO experience_patterns (
                pattern_key, dimension, stage, run_kind, occurrence_count,
                evidence_task_ids, stats, created_at
            )
            SELECT pattern_key, dimension, '-', 'backtest', occurrence_count,
                   evidence_task_ids, '{}', created_at
            FROM experience_patterns_legacy
            """,
        )
        connection.execute("DROP TABLE experience_patterns_legacy")

    proposal_columns = {
        row[1] for row in connection.execute(
            "PRAGMA table_info(improvement_proposals)",
        )
    }
    if proposal_columns and "proposal_key" not in proposal_columns:
        connection.execute(
            "ALTER TABLE improvement_proposals "
            "ADD COLUMN proposal_key TEXT NOT NULL DEFAULT ''",
        )


class EvolutionStore:
    """``var/evolution.sqlite3`` 的存取门面（同步 sqlite3，进程内单连接）。"""

    def __init__(self, database: Path) -> None:
        database = Path(database)
        database.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(
            database,
            timeout=_CONNECTION_TIMEOUT_SECONDS,
            # 连接由 FastAPI 依赖在线程池某线程创建、路由函数可能被分派到
            # 另一线程使用（单请求内串行，同一时刻仅一个线程持有），故须
            # 关闭同线程校验，否则偶发 ProgrammingError 以 500 失败。
            check_same_thread=False,
        )
        self._connection.row_factory = sqlite3.Row
        # journal_mode 是库级持久属性，重复设置幂等。
        self._connection.execute("PRAGMA journal_mode=WAL")
        self._connection.executescript(_SCHEMA)
        _migrate_legacy_schema(self._connection)
        self._connection.execute(_PROPOSAL_KEY_INDEX_DDL)
        self._connection.commit()

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> "EvolutionStore":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    # ---- task_outcomes ----

    def record_outcome(self, row: TaskOutcomeRow) -> None:
        self._connection.execute(
            """
            INSERT OR REPLACE INTO task_outcomes (
                task_id, run_kind, company_code, benchmark_report_type,
                benchmark_year, actual_inquired, window_check,
                outcome_evidence, window_letters, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                row.task_id,
                row.run_kind,
                row.company_code,
                row.benchmark_report_type,
                row.benchmark_year,
                int(row.actual_inquired),
                row.window_check,
                json.dumps(row.outcome_evidence, ensure_ascii=False),
                json.dumps(row.window_letters, ensure_ascii=False),
                _utc_now(),
            ),
        )
        self._connection.commit()

    def get_outcome(self, task_id: str) -> dict[str, Any] | None:
        cursor = self._connection.execute(
            "SELECT * FROM task_outcomes WHERE task_id = ?",
            (task_id,),
        )
        record = cursor.fetchone()
        return _decode_outcome(record) if record is not None else None

    def list_outcomes(self, *, run_kind: str | None = None) -> list[dict[str, Any]]:
        """按创建时间列出任务结局，供审查台与聚合前盘点使用。"""

        if run_kind is None:
            cursor = self._connection.execute(
                "SELECT * FROM task_outcomes ORDER BY created_at, task_id",
            )
        else:
            cursor = self._connection.execute(
                "SELECT * FROM task_outcomes WHERE run_kind = ?"
                " ORDER BY created_at, task_id",
                (run_kind,),
            )
        return [_decode_outcome(record) for record in cursor.fetchall()]

    # ---- reason_diffs ----

    def record_reason_diffs(
        self,
        task_id: str,
        diffs: Sequence[ReasonDiffRow],
    ) -> None:
        """按任务整体覆写（先删后插），保证同一任务重复比对幂等。"""
        now = _utc_now()
        with self._connection:
            self._connection.execute(
                "DELETE FROM reason_diffs WHERE task_id = ?",
                (task_id,),
            )
            self._connection.executemany(
                """
                INSERT INTO reason_diffs (
                    task_id, tag_key, predicted, actual, category,
                    risk_point_ids, letter_refs, note, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    (
                        row.task_id,
                        row.tag_key,
                        int(row.predicted),
                        int(row.actual),
                        row.category,
                        json.dumps(list(row.risk_point_ids), ensure_ascii=False),
                        json.dumps(list(row.letter_refs), ensure_ascii=False),
                        row.note,
                        now,
                    )
                    for row in diffs
                ),
            )

    def list_reason_diffs(self, task_id: str) -> list[dict[str, Any]]:
        cursor = self._connection.execute(
            "SELECT * FROM reason_diffs WHERE task_id = ? ORDER BY tag_key",
            (task_id,),
        )
        return [_decode_diff(record) for record in cursor.fetchall()]

    # ---- postmortems ----

    def record_postmortem(self, row: PostmortemRow) -> None:
        self._connection.execute(
            """
            INSERT OR REPLACE INTO postmortems (
                task_id, run_kind, calibration, coverage, quality,
                attribution, summary, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                row.task_id,
                row.run_kind,
                json.dumps(row.calibration, ensure_ascii=False),
                json.dumps(row.coverage, ensure_ascii=False),
                json.dumps(row.quality, ensure_ascii=False),
                json.dumps(row.attribution, ensure_ascii=False),
                row.summary,
                _utc_now(),
            ),
        )
        self._connection.commit()

    def get_postmortem(self, task_id: str) -> dict[str, Any] | None:
        cursor = self._connection.execute(
            "SELECT * FROM postmortems WHERE task_id = ?",
            (task_id,),
        )
        record = cursor.fetchone()
        if record is None:
            return None
        return {
            "task_id": record["task_id"],
            "run_kind": record["run_kind"],
            "calibration": json.loads(record["calibration"]),
            "coverage": json.loads(record["coverage"]),
            "quality": json.loads(record["quality"]),
            "attribution": json.loads(record["attribution"]),
            "summary": record["summary"],
            "created_at": record["created_at"],
        }

    def list_postmortems(self, *, run_kind: str | None = None) -> list[dict[str, Any]]:
        """按创建时间列出复盘记录，供聚合器与审查台使用。"""

        if run_kind is None:
            cursor = self._connection.execute(
                "SELECT task_id FROM postmortems ORDER BY created_at, task_id",
            )
        else:
            cursor = self._connection.execute(
                "SELECT task_id FROM postmortems WHERE run_kind = ?"
                " ORDER BY created_at, task_id",
                (run_kind,),
            )
        task_ids = [record["task_id"] for record in cursor.fetchall()]
        return [
            postmortem
            for task_id in task_ids
            if (postmortem := self.get_postmortem(task_id)) is not None
        ]

    # ---- experience_patterns ----

    def replace_patterns(
        self,
        rows: Sequence[ExperiencePatternRow],
    ) -> None:
        """全量覆写经验模式：聚合是确定性重算，重复执行幂等。"""
        now = _utc_now()
        with self._connection:
            self._connection.execute("DELETE FROM experience_patterns")
            self._connection.executemany(
                """
                INSERT INTO experience_patterns (
                    pattern_key, dimension, stage, run_kind, occurrence_count,
                    evidence_task_ids, stats, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    (
                        row.pattern_key,
                        row.dimension,
                        row.stage,
                        row.run_kind,
                        row.occurrence_count,
                        json.dumps(list(row.evidence_task_ids), ensure_ascii=False),
                        json.dumps(row.stats, ensure_ascii=False),
                        now,
                    )
                    for row in rows
                ),
            )

    def list_patterns(
        self,
        *,
        dimension: str | None = None,
        run_kind: str | None = None,
        pattern_key: str | None = None,
    ) -> list[dict[str, Any]]:
        """列出经验模式，默认按维度、模式键、run_kind 排序。"""

        clauses: list[str] = []
        parameters: list[str] = []
        if dimension is not None:
            clauses.append("dimension = ?")
            parameters.append(dimension)
        if run_kind is not None:
            clauses.append("run_kind = ?")
            parameters.append(run_kind)
        if pattern_key is not None:
            clauses.append("pattern_key = ?")
            parameters.append(pattern_key)
        sql = "SELECT * FROM experience_patterns"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY dimension, pattern_key, run_kind"
        cursor = self._connection.execute(sql, parameters)
        return [_decode_pattern(record) for record in cursor.fetchall()]

    # ---- improvement_proposals ----

    def create_proposal(
        self,
        *,
        proposal_type: str,
        content: dict[str, Any],
        evidence: dict[str, Any],
        proposal_key: str = "",
        status: str = PROPOSAL_STATUS_DRAFT,
    ) -> int:
        """新建改进提案，返回提案号。``proposal_key`` 供生成器去重查询。"""
        if proposal_type not in PROPOSAL_TYPES:
            raise ValueError(f"未知提案类型：{proposal_type}")
        if status not in PROPOSAL_STATUSES:
            raise ValueError(f"未知提案状态：{status}")
        now = _utc_now()
        cursor = self._connection.execute(
            """
            INSERT INTO improvement_proposals (
                proposal_type, content, evidence, proposal_key,
                status, review_note, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, '', ?, ?)
            """,
            (
                proposal_type,
                json.dumps(content, ensure_ascii=False),
                json.dumps(evidence, ensure_ascii=False),
                proposal_key,
                status,
                now,
                now,
            ),
        )
        self._connection.commit()
        proposal_id = cursor.lastrowid
        if proposal_id is None:  # pragma: no cover - sqlite 自增必有回填
            raise RuntimeError("提案写入失败：未返回自增主键")
        return proposal_id

    def get_proposal(self, proposal_id: int) -> dict[str, Any] | None:
        cursor = self._connection.execute(
            "SELECT * FROM improvement_proposals WHERE proposal_id = ?",
            (proposal_id,),
        )
        record = cursor.fetchone()
        return _decode_proposal(record) if record is not None else None

    def list_proposals(
        self,
        *,
        status: str | None = None,
        proposal_type: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        parameters: list[str] = []
        if status is not None:
            clauses.append("status = ?")
            parameters.append(status)
        if proposal_type is not None:
            clauses.append("proposal_type = ?")
            parameters.append(proposal_type)
        sql = "SELECT * FROM improvement_proposals"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY proposal_id"
        cursor = self._connection.execute(sql, parameters)
        return [_decode_proposal(record) for record in cursor.fetchall()]

    def find_proposals_by_key(
        self,
        proposal_key: str,
        *,
        statuses: Sequence[str] = (),
    ) -> list[dict[str, Any]]:
        """按提案键查既有提案（生成器去重：同键未终态提案不重复建）。"""
        sql = "SELECT * FROM improvement_proposals WHERE proposal_key = ?"
        parameters: list[str] = [proposal_key]
        if statuses:
            placeholders = ", ".join("?" for _ in statuses)
            sql += f" AND status IN ({placeholders})"
            parameters.extend(statuses)
        sql += " ORDER BY proposal_id"
        cursor = self._connection.execute(sql, parameters)
        return [_decode_proposal(record) for record in cursor.fetchall()]

    def _load_proposal_status(self, proposal_id: int) -> dict[str, Any]:
        cursor = self._connection.execute(
            "SELECT proposal_id, status, evidence, review_note"
            " FROM improvement_proposals WHERE proposal_id = ?",
            (proposal_id,),
        )
        record = cursor.fetchone()
        if record is None:
            raise KeyError(f"提案不存在：{proposal_id}")
        return dict(record)

    def submit_proposal(self, proposal_id: int) -> None:
        """draft → submitted：草稿提交进入人工审查队列。"""
        record = self._load_proposal_status(proposal_id)
        if record["status"] != PROPOSAL_STATUS_DRAFT:
            raise ValueError(
                f"提案 {proposal_id} 当前状态为 {record['status']}，"
                "只有草稿（draft）可以提交审查",
            )
        self._connection.execute(
            "UPDATE improvement_proposals SET status = ?, updated_at = ?"
            " WHERE proposal_id = ?",
            (PROPOSAL_STATUS_SUBMITTED, _utc_now(), proposal_id),
        )
        self._connection.commit()

    def review_proposal(
        self,
        proposal_id: int,
        *,
        approved: bool,
        note: str,
    ) -> None:
        """submitted → approved/rejected：人工审查结论，意见必填。"""
        if not note.strip():
            raise ValueError("审查意见不能为空")
        record = self._load_proposal_status(proposal_id)
        if record["status"] != PROPOSAL_STATUS_SUBMITTED:
            raise ValueError(
                f"提案 {proposal_id} 当前状态为 {record['status']}，"
                "只有已提交（submitted）提案可以审查",
            )
        target = PROPOSAL_STATUS_APPROVED if approved else PROPOSAL_STATUS_REJECTED
        self._connection.execute(
            "UPDATE improvement_proposals SET status = ?, review_note = ?,"
            " updated_at = ? WHERE proposal_id = ?",
            (target, note.strip(), _utc_now(), proposal_id),
        )
        self._connection.commit()

    def apply_proposal(
        self,
        proposal_id: int,
        *,
        applied: dict[str, Any],
        note: str = "",
    ) -> None:
        """approved → applied：记录执行证据（数据级自动执行或人工补记）。"""
        record = self._load_proposal_status(proposal_id)
        if record["status"] != PROPOSAL_STATUS_APPROVED:
            raise ValueError(
                f"提案 {proposal_id} 当前状态为 {record['status']}，"
                "只有已批准（approved）提案可以执行",
            )
        evidence = json.loads(record["evidence"])
        applied_history = evidence.setdefault("applied_records", [])
        applied_record = dict(applied)
        applied_record["applied_at"] = _utc_now()
        if note.strip():
            applied_record["note"] = note.strip()
        applied_history.append(applied_record)
        self._connection.execute(
            "UPDATE improvement_proposals SET status = ?, evidence = ?,"
            " review_note = ?, updated_at = ? WHERE proposal_id = ?",
            (
                PROPOSAL_STATUS_APPLIED,
                json.dumps(evidence, ensure_ascii=False),
                (note.strip() or record["review_note"]),
                _utc_now(),
                proposal_id,
            ),
        )
        self._connection.commit()

    # ---- lessons（记忆条目） ----

    def create_lesson(self, row: LessonRow) -> int:
        """新建记忆条目（总结步只产 draft），返回条目号。

        来源分档在入库处强制（spec"已定决策"）：真实任务（live）来源的
        教训天然适用于后续 live 任务，``live_allowed`` 恒 True；回测
        （backtest）来源默认 False，注入侧不放行不注入，待审查台逐条
        放行。传入的 ``live_allowed`` 不生效，避免调用方绕过分档。
        """
        if row.status not in LESSON_STATUSES:
            raise ValueError(f"未知记忆条目状态：{row.status}")
        live_allowed = row.run_kind == RUN_KIND_LIVE
        now = _utc_now()
        cursor = self._connection.execute(
            """
            INSERT INTO lessons (
                pattern_key, dimension, stage, tag_key, statement, evidence,
                run_kind, status, live_allowed, review_note, retire_reason,
                retire_candidate, approved_at, retired_at, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, '', '', 0, '', '', ?, ?)
            """,
            (
                row.pattern_key,
                row.dimension,
                row.stage,
                row.tag_key,
                row.statement,
                json.dumps(row.evidence, ensure_ascii=False),
                row.run_kind,
                row.status,
                int(live_allowed),
                now,
                now,
            ),
        )
        self._connection.commit()
        lesson_id = cursor.lastrowid
        if lesson_id is None:  # pragma: no cover - sqlite 自增必有回填
            raise RuntimeError("记忆条目写入失败：未返回自增主键")
        return lesson_id

    def get_lesson(self, lesson_id: int) -> dict[str, Any] | None:
        cursor = self._connection.execute(
            "SELECT * FROM lessons WHERE lesson_id = ?",
            (lesson_id,),
        )
        record = cursor.fetchone()
        return _decode_lesson(record) if record is not None else None

    def list_lessons(
        self,
        *,
        status: str | None = None,
    ) -> list[dict[str, Any]]:
        """列出记忆条目，按状态、条目号排序；可按状态过滤。"""
        if status is None:
            cursor = self._connection.execute(
                "SELECT * FROM lessons ORDER BY status, lesson_id",
            )
        else:
            cursor = self._connection.execute(
                "SELECT * FROM lessons WHERE status = ? ORDER BY lesson_id",
                (status,),
            )
        return [_decode_lesson(record) for record in cursor.fetchall()]

    def find_lessons_by_pattern(
        self,
        pattern_key: str,
        *,
        statuses: Sequence[str] = (),
    ) -> list[dict[str, Any]]:
        """按来源模式键查既有条目（总结步去重：同键未终态条目不重起草）。"""
        sql = "SELECT * FROM lessons WHERE pattern_key = ?"
        parameters: list[str] = [pattern_key]
        if statuses:
            placeholders = ", ".join("?" for _ in statuses)
            sql += f" AND status IN ({placeholders})"
            parameters.extend(statuses)
        sql += " ORDER BY lesson_id"
        cursor = self._connection.execute(sql, parameters)
        return [_decode_lesson(record) for record in cursor.fetchall()]

    def _load_lesson_status(self, lesson_id: int) -> dict[str, Any]:
        cursor = self._connection.execute(
            "SELECT lesson_id, status, evidence, live_allowed"
            " FROM lessons WHERE lesson_id = ?",
            (lesson_id,),
        )
        record = cursor.fetchone()
        if record is None:
            raise KeyError(f"记忆条目不存在：{lesson_id}")
        return dict(record)

    def approve_lesson(
        self,
        lesson_id: int,
        *,
        note: str = "",
        live_allowed: bool | None = None,
    ) -> None:
        """draft → active：人工批准生效。可在批准时顺带放行回测来源。

        批准会把当前模式计数记入 ``evidence.approved_occurrence_count``
        作为 retire 候选判定基准（教训注入后计数仍持续增长说明未起效）。
        """
        record = self._load_lesson_status(lesson_id)
        if record["status"] != LESSON_STATUS_DRAFT:
            raise ValueError(
                f"记忆条目 {lesson_id} 当前状态为 {record['status']}，"
                "只有草稿（draft）可以批准",
            )
        evidence = json.loads(record["evidence"])
        evidence["approved_occurrence_count"] = evidence.get(
            "occurrence_count",
            0,
        )
        resolved_allowed = (
            bool(record["live_allowed"]) if live_allowed is None else live_allowed
        )
        now = _utc_now()
        self._connection.execute(
            """
            UPDATE lessons SET status = ?, evidence = ?, live_allowed = ?,
                review_note = ?, approved_at = ?, updated_at = ?
            WHERE lesson_id = ?
            """,
            (
                LESSON_STATUS_ACTIVE,
                json.dumps(evidence, ensure_ascii=False),
                int(resolved_allowed),
                (note.strip() or ""),
                now,
                now,
                lesson_id,
            ),
        )
        self._connection.commit()

    def reject_lesson(self, lesson_id: int, *, note: str) -> None:
        """draft → rejected：人工驳回草稿，意见必填。"""
        if not note.strip():
            raise ValueError("审查意见不能为空")
        record = self._load_lesson_status(lesson_id)
        if record["status"] != LESSON_STATUS_DRAFT:
            raise ValueError(
                f"记忆条目 {lesson_id} 当前状态为 {record['status']}，"
                "只有草稿（draft）可以驳回",
            )
        self._connection.execute(
            "UPDATE lessons SET status = ?, review_note = ?, updated_at = ?"
            " WHERE lesson_id = ?",
            (LESSON_STATUS_REJECTED, note.strip(), _utc_now(), lesson_id),
        )
        self._connection.commit()

    def retire_lesson(self, lesson_id: int, *, reason: str) -> None:
        """active → retired：退出注入集，原因必填。"""
        if not reason.strip():
            raise ValueError("退休原因不能为空")
        record = self._load_lesson_status(lesson_id)
        if record["status"] != LESSON_STATUS_ACTIVE:
            raise ValueError(
                f"记忆条目 {lesson_id} 当前状态为 {record['status']}，"
                "只有生效中（active）条目可以退休",
            )
        self._connection.execute(
            "UPDATE lessons SET status = ?, retire_reason = ?,"
            " retire_candidate = 0, retired_at = ?, updated_at = ?"
            " WHERE lesson_id = ?",
            (
                LESSON_STATUS_RETIRED,
                reason.strip(),
                _utc_now(),
                _utc_now(),
                lesson_id,
            ),
        )
        self._connection.commit()

    def set_lesson_live_allowed(
        self,
        lesson_id: int,
        *,
        allowed: bool,
    ) -> None:
        """回测来源条目的 live 放行/收回（仅 active 可改）。"""
        record = self._load_lesson_status(lesson_id)
        if record["status"] != LESSON_STATUS_ACTIVE:
            raise ValueError(
                f"记忆条目 {lesson_id} 当前状态为 {record['status']}，"
                "只有生效中（active）条目可以改 live 放行",
            )
        self._connection.execute(
            "UPDATE lessons SET live_allowed = ?, updated_at = ?"
            " WHERE lesson_id = ?",
            (int(allowed), _utc_now(), lesson_id),
        )
        self._connection.commit()

    def mark_retire_candidates(self, lesson_ids: Sequence[int]) -> None:
        """覆写 retire 候选标志：给定条目号集合标 1，其余 active 条目清 0。

        候选只是提示（关联模式计数持续增长 = 教训未起效），退休仍须人工
        ``retire_lesson``；覆写语义保证计数回落后候选自动清除。
        """
        now = _utc_now()
        with self._connection:
            self._connection.execute(
                "UPDATE lessons SET retire_candidate = 0, updated_at = ?"
                " WHERE status = ? AND retire_candidate = 1",
                (now, LESSON_STATUS_ACTIVE),
            )
            if lesson_ids:
                placeholders = ", ".join("?" for _ in lesson_ids)
                self._connection.execute(
                    f"UPDATE lessons SET retire_candidate = 1, updated_at = ?"
                    f" WHERE status = ? AND lesson_id IN ({placeholders})",
                    (now, LESSON_STATUS_ACTIVE, *lesson_ids),
                )

    # ---- pipeline_runs ----

    def record_pipeline_run(
        self,
        *,
        triggered_by: str,
        status: str,
        started_at: str,
        finished_at: str,
        report: dict[str, Any],
    ) -> int:
        """记录一次总结管线的运行（manual/daily，completed/failed）。"""
        cursor = self._connection.execute(
            """
            INSERT INTO pipeline_runs (
                triggered_by, status, started_at, finished_at, report
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (
                triggered_by,
                status,
                started_at,
                finished_at,
                json.dumps(report, ensure_ascii=False),
            ),
        )
        self._connection.commit()
        run_id = cursor.lastrowid
        if run_id is None:  # pragma: no cover - sqlite 自增必有回填
            raise RuntimeError("管线运行记录写入失败：未返回自增主键")
        return run_id

    def last_pipeline_run(self) -> dict[str, Any] | None:
        """最近一次总结管线运行记录（含报告 JSON）。"""
        cursor = self._connection.execute(
            "SELECT * FROM pipeline_runs ORDER BY run_id DESC LIMIT 1",
        )
        record = cursor.fetchone()
        if record is None:
            return None
        return {
            "run_id": record["run_id"],
            "triggered_by": record["triggered_by"],
            "status": record["status"],
            "started_at": record["started_at"],
            "finished_at": record["finished_at"],
            "report": json.loads(record["report"]),
        }

    def last_successful_pipeline_run_date(self) -> str | None:
        """最近一次成功运行的日期（ISO yyyy-mm-dd）；从未成功返回 None。

        每日自动调度据此判断"今天是否已经总结过"，服务重启后不重复跑。
        """
        cursor = self._connection.execute(
            "SELECT started_at FROM pipeline_runs"
            " WHERE status = 'completed' ORDER BY run_id DESC LIMIT 1",
        )
        record = cursor.fetchone()
        if record is None:
            return None
        return str(record["started_at"])[:10]

    # ---- 统计 ----

    def stats_by_run_kind(self) -> dict[str, dict[str, int]]:
        """按 run_kind 汇总三类过程记录的条数，供看板与启动前盘点使用。"""
        stats: dict[str, dict[str, int]] = {}
        for table in ("task_outcomes", "postmortems"):
            cursor = self._connection.execute(
                f"SELECT run_kind, COUNT(*) AS n FROM {table} GROUP BY run_kind",
            )
            for record in cursor.fetchall():
                stats.setdefault(record["run_kind"], {})[table] = record["n"]
        cursor = self._connection.execute(
            """
            SELECT o.run_kind AS run_kind, COUNT(*) AS n
            FROM reason_diffs d JOIN task_outcomes o USING (task_id)
            GROUP BY o.run_kind
            """,
        )
        for record in cursor.fetchall():
            stats.setdefault(record["run_kind"], {})["reason_diffs"] = record["n"]
        cursor = self._connection.execute(
            "SELECT run_kind, COUNT(*) AS n FROM experience_patterns"
            " GROUP BY run_kind",
        )
        for record in cursor.fetchall():
            stats.setdefault(record["run_kind"], {})["experience_patterns"] = record["n"]
        return stats

    def pattern_counts(self) -> dict[str, int]:
        """按维度汇总经验模式条数（不分 run_kind），供看板。"""
        counts: dict[str, int] = {}
        cursor = self._connection.execute(
            "SELECT dimension, COUNT(*) AS n FROM experience_patterns"
            " GROUP BY dimension",
        )
        for record in cursor.fetchall():
            counts[record["dimension"]] = record["n"]
        return counts

    def proposal_counts(self) -> dict[str, int]:
        """按状态汇总提案条数，供看板与审查队列。"""
        counts: dict[str, int] = {}
        cursor = self._connection.execute(
            "SELECT status, COUNT(*) AS n FROM improvement_proposals"
            " GROUP BY status",
        )
        for record in cursor.fetchall():
            counts[record["status"]] = record["n"]
        return counts

    def lesson_counts(self) -> dict[str, int]:
        """按状态汇总记忆条目条数，供看板与审查队列。"""
        counts: dict[str, int] = {}
        cursor = self._connection.execute(
            "SELECT status, COUNT(*) AS n FROM lessons GROUP BY status",
        )
        for record in cursor.fetchall():
            counts[record["status"]] = record["n"]
        return counts


def _decode_outcome(record: sqlite3.Row) -> dict[str, Any]:
    return {
        "task_id": record["task_id"],
        "run_kind": record["run_kind"],
        "company_code": record["company_code"],
        "benchmark_report_type": record["benchmark_report_type"],
        "benchmark_year": record["benchmark_year"],
        "actual_inquired": bool(record["actual_inquired"]),
        "window_check": record["window_check"],
        "outcome_evidence": json.loads(record["outcome_evidence"]),
        "window_letters": json.loads(record["window_letters"]),
        "created_at": record["created_at"],
    }


def _decode_diff(record: sqlite3.Row) -> dict[str, Any]:
    return {
        "diff_id": record["diff_id"],
        "task_id": record["task_id"],
        "tag_key": record["tag_key"],
        "predicted": bool(record["predicted"]),
        "actual": bool(record["actual"]),
        "category": record["category"],
        "risk_point_ids": json.loads(record["risk_point_ids"]),
        "letter_refs": json.loads(record["letter_refs"]),
        "note": record["note"],
        "created_at": record["created_at"],
    }


def _decode_pattern(record: sqlite3.Row) -> dict[str, Any]:
    return {
        "pattern_id": record["pattern_id"],
        "pattern_key": record["pattern_key"],
        "dimension": record["dimension"],
        "stage": record["stage"],
        "run_kind": record["run_kind"],
        "occurrence_count": record["occurrence_count"],
        "evidence_task_ids": json.loads(record["evidence_task_ids"]),
        "stats": json.loads(record["stats"]),
        "created_at": record["created_at"],
    }


def _decode_proposal(record: sqlite3.Row) -> dict[str, Any]:
    return {
        "proposal_id": record["proposal_id"],
        "proposal_type": record["proposal_type"],
        "content": json.loads(record["content"]),
        "evidence": json.loads(record["evidence"]),
        "proposal_key": record["proposal_key"],
        "status": record["status"],
        "review_note": record["review_note"],
        "created_at": record["created_at"],
        "updated_at": record["updated_at"],
    }


def _decode_lesson(record: sqlite3.Row) -> dict[str, Any]:
    return {
        "lesson_id": record["lesson_id"],
        "pattern_key": record["pattern_key"],
        "dimension": record["dimension"],
        "stage": record["stage"],
        "tag_key": record["tag_key"],
        "statement": record["statement"],
        "evidence": json.loads(record["evidence"]),
        "run_kind": record["run_kind"],
        "status": record["status"],
        "live_allowed": bool(record["live_allowed"]),
        "review_note": record["review_note"],
        "retire_reason": record["retire_reason"],
        "retire_candidate": bool(record["retire_candidate"]),
        "approved_at": record["approved_at"],
        "retired_at": record["retired_at"],
        "created_at": record["created_at"],
        "updated_at": record["updated_at"],
    }
