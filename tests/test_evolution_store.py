"""自进化独立库存取的确定性测试（不访问网络、不调真实模型）。"""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

from scripts.evolution.store import (
    PostmortemRow,
    PROPOSAL_STATUS_APPROVED,
    PROPOSAL_STATUS_DRAFT,
    PROPOSAL_STATUS_REJECTED,
    PROPOSAL_STATUS_SUBMITTED,
    PROPOSAL_TYPE_SEMANTIC,
    ReasonDiffRow,
    TaskOutcomeRow,
    ExperiencePatternRow,
    EvolutionStore,
    WINDOW_CONSISTENT,
)


def _outcome(task_id: str = "TASK-STORE-1") -> TaskOutcomeRow:
    return TaskOutcomeRow(
        task_id=task_id,
        run_kind="backtest",
        company_code="000038.SZ",
        benchmark_report_type="年报",
        benchmark_year=2021,
        actual_inquired=True,
        window_check=WINDOW_CONSISTENT,
        outcome_evidence={
            "source": "train_samples_v6_clean",
            "code": "38",
            "fy": 2021,
            "label": 1,
        },
        window_letters=[
            {"年份": "2022", "问询函类型": "年报问询函", "发函日期": "2022-05-20"},
        ],
    )


def test_建表与结局读写(tmp_path: Path) -> None:
    with EvolutionStore(tmp_path / "evolution.sqlite3") as store:
        store.record_outcome(_outcome())
        loaded = store.get_outcome("TASK-STORE-1")
        assert loaded is not None
        assert loaded["actual_inquired"] is True
        assert loaded["window_check"] == WINDOW_CONSISTENT
        assert loaded["outcome_evidence"]["fy"] == 2021
        assert loaded["window_letters"][0]["发函日期"] == "2022-05-20"
        assert store.get_outcome("TASK-MISSING") is None


def test_结局覆写幂等(tmp_path: Path) -> None:
    with EvolutionStore(tmp_path / "evolution.sqlite3") as store:
        store.record_outcome(_outcome())
        store.record_outcome(
            TaskOutcomeRow(
                task_id="TASK-STORE-1",
                run_kind="backtest",
                company_code="000038.SZ",
                benchmark_report_type="年报",
                benchmark_year=2021,
                actual_inquired=False,
                window_check="unchecked",
            ),
        )
        loaded = store.get_outcome("TASK-STORE-1")
        assert loaded is not None
        assert loaded["actual_inquired"] is False
        assert loaded["outcome_evidence"] == {}


def test_原因比对覆写与查询(tmp_path: Path) -> None:
    with EvolutionStore(tmp_path / "evolution.sqlite3") as store:
        store.record_reason_diffs(
            "TASK-DIFF-1",
            [
                ReasonDiffRow(
                    task_id="TASK-DIFF-1",
                    tag_key="商誉减值",
                    predicted=True,
                    actual=True,
                    category="hit",
                    risk_point_ids=("RISK-001",),
                    letter_refs=[{"document_id": 1, "row_index": 3}],
                ),
                ReasonDiffRow(
                    task_id="TASK-DIFF-1",
                    tag_key="资金占用",
                    predicted=False,
                    actual=True,
                    category="miss",
                ),
            ],
        )
        first = store.list_reason_diffs("TASK-DIFF-1")
        # 查询按 tag_key 排序：商誉减值 < 资金占用
        assert [row["category"] for row in first] == ["hit", "miss"]

        # 同任务重复比对应覆写而非追加
        store.record_reason_diffs(
            "TASK-DIFF-1",
            [
                ReasonDiffRow(
                    task_id="TASK-DIFF-1",
                    tag_key="存货跌价",
                    predicted=True,
                    actual=False,
                    category="false_alarm",
                ),
            ],
        )
        second = store.list_reason_diffs("TASK-DIFF-1")
        assert len(second) == 1
        assert second[0]["tag_key"] == "存货跌价"


def test_复盘读写与按run_kind统计(tmp_path: Path) -> None:
    with EvolutionStore(tmp_path / "evolution.sqlite3") as store:
        store.record_outcome(_outcome())
        store.record_postmortem(
            PostmortemRow(
                task_id="TASK-STORE-1",
                run_kind="backtest",
                calibration={"model_probability": 0.7, "actual_inquired": True},
                coverage={"hit": 1, "miss": 1, "false_alarm": 0},
                quality={"claim_count": 4, "supported": 3},
                attribution=[
                    {
                        "tag_key": "资金占用",
                        "exit": "never_hypothesized",
                        "evidence": [],
                    },
                ],
                summary="确定性复盘摘要。",
            ),
        )
        loaded = store.get_postmortem("TASK-STORE-1")
        assert loaded is not None
        assert loaded["coverage"]["miss"] == 1
        assert loaded["attribution"][0]["exit"] == "never_hypothesized"

        store.record_reason_diffs(
            "TASK-STORE-1",
            [ReasonDiffRow("TASK-STORE-1", "商誉减值", True, True, "hit")],
        )
        stats = store.stats_by_run_kind()
        assert stats["backtest"]["task_outcomes"] == 1
        assert stats["backtest"]["postmortems"] == 1
        assert stats["backtest"]["reason_diffs"] == 1


def test_经验模式覆写幂等与过滤(tmp_path: Path) -> None:
    with EvolutionStore(tmp_path / "evolution.sqlite3") as store:
        store.replace_patterns(
            [
                ExperiencePatternRow(
                    pattern_key="coverage/miss/never_hypothesized/商誉减值",
                    dimension="coverage",
                    stage="never_hypothesized",
                    run_kind="backtest",
                    occurrence_count=2,
                    evidence_task_ids=("TASK-1", "TASK-2"),
                    stats={"hit_rate": 0.5},
                ),
                ExperiencePatternRow(
                    pattern_key="coverage/false_alarm/存货跌价",
                    dimension="coverage",
                    stage="-",
                    run_kind="live",
                    occurrence_count=1,
                    evidence_task_ids=("TASK-L1",),
                ),
            ],
        )
        listed = store.list_patterns()
        assert len(listed) == 2
        assert listed[0]["pattern_key"].startswith("coverage/false_alarm")

        # 全量覆写：旧模式消失，不追加
        store.replace_patterns(
            [
                ExperiencePatternRow(
                    pattern_key="calibration/underprediction",
                    dimension="calibration",
                    stage="report_generation",
                    run_kind="backtest",
                    occurrence_count=3,
                    evidence_task_ids=("TASK-1", "TASK-2", "TASK-3"),
                ),
            ],
        )
        assert store.list_patterns() == [
            {
                "pattern_id": store.list_patterns()[0]["pattern_id"],
                "pattern_key": "calibration/underprediction",
                "dimension": "calibration",
                "stage": "report_generation",
                "run_kind": "backtest",
                "occurrence_count": 3,
                "evidence_task_ids": ["TASK-1", "TASK-2", "TASK-3"],
                "stats": {},
                "created_at": store.list_patterns()[0]["created_at"],
            },
        ]

        # 维度与 run_kind 过滤、按模式键查询
        assert store.list_patterns(dimension="calibration")[0]["occurrence_count"] == 3
        assert store.list_patterns(run_kind="live") == []
        assert (
            store.list_patterns(pattern_key="calibration/underprediction")
            != []
        )


def test_提案状态机全转移与非法转移(tmp_path: Path) -> None:
    with EvolutionStore(tmp_path / "evolution.sqlite3") as store:
        proposal_id = store.create_proposal(
            proposal_type=PROPOSAL_TYPE_SEMANTIC,
            content={"title": "假设阶段目录覆盖"},
            evidence={"pattern_key": "coverage/miss/never_hypothesized/商誉减值"},
            proposal_key="semantic:miss-never:coverage/miss/never_hypothesized/商誉减值",
        )
        assert store.get_proposal(proposal_id)["status"] == PROPOSAL_STATUS_DRAFT
        assert store.list_proposals(status=PROPOSAL_STATUS_DRAFT) != []

        store.submit_proposal(proposal_id)
        assert (
            store.get_proposal(proposal_id)["status"] == PROPOSAL_STATUS_SUBMITTED
        )

        # 审查意见必填
        try:
            store.review_proposal(proposal_id, approved=True, note="  ")
            raise AssertionError("空审查意见应抛 ValueError")
        except ValueError:
            pass

        store.review_proposal(
            proposal_id,
            approved=False,
            note="证据任务过少，暂不采纳",
        )
        proposal = store.get_proposal(proposal_id)
        assert proposal["status"] == PROPOSAL_STATUS_REJECTED
        assert proposal["review_note"] == "证据任务过少，暂不采纳"

        # rejected 不能再 apply
        try:
            store.apply_proposal(proposal_id, applied={"mode": "manual"})
            raise AssertionError("rejected 提案不能 apply")
        except ValueError:
            pass

        # 走完 approved → applied
        second = store.create_proposal(
            proposal_type=PROPOSAL_TYPE_SEMANTIC,
            content={"title": "验证阶段证据标准"},
            evidence={},
        )
        store.submit_proposal(second)
        store.review_proposal(second, approved=True, note="同意，走人工 PR")
        assert store.get_proposal(second)["status"] == PROPOSAL_STATUS_APPROVED

        store.apply_proposal(
            second,
            applied={"mode": "manual", "reference": "PR #42"},
            note="人工完成提示词修改并跑开发 E2E",
        )
        applied = store.get_proposal(second)
        assert applied["status"] == "applied"
        assert applied["evidence"]["applied_records"][0]["reference"] == "PR #42"
        assert applied["evidence"]["applied_records"][0]["applied_at"]

        # 同键去重查询
        assert (
            store.find_proposals_by_key(
                "semantic:miss-never:coverage/miss/never_hypothesized/商誉减值",
                statuses=(PROPOSAL_STATUS_DRAFT, PROPOSAL_STATUS_SUBMITTED),
            )
            == []
        )

        # 提案计数
        counts = store.proposal_counts()
        assert counts == {"rejected": 1, "applied": 1}


def test_第一期占位库自动迁移(tmp_path: Path) -> None:
    database = tmp_path / "evolution.sqlite3"
    legacy = sqlite3.connect(database)
    legacy.executescript(
        """
        CREATE TABLE experience_patterns (
            pattern_id INTEGER PRIMARY KEY AUTOINCREMENT,
            pattern_key TEXT NOT NULL,
            dimension TEXT NOT NULL,
            occurrence_count INTEGER NOT NULL,
            evidence_task_ids TEXT NOT NULL,
            created_at TEXT NOT NULL,
            UNIQUE (pattern_key, dimension)
        );
        CREATE TABLE improvement_proposals (
            proposal_id INTEGER PRIMARY KEY AUTOINCREMENT,
            proposal_type TEXT NOT NULL,
            content TEXT NOT NULL,
            evidence TEXT NOT NULL,
            status TEXT NOT NULL,
            review_note TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        INSERT INTO experience_patterns (
            pattern_key, dimension, occurrence_count,
            evidence_task_ids, created_at
        ) VALUES (
            'coverage/miss/商誉减值', 'coverage', 2,
            '["T1","T2"]', '2026-08-23T00:00:00+00:00'
        );
        INSERT INTO improvement_proposals (
            proposal_type, content, evidence, status,
            review_note, created_at, updated_at
        ) VALUES (
            'semantic', '{}', '{}', 'draft', '',
            '2026-08-23T00:00:00+00:00', '2026-08-23T00:00:00+00:00'
        );
        """,
    )
    legacy.commit()
    legacy.close()

    with EvolutionStore(database) as store:
        migrated = store.list_patterns()
        assert len(migrated) == 1
        assert migrated[0]["run_kind"] == "backtest"
        assert migrated[0]["stage"] == "-"
        assert migrated[0]["evidence_task_ids"] == ["T1", "T2"]

        proposal = store.list_proposals()[0]
        assert proposal["proposal_key"] == ""
        # 迁移后的库可继续正常写入
        store.create_proposal(
            proposal_type=PROPOSAL_TYPE_SEMANTIC,
            content={"title": "迁移后新建"},
            evidence={},
            proposal_key="k",
        )
        assert len(store.find_proposals_by_key("k")) == 1


def test_写锁持有期间读取不受阻塞(tmp_path: Path) -> None:
    """WAL 生效时读请求不被并发的写锁挡成 database is locked。

    总结管线/回测写库期间，审查台 API 仍可正常读取（旧 journal 模式下
    写者的独占窗口会让读等待超时，进而以 500 失败）。
    """
    database = tmp_path / "evolution.sqlite3"
    with EvolutionStore(database) as store:
        store.record_outcome(_outcome())

    writer = sqlite3.connect(database)
    writer.execute("BEGIN IMMEDIATE")
    writer.execute("UPDATE task_outcomes SET company_code = '000001.SZ'")
    try:
        with EvolutionStore(database) as reader:
            loaded = reader.get_outcome("TASK-STORE-1")
            assert loaded is not None
            assert loaded["company_code"] == "000038.SZ"
    finally:
        writer.rollback()
        writer.close()


def test_连接可跨线程串行使用(tmp_path: Path) -> None:
    """审查台路由模式下连接跨线程使用不得抛 ProgrammingError。

    FastAPI 的同步依赖在线程池某线程创建 store，路由函数可能被分派到
    另一线程；单请求内串行使用（同一时刻仅一个线程持有连接）。
    """
    database = tmp_path / "evolution.sqlite3"
    with EvolutionStore(database) as store:
        store.record_outcome(_outcome())

    results: list[object] = []

    def _read() -> None:
        results.append(store.get_outcome("TASK-STORE-1"))

    with EvolutionStore(database) as store:
        worker = threading.Thread(target=_read)
        worker.start()
        worker.join()

    assert results and results[0] is not None
