"""自进化审查台 API 的确定性测试（不访问网络、不调真实模型）。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from scripts.evolution.store import (
    ExperiencePatternRow,
    PostmortemRow,
    TaskOutcomeRow,
    EvolutionStore,
    WINDOW_CONSISTENT,
)
from xunjianagent.api import ApiSettings, create_app


def _seed(evolution_db: Path) -> dict[str, Any]:
    """造一份带结局/复盘/模式/提案的数据，返回关键 id。"""
    with EvolutionStore(evolution_db) as store:
        for index, task_id in enumerate(("BT-1", "BT-2", "BT-3")):
            store.record_outcome(
                TaskOutcomeRow(
                    task_id=task_id,
                    run_kind="backtest",
                    company_code="000038.SZ",
                    benchmark_report_type="年报",
                    benchmark_year=2021,
                    actual_inquired=True,
                    window_check=WINDOW_CONSISTENT,
                ),
            )
            store.record_postmortem(
                PostmortemRow(
                    task_id=task_id,
                    run_kind="backtest",
                    calibration={
                        "actual_inquired": True,
                        "model_prediction": 0,
                        "model_probability": 0.3,
                    },
                    coverage={"hit": 0, "miss": 1, "false_alarm": 0},
                    quality={
                        "claim_total": 4,
                        "citation_coverage": 1.0,
                        "review_rate": 1.0,
                    },
                    attribution=[
                        {
                            "tag_key": "商誉减值",
                            "exit": "never_hypothesized",
                            "evidence": [],
                        },
                    ],
                    summary=f"复盘 {task_id}",
                ),
            )
        store.replace_patterns(
            [
                ExperiencePatternRow(
                    pattern_key="coverage/miss/never_hypothesized/商誉减值",
                    dimension="coverage",
                    stage="never_hypothesized",
                    run_kind="backtest",
                    occurrence_count=3,
                    evidence_task_ids=("BT-1", "BT-2", "BT-3"),
                ),
            ],
        )
        proposal_id = store.create_proposal(
            proposal_type="semantic",
            content={
                "title": "目录「商誉减值」漏报集中于出口 never_hypothesized（3 次）",
                "problem": "回测样本中有 3 个任务漏报。",
                "suggestion": "强化假设阶段目录覆盖。",
                "affected_stage": "risk_hypothesis",
            },
            evidence={
                "pattern_key": "coverage/miss/never_hypothesized/商誉减值",
                "run_kind": "backtest",
                "occurrence_count": 3,
                "evidence_task_ids": ["BT-1", "BT-2", "BT-3"],
            },
            proposal_key="semantic:coverage-miss-never_hypothesis:"
            "coverage/miss/never_hypothesized/商誉减值:backtest",
        )
        return {"proposal_id": proposal_id}


def _client(
    tmp_path: Path,
    *,
    with_workflow_db: bool = False,
    raise_server_exceptions: bool = True,
) -> tuple[TestClient, dict[str, Any]]:
    evolution_db = tmp_path / "evolution.sqlite3"
    seeded = _seed(evolution_db)
    workflow_db = tmp_path / "workflow-state.sqlite3"
    if with_workflow_db:
        # 手动触发总结会只读扫描主线任务库；用正式存储初始化空库即可
        # （信源 CSV 用仓库默认文件）。
        from xunjianagent.workflow.storage import SQLiteWorkflowStorage

        SQLiteWorkflowStorage(workflow_db)
    settings = ApiSettings(
        host="127.0.0.1",
        port=8000,
        state_database=workflow_db,
        reports_directory=tmp_path / "reports",
        cors_origins=("http://localhost:5173",),
        evolution_database=evolution_db,
        # 测试内不启动每日总结调度线程。
        evolution_daily_summary=False,
        auth_database=tmp_path / "auth.sqlite3",
    )
    # 兜底 500 handler 场景需关闭 TestClient 的服务端异常重抛，
    # 才能断言响应体而不是收到异常。
    client = TestClient(
        create_app(settings=settings),
        raise_server_exceptions=raise_server_exceptions,
    )
    # evolution 路由属业务路由，合并登录控制后需先登录拿 Bearer 令牌。
    login = client.post(
        "/api/auth/login",
        json={"username": "admin", "password": settings.auth_initial_password},
    )
    assert login.status_code == 200, login.text
    client.headers.update(
        {"Authorization": f"Bearer {login.json()['token']}"},
    )
    return client, seeded


def test_概览与清单端点(tmp_path: Path) -> None:
    client, _ = _client(tmp_path)

    overview = client.get("/api/evolution/overview").json()
    assert overview["pattern_counts"] == {"coverage": 1}
    assert overview["proposal_counts"] == {"draft": 1}
    backtest_stats = overview["stats"][0]
    assert backtest_stats["run_kind"] == "backtest"
    assert backtest_stats["task_outcomes"] == 3
    assert backtest_stats["postmortems"] == 3

    outcomes = client.get(
        "/api/evolution/outcomes",
        params={"run_kind": "live"},
    ).json()["outcomes"]
    assert outcomes == []
    outcomes = client.get("/api/evolution/outcomes").json()["outcomes"]
    assert len(outcomes) == 3
    assert outcomes[0]["actual_inquired"] is True

    patterns = client.get(
        "/api/evolution/patterns",
        params={"dimension": "coverage"},
    ).json()["patterns"]
    assert len(patterns) == 1
    assert patterns[0]["occurrence_count"] == 3
    assert patterns[0]["evidence_task_ids"] == ["BT-1", "BT-2", "BT-3"]

    proposals = client.get("/api/evolution/proposals").json()["proposals"]
    assert len(proposals) == 1
    assert proposals[0]["status"] == "draft"
    assert proposals[0]["content"]["affected_stage"] == "risk_hypothesis"


def test_提案详情证据链(tmp_path: Path) -> None:
    client, seeded = _client(tmp_path)
    proposal_id = seeded["proposal_id"]

    detail = client.get(f"/api/evolution/proposals/{proposal_id}").json()
    assert detail["proposal"]["proposal_id"] == proposal_id
    assert len(detail["patterns"]) == 1
    assert detail["patterns"][0]["pattern_key"] == (
        "coverage/miss/never_hypothesized/商誉减值"
    )
    tasks = detail["evidence_tasks"]
    assert len(tasks) == 3
    assert tasks[0]["company_code"] == "000038.SZ"
    assert tasks[0]["actual_inquired"] is True
    assert tasks[0]["coverage"]["miss"] == 1
    assert tasks[0]["quality"]["citation_coverage"] == 1.0

    missing = client.get("/api/evolution/proposals/999")
    assert missing.status_code == 404


def test_提交与审查流转(tmp_path: Path) -> None:
    client, seeded = _client(tmp_path)
    proposal_id = seeded["proposal_id"]

    submitted = client.post(
        f"/api/evolution/proposals/{proposal_id}/submit",
    ).json()
    assert submitted["status"] == "submitted"

    # 重复提交 → 422
    duplicate = client.post(f"/api/evolution/proposals/{proposal_id}/submit")
    assert duplicate.status_code == 422

    # 审查意见为空 → 422
    empty_note = client.post(
        f"/api/evolution/proposals/{proposal_id}/review",
        json={"approved": True, "note": " "},
    )
    assert empty_note.status_code == 422

    approved = client.post(
        f"/api/evolution/proposals/{proposal_id}/review",
        json={"approved": True, "note": "同意，走人工 PR"},
    ).json()
    assert approved["status"] == "approved"
    assert approved["review_note"] == "同意，走人工 PR"

    # 已批准提案再审查 → 422
    again = client.post(
        f"/api/evolution/proposals/{proposal_id}/review",
        json={"approved": False, "note": "再驳一次"},
    )
    assert again.status_code == 422


def test_审查驳回路径(tmp_path: Path) -> None:
    client, seeded = _client(tmp_path)
    proposal_id = seeded["proposal_id"]
    client.post(f"/api/evolution/proposals/{proposal_id}/submit")
    rejected = client.post(
        f"/api/evolution/proposals/{proposal_id}/review",
        json={"approved": False, "note": "证据不足"},
    ).json()
    assert rejected["status"] == "rejected"

    listing = client.get(
        "/api/evolution/proposals",
        params={"status": "rejected"},
    ).json()["proposals"]
    assert len(listing) == 1


def test_手动触发总结与最近运行(tmp_path: Path) -> None:
    client, _ = _client(tmp_path, with_workflow_db=True)

    # 触发前：无运行记录
    empty = client.get("/api/evolution/pipeline/last").json()
    assert empty["run_id"] is None

    result = client.post("/api/evolution/pipeline/run").json()
    assert result["status"] == "completed"
    assert result["triggered_by"] == "manual"
    assert result["run_id"] >= 1
    # 空任务库：live 零入账；已有种子复盘 → 模式照常聚合
    assert result["live_recorded"] == 0
    assert result["patterns_total"] >= 1
    # 种子复盘的校准方向桶（3 任务 underprediction）达阈值：
    # 管线应新建 1 条数据级提案并自动提交审查队列
    assert result["proposals_created"] == 1
    submitted = client.get(
        "/api/evolution/proposals",
        params={"status": "submitted"},
    ).json()["proposals"]
    assert len(submitted) == 1
    assert submitted[0]["proposal_type"] == "data"
    assert submitted[0]["evidence"]["action"] == "fusion_calibration"

    last = client.get("/api/evolution/pipeline/last").json()
    assert last["run_id"] == result["run_id"]
    assert last["status"] == "completed"
    assert last["triggered_by"] == "manual"


def test_未处理异常返回带原因的JSON(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """兜底 500 handler：detail 带异常类型与信息，而非纯 Internal Server Error。"""
    client, _ = _client(tmp_path, raise_server_exceptions=False)

    def _boom(self: EvolutionStore) -> dict[str, Any]:
        raise RuntimeError("模拟未处理异常")

    monkeypatch.setattr(EvolutionStore, "stats_by_run_kind", _boom)
    response = client.get("/api/evolution/overview")
    assert response.status_code == 500
    detail = response.json()["detail"]
    assert "RuntimeError" in detail
    assert "模拟未处理异常" in detail


# ---- 记忆条目（lessons）端点（memory-and-skill-evolution issues/05） ----


def _seed_lesson(evolution_db: Path) -> int:
    from scripts.evolution.store import LessonRow

    with EvolutionStore(evolution_db) as store:
        return store.create_lesson(
            LessonRow(
                pattern_key="coverage/miss/never_hypothesized/商誉减值",
                dimension="coverage",
                stage="risk_hypothesis",
                tag_key="商誉减值",
                statement="高商誉公司宏观阅读时关注减值迹象与业绩承诺节奏。",
                evidence={
                    "occurrence_count": 3,
                    "evidence_task_ids": ["BT-1", "BT-2", "BT-3"],
                },
                run_kind="backtest",
            ),
        )


def _lesson_client(
    tmp_path: Path,
) -> tuple[TestClient, dict[str, Any], int]:
    client, seeded = _client(tmp_path)
    evolution_db = tmp_path / "evolution.sqlite3"
    lesson_id = _seed_lesson(evolution_db)
    return client, seeded, lesson_id


def test_记忆条目清单与流转(tmp_path: Path) -> None:
    client, _, lesson_id = _lesson_client(tmp_path)

    listed = client.get("/api/evolution/lessons").json()["lessons"]
    assert len(listed) == 1
    assert listed[0]["status"] == "draft"
    assert listed[0]["live_allowed"] is False
    assert listed[0]["retire_candidate"] is False

    filtered = client.get(
        "/api/evolution/lessons",
        params={"status": "active"},
    ).json()["lessons"]
    assert filtered == []

    # 批准并顺带放行回测来源
    approved = client.post(
        f"/api/evolution/lessons/{lesson_id}/approve",
        json={"note": "证据充分", "live_allowed": True},
    )
    assert approved.status_code == 200, approved.text
    assert approved.json()["status"] == "active"
    assert approved.json()["live_allowed"] is True

    # 收回 live 放行
    recalled = client.post(
        f"/api/evolution/lessons/{lesson_id}/live-allowed",
        json={"allowed": False},
    )
    assert recalled.status_code == 200
    assert recalled.json()["live_allowed"] is False

    # 退休（原因必填）
    retired = client.post(
        f"/api/evolution/lessons/{lesson_id}/retire",
        json={"reason": "注入后计数未改善"},
    )
    assert retired.status_code == 200
    assert retired.json()["status"] == "retired"
    assert retired.json()["retire_reason"] == "注入后计数未改善"


def test_记忆条目非法转移与缺失(tmp_path: Path) -> None:
    client, _, lesson_id = _lesson_client(tmp_path)

    # draft 未批准先退休 → 422
    premature = client.post(
        f"/api/evolution/lessons/{lesson_id}/retire",
        json={"reason": " prematurely"},
    )
    assert premature.status_code == 422

    # 驳回（意见必填）
    empty_note = client.post(
        f"/api/evolution/lessons/{lesson_id}/reject",
        json={"note": " "},
    )
    assert empty_note.status_code == 422
    rejected = client.post(
        f"/api/evolution/lessons/{lesson_id}/reject",
        json={"note": "表述笼统"},
    )
    assert rejected.status_code == 200
    assert rejected.json()["status"] == "rejected"

    # rejected 不能再批准 → 422
    again = client.post(
        f"/api/evolution/lessons/{lesson_id}/approve",
        json={},
    )
    assert again.status_code == 422

    # 不存在 → 404
    missing = client.post(
        "/api/evolution/lessons/9999/approve",
        json={},
    )
    assert missing.status_code == 404
