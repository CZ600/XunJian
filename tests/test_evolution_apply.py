"""数据级提案执行闭环的确定性测试（不访问网络、不调真实模型、不动部署先验）。"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from scripts.evolution.apply_proposal import (
    apply_data_proposal,
    mark_proposal_applied,
)
from scripts.evolution.store import (
    PROPOSAL_STATUS_APPROVED,
    PROPOSAL_STATUS_APPLIED,
    PROPOSAL_STATUS_DRAFT,
    PROPOSAL_TYPE_DATA,
    PROPOSAL_TYPE_SEMANTIC,
    EvolutionStore,
)


def _completed(returncode: int = 0) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(
        args=["uv", "run", "python", "scripts/risk_prior/build_risk_prior.py"],
        returncode=returncode,
        stdout="",
        stderr="模拟失败输出" if returncode else "",
    )


def _approved_proposal(
    store: EvolutionStore,
    *,
    proposal_type: str = PROPOSAL_TYPE_DATA,
    action: str | None = "rebuild_risk_prior",
) -> int:
    evidence: dict = {
        "pattern_key": "coverage/false_alarm/-/存货跌价",
        "run_kind": "backtest",
        "occurrence_count": 3,
    }
    if action is not None:
        evidence["action"] = action
    proposal_id = store.create_proposal(
        proposal_type=proposal_type,
        content={"title": "测试提案"},
        evidence=evidence,
        proposal_key=f"test:{proposal_type}:{action}",
    )
    store.submit_proposal(proposal_id)
    store.review_proposal(proposal_id, approved=True, note="批准测试")
    return proposal_id


def test_数据级提案自动执行并记录指纹(tmp_path: Path) -> None:
    with EvolutionStore(tmp_path / "evolution.sqlite3") as store:
        proposal_id = _approved_proposal(store)
        executed: list[list[str]] = []

        def fake_executor(command):
            executed.append(list(command))
            return _completed()

        report = apply_data_proposal(store, proposal_id, executor=fake_executor)

        assert report["outcome"] == "applied"
        assert executed == [
            ["uv", "run", "python", "scripts/risk_prior/build_risk_prior.py"],
        ]
        # 指纹无真实变化（执行器为桩）
        assert report["fingerprint_changed"] == {}

        proposal = store.get_proposal(proposal_id)
        assert proposal["status"] == PROPOSAL_STATUS_APPLIED
        record = proposal["evidence"]["applied_records"][0]
        assert record["mode"] == "auto"
        assert record["action"] == "rebuild_risk_prior"
        assert record["returncode"] == 0
        assert record["applied_at"]


def test_重算失败保持approved(tmp_path: Path) -> None:
    with EvolutionStore(tmp_path / "evolution.sqlite3") as store:
        proposal_id = _approved_proposal(store)
        report = apply_data_proposal(
            store,
            proposal_id,
            executor=lambda command: _completed(returncode=2),
        )
        assert report["outcome"] == "failed"
        assert report["returncode"] == 2
        assert store.get_proposal(proposal_id)["status"] == PROPOSAL_STATUS_APPROVED


def test_融合标定未实现保持approved(tmp_path: Path) -> None:
    with EvolutionStore(tmp_path / "evolution.sqlite3") as store:
        proposal_id = _approved_proposal(store, action="fusion_calibration")
        report = apply_data_proposal(store, proposal_id, executor=lambda c: _completed())
        assert report["outcome"] == "unimplemented"
        assert "risk-prior v3" in report["message"]
        assert (
            store.get_proposal(proposal_id)["status"] == PROPOSAL_STATUS_APPROVED
        )


def test_语义级与未批准提案拒绝执行(tmp_path: Path) -> None:
    with EvolutionStore(tmp_path / "evolution.sqlite3") as store:
        semantic_id = _approved_proposal(
            store,
            proposal_type=PROPOSAL_TYPE_SEMANTIC,
            action=None,
        )
        with pytest.raises(ValueError, match="人工 PR"):
            apply_data_proposal(store, semantic_id, executor=lambda c: _completed())

        draft_id = store.create_proposal(
            proposal_type=PROPOSAL_TYPE_DATA,
            content={"title": "草稿"},
            evidence={"action": "rebuild_risk_prior"},
        )
        assert store.get_proposal(draft_id)["status"] == PROPOSAL_STATUS_DRAFT
        with pytest.raises(ValueError, match="approved"):
            apply_data_proposal(store, draft_id, executor=lambda c: _completed())

        with pytest.raises(KeyError):
            apply_data_proposal(store, 999, executor=lambda c: _completed())


def test_人工补记applied(tmp_path: Path) -> None:
    with EvolutionStore(tmp_path / "evolution.sqlite3") as store:
        proposal_id = _approved_proposal(
            store,
            proposal_type=PROPOSAL_TYPE_SEMANTIC,
            action=None,
        )
        report = mark_proposal_applied(
            store,
            proposal_id,
            note="提示词修改已完成并跑通开发 E2E",
            reference="PR #42",
        )
        assert report["outcome"] == "applied"
        proposal = store.get_proposal(proposal_id)
        assert proposal["status"] == PROPOSAL_STATUS_APPLIED
        assert proposal["evidence"]["applied_records"][0]["reference"] == "PR #42"
        assert proposal["review_note"] == "提示词修改已完成并跑通开发 E2E"

        with pytest.raises(ValueError, match="补记说明"):
            mark_proposal_applied(store, proposal_id, note="  ")
