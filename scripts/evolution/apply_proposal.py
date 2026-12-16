"""数据级提案执行闭环（第四期）：approved → applied。

对应 ``.scratch/self-evolution/issues/14``。只对已批准（approved）的**数据级**
提案自动执行；执行动作来自提案证据的 ``action`` 字段：

- ``rebuild_risk_prior``：子进程重跑 ``scripts/risk_prior/build_risk_prior.py``
  （先验构成比重算），记录产物指纹前后差（``collect_version_fingerprint``）。
- ``fusion_calibration``：融合权重标定依赖 risk-prior v3（未落地），
  明确报告未实现，提案保持 approved 不误标 applied。

语义级/目录级提案不做自动执行（AGENTS.md 纪律：提示词级变更固定走人工
PR + 开发 E2E）；人工完成后 ``--mark-applied --note "PR/提交引用"`` 补记。
"""

from __future__ import annotations

import argparse
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from scripts.evolution.run_backtest import collect_version_fingerprint
from scripts.evolution.store import (
    DEFAULT_EVOLUTION_DATABASE,
    PROPOSAL_STATUS_APPROVED,
    PROPOSAL_TYPE_DATA,
    EvolutionStore,
    REPO_ROOT,
)

ACTION_REBUILD_RISK_PRIOR = "rebuild_risk_prior"
ACTION_FUSION_CALIBRATION = "fusion_calibration"

CommandExecutor = Callable[[Sequence[str]], "subprocess.CompletedProcess[str]"]


def _default_executor(command: Sequence[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(command),
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def apply_data_proposal(
    store: EvolutionStore,
    proposal_id: int,
    *,
    executor: CommandExecutor = _default_executor,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """执行一条已批准的数据级提案；返回执行结果（不抛系统异常给 CLI 之外）。"""
    proposal = store.get_proposal(proposal_id)
    if proposal is None:
        raise KeyError(f"提案不存在：{proposal_id}")
    if proposal["status"] != PROPOSAL_STATUS_APPROVED:
        raise ValueError(
            f"提案 {proposal_id} 当前状态为 {proposal['status']}，"
            "只有已批准（approved）提案可以执行",
        )
    if proposal["proposal_type"] != PROPOSAL_TYPE_DATA:
        raise ValueError(
            f"提案 {proposal_id} 为 {proposal['proposal_type']} 级，"
            "不做自动执行：语义级/目录级变更固定走人工 PR + 开发 E2E，"
            "完成后用 --mark-applied 补记。",
        )

    action = str(proposal["evidence"].get("action") or ACTION_REBUILD_RISK_PRIOR)
    if action == ACTION_FUSION_CALIBRATION:
        return {
            "proposal_id": proposal_id,
            "outcome": "unimplemented",
            "action": action,
            "message": (
                "融合权重标定依赖 risk-prior v3（stacking 标定），"
                "实现落地后重试；提案保持 approved。"
            ),
        }
    if action != ACTION_REBUILD_RISK_PRIOR:
        return {
            "proposal_id": proposal_id,
            "outcome": "unknown_action",
            "action": action,
            "message": "未知执行动作，提案保持 approved。",
        }

    command = ["uv", "run", "python", "scripts/risk_prior/build_risk_prior.py"]
    fingerprint_before = collect_version_fingerprint(repo_root)
    result = executor(command)
    if result.returncode != 0:
        return {
            "proposal_id": proposal_id,
            "outcome": "failed",
            "action": action,
            "command": list(command),
            "returncode": result.returncode,
            "stderr_tail": (result.stderr or "")[-2000:],
            "message": "重算命令失败，提案保持 approved，请检查案例库与脚本。",
        }
    fingerprint_after = collect_version_fingerprint(repo_root)
    changed = {
        name: {
            "before": fingerprint_before.get(name),
            "after": fingerprint_after.get(name),
        }
        for name in fingerprint_after
        if fingerprint_after[name] != fingerprint_before.get(name)
    }
    store.apply_proposal(
        proposal_id,
        applied={
            "mode": "auto",
            "action": action,
            "command": list(command),
            "returncode": result.returncode,
            "fingerprint_changed": changed,
        },
    )
    return {
        "proposal_id": proposal_id,
        "outcome": "applied",
        "action": action,
        "command": list(command),
        "fingerprint_changed": changed,
    }


def mark_proposal_applied(
    store: EvolutionStore,
    proposal_id: int,
    *,
    note: str,
    reference: str = "",
) -> dict[str, Any]:
    """人工执行（语义级 PR + 开发 E2E 等）后的补记：approved → applied。"""
    if not note.strip():
        raise ValueError("补记说明不能为空")
    applied: dict[str, Any] = {"mode": "manual"}
    if reference.strip():
        applied["reference"] = reference.strip()
    store.apply_proposal(proposal_id, applied=applied, note=note)
    return {"proposal_id": proposal_id, "outcome": "applied", "mode": "manual"}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="数据级提案执行闭环：approved → applied（重算先验/人工补记）",
    )
    parser.add_argument("--proposal-id", type=int, required=True)
    parser.add_argument("--evolution-db", type=Path, default=DEFAULT_EVOLUTION_DATABASE)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--mark-applied",
        action="store_true",
        help="人工执行后补记（语义级 PR + 开发 E2E 完成后使用）",
    )
    mode.add_argument(
        "--yes",
        action="store_true",
        help="自动执行模式免确认（默认打印动作后需输入 y 确认）",
    )
    parser.add_argument(
        "--note",
        default="",
        help="补记说明（--mark-applied 必填，建议带 PR/提交引用）",
    )
    parser.add_argument(
        "--reference",
        default="",
        help="执行引用（如 PR #42 / 提交哈希），写入执行记录",
    )
    return parser


def main() -> None:
    arguments = _parser().parse_args()
    with EvolutionStore(arguments.evolution_db) as store:
        if arguments.mark_applied:
            if not arguments.note.strip():
                raise SystemExit("--mark-applied 需要同时提供 --note（含 PR/提交引用）")
            report = mark_proposal_applied(
                store,
                arguments.proposal_id,
                note=arguments.note,
                reference=arguments.reference,
            )
            print(f"[执行] 补记完成：{report}")
            return

        if not arguments.yes:
            proposal = store.get_proposal(arguments.proposal_id)
            if proposal is None:
                raise SystemExit(f"提案不存在：{arguments.proposal_id}")
            action = proposal["evidence"].get("action") or ACTION_REBUILD_RISK_PRIOR
            print(
                f"[执行] 即将对提案 #{arguments.proposal_id}"
                f"（{proposal['proposal_type']}）执行动作 {action}，"
                "将重算部署中的先验表。确认请输入 y：",
            )
            if input().strip().lower() != "y":
                raise SystemExit("已取消。")
        report = apply_data_proposal(store, arguments.proposal_id)
    print(f"[执行] {report['outcome']}：{report}")


if __name__ == "__main__":
    main()
