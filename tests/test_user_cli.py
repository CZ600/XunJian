from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from xunjianagent.user_cli import (
    InputError,
    _auto_match_documents,
    _build_argument_parser,
    _load_risks,
    _resolve_path,
    _run_assessment_with_params,
    run_cli,
)
from xunjianagent.workflow import (
    AssessmentTaskView,
    ComprehensiveJudgmentView,
    InquiryLikelihood,
    OverallRiskLevel,
    WorkflowPhase,
)

_PROJECT_ROOT = Path(__file__).parents[1]
_FIXTURE_CASE_DATABASE = _PROJECT_ROOT / "results.sqlite3"

# 禁止 _load_dotenv 在读 .env 的测试中干扰。
os.environ["XUNJIAN_SKIP_DOTENV"] = "1"


# ---- 单元：参数解析与路径解析 ----


def test_argument_parser_accepts_empty_args() -> None:
    """空参数不报错（由交互式菜单接管）。"""
    parser = _build_argument_parser()
    args = parser.parse_args([])
    assert args.company_code is None
    assert args.company_name is None
    assert args.risks_file is None


def test_argument_parser_accepts_full_args() -> None:
    """完整命令行参数正常解析。"""
    parser = _build_argument_parser()
    args = parser.parse_args(
        [
            "--company-code", "000038.SZ",
            "--company-name", "测试公司",
            "--risks-file", "test.json",
        ],
    )
    assert args.company_code == "000038.SZ"
    assert args.company_name == "测试公司"
    assert args.risks_file == Path("test.json")


def test_resolve_path_priority_is_cli_then_env_then_default() -> None:
    default = Path("/default/x")
    assert (
        _resolve_path(Path("/cli/x"), {}, "XUNJIAN_X", default) == Path("/cli/x")
    )
    assert (
        _resolve_path(None, {"XUNJIAN_X": "/env/x"}, "XUNJIAN_X", default)
        == Path("/env/x")
    )
    assert _resolve_path(None, {}, "XUNJIAN_X", default) == default


# ---- 单元：风险文件加载 ----


def test_load_risks_accepts_fixture_shape(tmp_path: Path) -> None:
    risks_file = tmp_path / "risks.json"
    risks_file.write_text(
        json.dumps(
            {
                "risks": [
                    {
                        "hypothesis_id": "RISK-A",
                        "description": "风险甲描述。",
                    },
                    {
                        "hypothesis_id": "RISK-B",
                        "description": "风险乙描述。",
                    },
                ],
            },
        ),
        encoding="utf-8",
    )

    risks = _load_risks(risks_file)

    assert [risk.hypothesis_id for risk in risks] == ["RISK-A", "RISK-B"]
    assert risks[0].description == "风险甲描述。"


def test_load_risks_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(InputError, match="不存在"):
        _load_risks(tmp_path / "absent.json")


def test_load_risks_rejects_empty_risks(tmp_path: Path) -> None:
    risks_file = tmp_path / "risks.json"
    risks_file.write_text(json.dumps({"risks": []}), encoding="utf-8")

    with pytest.raises(InputError, match="非空"):
        _load_risks(risks_file)


def test_load_risks_rejects_record_missing_fields(tmp_path: Path) -> None:
    risks_file = tmp_path / "risks.json"
    risks_file.write_text(
        json.dumps({"risks": [{"hypothesis_id": "RISK-A"}]}),
        encoding="utf-8",
    )

    with pytest.raises(InputError, match="description"):
        _load_risks(risks_file)


# ---- 单元：run_cli 的输入校��（不触网）----


def _write_risks(tmp_path: Path, risks: list[dict[str, str]]) -> Path:
    risks_file = tmp_path / "risks.json"
    risks_file.write_text(
        json.dumps({"risks": risks}, ensure_ascii=False),
        encoding="utf-8",
    )
    return risks_file


def test_run_cli_returns_config_error_when_env_missing(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    risks_file = _write_risks(
        tmp_path,
        [{"hypothesis_id": "RISK-A", "description": "风险甲。"}],
    )
    rc = run_cli(
        [
            "--company-code",
            "000038.SZ",
            "--company-name",
            "测试公司",
            "--risks-file",
            str(risks_file),
            "--output-dir",
            str(tmp_path / "out"),
        ],
    )

    assert rc == 2
    captured = capsys.readouterr()
    assert "配置错误" in captured.err


def test_run_cli_returns_input_error_when_risks_file_absent(
    tmp_path: Path,
    monkeypatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        "xunjianagent.user_cli.RuntimeConfig.from_env",
        lambda env: _stub_config(),
    )
    rc = run_cli(
        [
            "--company-code",
            "000038.SZ",
            "--company-name",
            "测试公司",
            "--risks-file",
            str(tmp_path / "absent.json"),
            "--output-dir",
            str(tmp_path / "out"),
        ],
    )

    assert rc == 2
    captured = capsys.readouterr()
    assert "输入错误" in captured.err


def _stub_config():
    from pydantic import SecretStr

    from xunjianagent.config import RuntimeConfig

    return RuntimeConfig(
        base_url="https://model.example/v1",
        api_key=SecretStr("test-only-secret"),
        model_name="test-model",
    )


def test_user_cli_runs_through_formal_assessment_adapter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case_db = tmp_path / "results.sqlite3"
    case_db.write_text("dummy", encoding="utf-8")
    calls: list[dict[str, object]] = []
    task = AssessmentTaskView(
        task_id="TASK-CLI",
        company_code="000038.SZ",
        company_name="测试公司",
        workflow_phase=WorkflowPhase.COMPLETED,
        execution_condition="ready",
        revision=1,
        archived_at=None,
        risk_hypotheses=(),
        risk_points=(),
        audit_records=(),
        report_path=str(tmp_path / "out" / "reports" / "TASK-CLI.md"),
        comprehensive_judgment=ComprehensiveJudgmentView(
            inquiry_likelihood=InquiryLikelihood.LOW,
            overall_risk_level=OverallRiskLevel.LOW,
            reasoning="测试综合研判。",
            core_risk_point_ids=(),
            quantitative_consistency="测试定量一致性。",
        ),
    )
    Path(task.report_path).parent.mkdir(parents=True)
    Path(task.report_path).write_text("# 报告", encoding="utf-8")

    def fake_run_assessment(*_args: object, **kwargs: object) -> AssessmentTaskView:
        calls.append(kwargs)
        return task

    monkeypatch.setattr(
        "xunjianagent.user_cli.run_assessment",
        fake_run_assessment,
    )

    result = _run_assessment_with_params(
        _stub_config(),
        {},
        {
            "company_code": "000038.SZ",
            "company_name": "测试公司",
            "risks_file": _write_risks(
                tmp_path,
                [{"hypothesis_id": "RISK-A", "description": "风险甲。"}],
            ),
            "output_dir": tmp_path / "out",
            "case_database": case_db,
            "info_db": None,
            "task_id": None,
        },
    )

    assert result == 0
    assert len(calls) == 1
    assert calls[0]["company_code"] == "000038.SZ"
    assert calls[0]["state_database"] == tmp_path / "out" / "workflow-state.sqlite3"


# ---- 集成：子进程端到端校验参数与退出码（不触网，配置/输入错误路径）----


def test_subprocess_missing_config_returns_exit_code_2(tmp_path: Path) -> None:
    risks_file = _write_risks(
        tmp_path,
        [{"hypothesis_id": "RISK-A", "description": "风险甲。"}],
    )
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "xunjianagent.user_cli",
            "--company-code",
            "000038.SZ",
            "--company-name",
            "测试公司",
            "--risks-file",
            str(risks_file),
            "--output-dir",
            str(tmp_path / "out"),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env={**_clean_env(), "XUNJIAN_MODEL_NAME": "test-model", "XUNJIAN_SKIP_DOTENV": "1"},
        timeout=30,
    )

    assert completed.returncode == 2, f"stdout={completed.stdout}\nstderr={completed.stderr}"
    assert "配置错误" in completed.stderr


def _clean_env() -> dict[str, str]:
    """剥离 xunjian 相关环境变量，确保配置缺失场景可复现。"""

    import os

    return {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("XUNJIAN_")
    }


# ---- 自动匹配公司信息库（MinerU 全文库） ----


def _write_info_db(
    path: Path,
    rows: list[tuple[str, str, int]],
) -> None:
    """构建最小 MinerU 夹具库：rows = (relative_pdf, code, year)。"""
    import sqlite3

    connection = sqlite3.connect(path)
    connection.executescript(
        """
        CREATE TABLE documents (
            id INTEGER PRIMARY KEY, relative_pdf TEXT NOT NULL UNIQUE,
            title TEXT, code TEXT NOT NULL, year INTEGER NOT NULL,
            page_count INTEGER NOT NULL, chunk_count INTEGER NOT NULL,
            item_count INTEGER NOT NULL
        );
        CREATE TABLE text_items (
            document_id INTEGER NOT NULL, item_index INTEGER NOT NULL,
            page_idx INTEGER, text TEXT, text_level INTEGER,
            heading_level INTEGER,
            PRIMARY KEY (document_id, item_index)
        );
        CREATE TABLE table_items (
            document_id INTEGER NOT NULL, item_index INTEGER NOT NULL,
            page_idx INTEGER, img_path TEXT, table_caption TEXT,
            table_footnote TEXT, table_body TEXT,
            PRIMARY KEY (document_id, item_index)
        );
        """
    )
    for relative_pdf, code, year in rows:
        connection.execute(
            "INSERT INTO documents (relative_pdf, title, code, year,"
            " page_count, chunk_count, item_count) VALUES (?, '', ?, ?, 1, 1, 0)",
            (relative_pdf, code, year),
        )
    connection.commit()
    connection.close()


def test_auto_match_documents_matches_company_and_latest_year(
    tmp_path: Path,
) -> None:
    """按公司代码匹配，多财年取最新年报为主锚。"""

    db = tmp_path / "info.sqlite3"
    _write_info_db(
        db,
        [
            ("000036.SZ/2021/annual_report/cn_2021.pdf", "000036.SZ", 2021),
            ("000036.SZ/2024/annual_report/cn_2024.pdf", "000036.SZ", 2024),
            ("000036.SZ/2024/semi_report/cn_semi.pdf", "000036.SZ", 2024),
            ("000726.SZ/2024/annual_report/cn_726.pdf", "000726.SZ", 2024),
        ],
    )

    matched = _auto_match_documents("000036.SZ", db)
    assert [item.doc_type for item in matched] == ["annual_report", "semi_report"]
    assert matched[0].fiscal_year == 2024  # 多财年取最新年报为主锚
    assert matched[0].doc_id == "cn_2024"

    other = _auto_match_documents("000726.SZ", db)
    assert [item.doc_id for item in other] == ["cn_726"]


def test_auto_match_documents_returns_empty_when_no_match(
    tmp_path: Path,
) -> None:
    """无匹配公司 / 无年报 / 库不存在均返回空列表。"""

    db = tmp_path / "info.sqlite3"
    _write_info_db(
        db,
        [
            ("000726.SZ/2024/semi_report/cn_semi.pdf", "000726.SZ", 2024),
        ],
    )

    assert _auto_match_documents("999999.SZ", db) == []
    # 只有半年报、无年报：不构成主锚，返回空。
    assert _auto_match_documents("000726.SZ", db) == []
    # 库文件不存在。
    assert _auto_match_documents("000726.SZ", tmp_path / "missing.sqlite3") == []
