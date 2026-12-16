"""Skill 库只读 API 的确定性测试（不访问网络、不调真实模型）。

Skill 数据源是仓库内置的 ``xunjianagent/skills/`` 目录（随代码静态绑定），
无需种子数据；仅验证列表/详情的解析结果与错误语义。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from xunjianagent.api import ApiSettings, create_app


def _client(tmp_path: Path) -> TestClient:
    settings = ApiSettings(
        host="127.0.0.1",
        port=8000,
        state_database=tmp_path / "workflow-state.sqlite3",
        reports_directory=tmp_path / "reports",
        cors_origins=("http://localhost:5173",),
        evolution_database=tmp_path / "evolution.sqlite3",
        # 测试内不启动每日总结调度线程。
        evolution_daily_summary=False,
        auth_database=tmp_path / "auth.sqlite3",
    )
    client = TestClient(create_app(settings=settings))
    # skill 路由属业务路由，需先登录拿 Bearer 令牌。
    login = client.post(
        "/api/auth/login",
        json={"username": "admin", "password": settings.auth_initial_password},
    )
    assert login.status_code == 200, login.text
    client.headers.update(
        {"Authorization": f"Bearer {login.json()['token']}"},
    )
    return client


def _skill_by_name(skills: list[dict[str, Any]], name: str) -> dict[str, Any]:
    return next(item for item in skills if item["name"] == name)


def test_列表返回全部内置Skill与未绑定组(tmp_path: Path) -> None:
    client = _client(tmp_path)

    payload = client.get("/api/skills")
    assert payload.status_code == 200, payload.text
    body = payload.json()

    names = {item["name"] for item in body["skills"]}
    assert names == {
        "financial-accounting-verification",
        "governance-related-verification",
        "business-capital-verification",
        "disclosure-legal-market-verification",
        "cross-evidence-verification",
    }

    business = _skill_by_name(body["skills"], "business-capital-verification")
    assert business["group_key"] == "business_capital"
    assert business["group_label"] == "经营与资本运作"
    assert business["primary_categories"] == ["经营风险", "资本运作风险"]
    assert business["display_name"] == "经营与资本运作核查"
    assert "经营风险" in business["description"]
    assert business["reference_names"] == ["business.md", "capital.md"]

    disclosure = _skill_by_name(
        body["skills"],
        "disclosure-legal-market-verification",
    )
    assert disclosure["reference_names"] == [
        "disclosure.md",
        "legal.md",
        "market.md",
    ]

    assert body["groups_without_skill"] == [
        {
            "key": "other_major",
            "label": "其他重大风险",
            "primary_categories": ["其他重大风险"],
        },
    ]


def test_详情返回正文与指导文件全文(tmp_path: Path) -> None:
    client = _client(tmp_path)

    resp = client.get("/api/skills/business-capital-verification")
    assert resp.status_code == 200, resp.text
    detail = resp.json()
    assert detail["group_label"] == "经营与资本运作"
    assert "业务闭环" in detail["skill_markdown"]
    assert [item["filename"] for item in detail["references"]] == [
        "business.md",
        "capital.md",
    ]
    assert all(item["markdown"].strip() for item in detail["references"])


def test_未知或非法Skill名返回404(tmp_path: Path) -> None:
    client = _client(tmp_path)

    assert client.get("/api/skills/nonexistent-skill").status_code == 404
    # 大小写与路径穿越形态均不允许。
    assert (
        client.get("/api/skills/Business-Capital-Verification").status_code == 404
    )
    assert client.get("/api/skills/..").status_code == 404
    assert client.get("/api/skills/..%2Fetc").status_code == 404


def test_未认证访问返回401(tmp_path: Path) -> None:
    settings = ApiSettings(
        host="127.0.0.1",
        port=8000,
        state_database=tmp_path / "workflow-state.sqlite3",
        reports_directory=tmp_path / "reports",
        cors_origins=("http://localhost:5173",),
        evolution_database=tmp_path / "evolution.sqlite3",
        evolution_daily_summary=False,
        auth_database=tmp_path / "auth.sqlite3",
    )
    anonymous = TestClient(create_app(settings=settings))

    assert anonymous.get("/api/skills").status_code == 401
    assert (
        anonymous.get("/api/skills/business-capital-verification").status_code == 401
    )
