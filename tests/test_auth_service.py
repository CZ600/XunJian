"""认证与用户管理机制测试。"""

from __future__ import annotations

import dataclasses
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from xunjianagent.api import ApiSettings, create_app
from xunjianagent.api.auth import (
    AuthStore,
    AuthenticationError,
    INITIAL_USERS,
    hash_password,
    verify_password,
)


INITIAL_PASSWORD = "Xunjian@2026"
# 内置账号用户名（当前仅一个），测试统一引用它，改账号名时无需逐处改测试。
_USERNAME = INITIAL_USERS[0]


def _settings(tmp_path: Path) -> ApiSettings:
    return ApiSettings(
        host="127.0.0.1",
        port=8000,
        state_database=tmp_path / "workflow.sqlite3",
        reports_directory=tmp_path / "reports",
        cors_origins=("http://localhost:5173",),
        auth_database=tmp_path / "auth.sqlite3",
    )


def _client(tmp_path: Path) -> TestClient:
    return TestClient(create_app(settings=_settings(tmp_path)))


def _login(
    client: TestClient,
    username: str = _USERNAME,
    password: str = INITIAL_PASSWORD,
) -> dict[str, object]:
    response = client.post(
        "/api/auth/login",
        json={"username": username, "password": password},
    )
    assert response.status_code == 200, response.text
    return response.json()


def _auth_header(token: object) -> dict[str, str]:
    assert isinstance(token, str)
    return {"Authorization": f"Bearer {token}"}


def test_password_hash_roundtrip_and_salting() -> None:
    first = hash_password("s3cret-password")
    second = hash_password("s3cret-password")

    assert first.startswith("scrypt$")
    assert first != second, "同口令两次哈希必须使用不同盐"
    assert verify_password("s3cret-password", first)
    assert verify_password("s3cret-password", second)
    assert not verify_password("wrong-password", first)
    assert not verify_password("s3cret-password", "not-a-valid-hash")


def test_store_seeds_initial_users_idempotently(tmp_path: Path) -> None:
    store = AuthStore(tmp_path / "auth.sqlite3")

    created = store.seed_initial_users(INITIAL_PASSWORD)
    assert created == list(INITIAL_USERS)

    again = store.seed_initial_users(INITIAL_PASSWORD)
    assert again == [], "重复初始化不得重建或覆盖已有用户"

    usernames = {record.username for record in store.list_users()}
    assert usernames == set(INITIAL_USERS)


def test_seed_never_overwrites_changed_password(tmp_path: Path) -> None:
    store = AuthStore(tmp_path / "auth.sqlite3")
    store.seed_initial_users(INITIAL_PASSWORD)
    store.reset_password(_USERNAME, "changed-password-1")

    store.seed_initial_users(INITIAL_PASSWORD)

    session = store.authenticate(_USERNAME, "changed-password-1")
    assert session.username == _USERNAME


def test_store_persists_hashed_password_only(tmp_path: Path) -> None:
    database = tmp_path / "auth.sqlite3"
    AuthStore(database).seed_initial_users(INITIAL_PASSWORD)

    with sqlite3.connect(database) as connection:
        hashes = [
            row[0] for row in connection.execute("SELECT password_hash FROM users")
        ]

    assert hashes, "用户表必须有口令哈希"
    for encoded in hashes:
        assert encoded.startswith("scrypt$")
        assert INITIAL_PASSWORD not in encoded


def test_login_success_returns_bearer_token(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        body = _login(client, _USERNAME)

    assert body["token_type"] == "bearer"
    assert body["username"] == _USERNAME
    assert body["expires_at"]


@pytest.mark.parametrize("username", list(INITIAL_USERS))
def test_all_initial_users_can_login(
    tmp_path: Path,
    username: str,
) -> None:
    with _client(tmp_path) as client:
        body = _login(client, username)

    assert body["username"] == username


def test_login_rejects_wrong_password_and_unknown_user(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        wrong = client.post(
            "/api/auth/login",
            json={"username": _USERNAME, "password": "totally-wrong"},
        )
        unknown = client.post(
            "/api/auth/login",
            json={"username": "nobody", "password": INITIAL_PASSWORD},
        )

    assert wrong.status_code == 401
    assert wrong.json()["detail"] == "用户名或密码错误"
    assert unknown.status_code == 401
    assert unknown.json()["detail"] == "用户名或密码错误"


def test_business_routes_require_authentication(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        no_token = client.get("/api/assessment-tasks")
        bad_scheme = client.get(
            "/api/assessment-tasks",
            headers={"Authorization": "Basic abcdef"},
        )
        bad_token = client.get(
            "/api/assessment-tasks",
            headers={"Authorization": "Bearer not-a-real-token"},
        )
        health = client.get("/api/health")

    assert no_token.status_code == 401
    assert bad_scheme.status_code == 401
    assert bad_token.status_code == 401
    assert health.status_code == 200, "健康检查必须保持开放"


def test_business_routes_accept_bearer_token(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        token = _login(client)["token"]

        listed = client.get(
            "/api/assessment-tasks",
            headers=_auth_header(token),
        )

    assert listed.status_code == 200
    assert listed.json()["total"] == 0


def test_me_and_logout(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        token = _login(client, _USERNAME)["token"]
        headers = _auth_header(token)

        me = client.get("/api/auth/me", headers=headers)
        assert me.status_code == 200
        assert me.json()["username"] == _USERNAME

        logout = client.post("/api/auth/logout", headers=headers)
        assert logout.status_code == 204

        after_logout = client.get("/api/auth/me", headers=headers)
        assert after_logout.status_code == 401, "注销后令牌必须立即失效"


def test_change_password_keeps_current_session_only(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        current_token = _login(client, _USERNAME)["token"]
        other_token = _login(client, _USERNAME)["token"]

        changed = client.put(
            "/api/auth/me/password",
            headers=_auth_header(current_token),
            json={
                "old_password": INITIAL_PASSWORD,
                "new_password": "brand-new-pass-2",
            },
        )
        assert changed.status_code == 200

        still_valid = client.get(
            "/api/auth/me",
            headers=_auth_header(current_token),
        )
        assert still_valid.status_code == 200, "当前会话应当保留"

        kicked = client.get(
            "/api/auth/me",
            headers=_auth_header(other_token),
        )
        assert kicked.status_code == 401, "改密后本人其余会话必须注销"

        relogin_old = client.post(
            "/api/auth/login",
            json={"username": _USERNAME, "password": INITIAL_PASSWORD},
        )
        assert relogin_old.status_code == 401, "旧口令必须失效"

        relogin_new = client.post(
            "/api/auth/login",
            json={"username": _USERNAME, "password": "brand-new-pass-2"},
        )
        assert relogin_new.status_code == 200


def test_change_password_rejects_wrong_old_password(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        token = _login(client)["token"]

        response = client.put(
            "/api/auth/me/password",
            headers=_auth_header(token),
            json={
                "old_password": "not-the-old-one",
                "new_password": "brand-new-pass-2",
            },
        )

    assert response.status_code == 401
    assert response.json()["detail"] == "原密码不正确"


def test_change_password_enforces_policy(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        token = _login(client)["token"]

        response = client.put(
            "/api/auth/me/password",
            headers=_auth_header(token),
            json={
                "old_password": INITIAL_PASSWORD,
                "new_password": "short",
            },
        )

    assert response.status_code == 422


def test_user_list_hides_password_material(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        token = _login(client)["token"]

        response = client.get("/api/auth/users", headers=_auth_header(token))

    assert response.status_code == 200
    body = response.json()
    assert {item["username"] for item in body["items"]} == set(INITIAL_USERS)
    assert body["total"] == len(INITIAL_USERS)
    for item in body["items"]:
        assert set(item) == {"username", "created_at", "updated_at"}


def test_sessions_survive_app_restart(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    with TestClient(create_app(settings=settings)) as first:
        token = _login(first)["token"]

    with TestClient(create_app(settings=settings)) as restarted:
        me = restarted.get("/api/auth/me", headers=_auth_header(token))

    assert me.status_code == 200
    assert me.json()["username"] == _USERNAME


def test_custom_initial_password_from_settings(tmp_path: Path) -> None:
    settings = dataclasses.replace(
        _settings(tmp_path),
        auth_initial_password="Custom-Init-Pw-1",
    )

    with TestClient(create_app(settings=settings)) as client:
        default_login = client.post(
            "/api/auth/login",
            json={"username": _USERNAME, "password": INITIAL_PASSWORD},
        )
        custom_login = client.post(
            "/api/auth/login",
            json={"username": _USERNAME, "password": "Custom-Init-Pw-1"},
        )

    assert default_login.status_code == 401, "必须使用配置覆盖后的初始口令"
    assert custom_login.status_code == 200


def test_admin_reset_password_revokes_sessions(tmp_path: Path) -> None:
    store = AuthStore(tmp_path / "auth.sqlite3")
    store.seed_initial_users(INITIAL_PASSWORD)
    session = store.authenticate(_USERNAME, INITIAL_PASSWORD)

    assert store.reset_password(_USERNAME, "admin-reset-pw-9")
    assert store.resolve_session(session.token) is None
    with pytest.raises(AuthenticationError):
        store.authenticate(_USERNAME, INITIAL_PASSWORD)
    assert store.authenticate(_USERNAME, "admin-reset-pw-9").username == _USERNAME
    assert not store.reset_password("ghost", "admin-reset-pw-9")
