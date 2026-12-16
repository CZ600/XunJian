"""询鉴 API 的用户管理与登录控制。

密码使用 scrypt 加盐哈希存储，数据库中不保留任何明文口令；会话令牌
只在登录响应中出现一次，落库的是令牌的 SHA-256 摘要。每次数据库操作
独立建连，FastAPI 线程池并发调用安全。
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Iterator

# 初始账号集合：服务启动时幂等创建，已存在的用户不会被覆盖。
INITIAL_USERS: tuple[str, ...] = ("admin",)
DEFAULT_INITIAL_PASSWORD = "Xunjian@2026"

DEFAULT_SESSION_TTL_HOURS = 24 * 7

MIN_PASSWORD_LENGTH = 8
MAX_PASSWORD_LENGTH = 128

_SCRYPT_N = 2**14
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_DKLEN = 32
_SALT_BYTES = 16


class AuthenticationError(Exception):
    """用户名或密码错误，或用户已被禁用。"""

    def __init__(self, message: str = "用户名或密码错误") -> None:
        super().__init__(message)


class PasswordPolicyError(ValueError):
    """新密码不满足安全策略。"""


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _iso(moment: datetime) -> str:
    return moment.isoformat()


def _parse_iso(value: str) -> datetime:
    return datetime.fromisoformat(value)


def hash_password(password: str) -> str:
    """生成 ``scrypt$N$r$p$salt_hex$digest_hex`` 格式的密码哈希。"""

    salt = secrets.token_bytes(_SALT_BYTES)
    digest = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=_SCRYPT_DKLEN,
    )
    return "$".join(
        (
            "scrypt",
            str(_SCRYPT_N),
            str(_SCRYPT_R),
            str(_SCRYPT_P),
            salt.hex(),
            digest.hex(),
        ),
    )


# 用户不存在时也执行一次同代价哈希，抹平登录耗时差，避免用户名枚举。
# 必须在 hash_password 定义之后求值。
_DUMMY_PASSWORD_HASH = hash_password("timing-equalizer-dummy-password")


def verify_password(password: str, encoded: str) -> bool:
    """恒定时间校验密码；哈希格式非法时按不匹配处理。"""

    try:
        scheme, n_text, r_text, p_text, salt_hex, digest_hex = encoded.split("$")
        if scheme != "scrypt":
            return False
        n, r, p = int(n_text), int(r_text), int(p_text)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(digest_hex)
    except (AttributeError, ValueError):
        return False
    digest = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=n,
        r=r,
        p=p,
        dklen=len(expected),
    )
    return hmac.compare_digest(digest, expected)


def validate_password_policy(password: str) -> None:
    """校验新密码长度策略；更复杂的组合规则由用户自行把握。"""

    if not MIN_PASSWORD_LENGTH <= len(password) <= MAX_PASSWORD_LENGTH:
        raise PasswordPolicyError(
            f"新密码长度必须在 {MIN_PASSWORD_LENGTH} 到 "
            f"{MAX_PASSWORD_LENGTH} 个字符之间",
        )


@dataclass(frozen=True, slots=True)
class UserRecord:
    """对外可见的用户信息，不包含任何口令材料。"""

    username: str
    created_at: str
    updated_at: str


@dataclass(frozen=True, slots=True)
class Session:
    """一次成功登录产生的会话。"""

    token: str
    username: str
    created_at: str
    expires_at: str


@dataclass(frozen=True, slots=True)
class AuthStore:
    """SQLite 支撑的用户与会话存取，配合 API 进程内的单实例使用。"""

    database: Path
    session_ttl_hours: int = DEFAULT_SESSION_TTL_HOURS

    def __post_init__(self) -> None:
        if self.session_ttl_hours < 1:
            raise ValueError("会话有效期必须至少为 1 小时")
        Path(self.database).parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    username TEXT PRIMARY KEY,
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sessions (
                    token_hash TEXT PRIMARY KEY,
                    username TEXT NOT NULL REFERENCES users (username),
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_sessions_username
                    ON sessions (username);
                CREATE INDEX IF NOT EXISTS idx_sessions_expires_at
                    ON sessions (expires_at);
                """,
            )

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.database, timeout=10)
        try:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("PRAGMA busy_timeout = 10000")
            yield connection
            connection.commit()
        finally:
            connection.close()

    def ensure_user(self, username: str, password: str) -> bool:
        """确保用户存在；已存在的用户口令不受影响。返回是否新建。"""

        validate_password_policy(password)
        now = _iso(_utcnow())
        with self._connection() as connection:
            cursor = connection.execute(
                "INSERT OR IGNORE INTO users"
                " (username, password_hash, created_at, updated_at)"
                " VALUES (?, ?, ?, ?)",
                (username, hash_password(password), now, now),
            )
            return cursor.rowcount == 1

    def seed_initial_users(
        self,
        initial_password: str = DEFAULT_INITIAL_PASSWORD,
        *,
        usernames: tuple[str, ...] = INITIAL_USERS,
    ) -> list[str]:
        """幂等初始化内置账号，返回本次实际新建的用户名列表。"""

        created: list[str] = []
        for username in usernames:
            if self.ensure_user(username, initial_password):
                created.append(username)
        return created

    def list_users(self) -> list[UserRecord]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT username, created_at, updated_at FROM users"
                " ORDER BY username",
            ).fetchall()
        return [UserRecord(**dict(row)) for row in rows]

    def authenticate(self, username: str, password: str) -> Session:
        """校验用户名与密码，成功时创建会话并返回明文令牌。"""

        with self._connection() as connection:
            row = connection.execute(
                "SELECT password_hash FROM users WHERE username = ?",
                (username,),
            ).fetchone()
        if row is None:
            verify_password(password, _DUMMY_PASSWORD_HASH)
            raise AuthenticationError()
        if not verify_password(password, row["password_hash"]):
            raise AuthenticationError()

        now = _utcnow()
        expires = now + timedelta(hours=self.session_ttl_hours)
        token = secrets.token_urlsafe(32)
        token_hash = hashlib.sha256(token.encode("ascii")).hexdigest()
        with self._connection() as connection:
            connection.execute(
                "DELETE FROM sessions WHERE expires_at < ?",
                (_iso(now),),
            )
            connection.execute(
                "INSERT INTO sessions"
                " (token_hash, username, created_at, expires_at)"
                " VALUES (?, ?, ?, ?)",
                (token_hash, username, _iso(now), _iso(expires)),
            )
        return Session(
            token=token,
            username=username,
            created_at=_iso(now),
            expires_at=_iso(expires),
        )

    def resolve_session(self, token: str) -> UserRecord | None:
        """按明文令牌解析当前有效会话对应的用户。"""

        if not token:
            return None
        token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
        with self._connection() as connection:
            row = connection.execute(
                "SELECT u.username, u.created_at, u.updated_at"
                " FROM sessions s JOIN users u ON u.username = s.username"
                " WHERE s.token_hash = ? AND s.expires_at > ?",
                (token_hash, _iso(_utcnow())),
            ).fetchone()
        return UserRecord(**dict(row)) if row is not None else None

    def revoke_session(self, token: str) -> bool:
        """注销会话；令牌已失效时返回 False。"""

        token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
        with self._connection() as connection:
            cursor = connection.execute(
                "DELETE FROM sessions WHERE token_hash = ?",
                (token_hash,),
            )
            return cursor.rowcount == 1

    def reset_password(self, username: str, new_password: str) -> bool:
        """管理员重置口令：无需旧口令，成功后注销该用户全部会话。"""

        validate_password_policy(new_password)
        with self._connection() as connection:
            cursor = connection.execute(
                "UPDATE users SET password_hash = ?, updated_at = ?"
                " WHERE username = ?",
                (hash_password(new_password), _iso(_utcnow()), username),
            )
            if cursor.rowcount == 0:
                return False
            connection.execute(
                "DELETE FROM sessions WHERE username = ?",
                (username,),
            )
            return True

    def change_password(
        self,
        username: str,
        *,
        old_password: str,
        new_password: str,
        keep_token: str | None = None,
    ) -> None:
        """校验旧口令后更新哈希，并注销该用户除当前会话外的全部会话。"""

        validate_password_policy(new_password)
        with self._connection() as connection:
            row = connection.execute(
                "SELECT password_hash FROM users WHERE username = ?",
                (username,),
            ).fetchone()
        if row is None or not verify_password(old_password, row["password_hash"]):
            raise AuthenticationError()

        keep_hash: str | None = None
        if keep_token is not None:
            keep_hash = hashlib.sha256(
                keep_token.encode("utf-8"),
            ).hexdigest()
        with self._connection() as connection:
            connection.execute(
                "UPDATE users SET password_hash = ?, updated_at = ?"
                " WHERE username = ?",
                (hash_password(new_password), _iso(_utcnow()), username),
            )
            connection.execute(
                "DELETE FROM sessions WHERE username = ?"
                " AND (? IS NULL OR token_hash != ?)",
                (username, keep_hash, keep_hash),
            )
