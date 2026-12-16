"""认证管理命令行工具。

供服务器管理员在 API 进程外管理账号：

```powershell
uv run python -m xunjianagent.api.auth_admin list
uv run python -m xunjianagent.api.auth_admin add zhangsan
uv run python -m xunjianagent.api.auth_admin reset-password zhangsan
```

用户数据库位置读取与 API 相同的环境变量（``XUNJIAN_API_AUTH_DATABASE``）。
新口令缺省时交互式输入，不回显。
"""

from __future__ import annotations

import argparse
import getpass
import sys

from xunjianagent.api.auth import (
    AuthStore,
    PasswordPolicyError,
    validate_password_policy,
)


def _store_from_env() -> AuthStore:
    from xunjianagent.api.settings import ApiSettings

    settings = ApiSettings.from_env()
    return AuthStore(
        settings.auth_database,
        session_ttl_hours=settings.auth_session_ttl_hours,
    )


def _prompt_password() -> str:
    while True:
        password = getpass.getpass("请输入新密码：")
        confirmation = getpass.getpass("请再次输入新密码：")
        if password != confirmation:
            print("两次输入不一致，请重试。")
            continue
        try:
            validate_password_policy(password)
        except PasswordPolicyError as error:
            print(f"{error}，请重试。")
            continue
        return password


def _command_list(store: AuthStore, _args: argparse.Namespace) -> int:
    users = store.list_users()
    if not users:
        print("用户库为空。")
        return 0
    print(f"{'用户名':<14}{'创建时间':<32}{'最近更新'}")
    for record in users:
        print(f"{record.username:<14}{record.created_at:<32}{record.updated_at}")
    return 0


def _command_add(store: AuthStore, args: argparse.Namespace) -> int:
    password = args.password if args.password else _prompt_password()
    try:
        created = store.ensure_user(args.username, password)
    except PasswordPolicyError as error:
        print(f"创建失败：{error}")
        return 2
    if created:
        print(f"用户 {args.username} 创建成功。")
    else:
        print(f"用户 {args.username} 已存在，口令未改动。")
    return 0


def _command_reset_password(store: AuthStore, args: argparse.Namespace) -> int:
    password = args.password if args.password else _prompt_password()
    try:
        if not store.reset_password(args.username, password):
            print(f"用户 {args.username} 不存在。")
            return 2
    except PasswordPolicyError as error:
        print(f"重置失败：{error}")
        return 2
    print(f"用户 {args.username} 的密码已重置，其全部会话已注销。")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m xunjianagent.api.auth_admin",
        description="询鉴 API 用户管理工具",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    list_parser = subparsers.add_parser("list", help="列出全部用户")
    list_parser.set_defaults(handler=_command_list)

    add_parser = subparsers.add_parser("add", help="新增用户")
    add_parser.add_argument("username")
    add_parser.add_argument("password", nargs="?", default=None)
    add_parser.set_defaults(handler=_command_add)

    reset_parser = subparsers.add_parser(
        "reset-password",
        help="重置用户密码并注销其全部会话",
    )
    reset_parser.add_argument("username")
    reset_parser.add_argument("password", nargs="?", default=None)
    reset_parser.set_defaults(handler=_command_reset_password)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    store = _store_from_env()
    handler = args.handler
    return handler(store, args)


if __name__ == "__main__":
    sys.exit(main())
