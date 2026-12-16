#!/usr/bin/env python3
"""询鉴 Windows 便携版打包脚本。

默认串联：全新构建前端 → 同步锁定的 Python 依赖 → PyInstaller onedir 打包
→ 组装外置配置模板和 MinerU 公司全文库。

用法::

    uv run python build/build_exe.py

调试 PyInstaller、暂时不复制约 1.7 GB 公司全文库时::

    uv run python build/build_exe.py --skip-frontend-build --skip-company-db

若旧 ``dist/xunjian`` 已经运行并产生用户数据，脚本默认拒绝覆盖。确认已经备份且
确实要清理时，显式增加 ``--force-clean-runtime-data``。
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from pathlib import Path
from shlex import join as format_command

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "build" / "xunjian.spec"
DIST_DIR = ROOT / "dist" / "xunjian"
COMPANY_DB = ROOT / "var" / "mineru_testset" / "mineru_testset_content.sqlite3"
PACKAGED_COMPANY_DB = (
    DIST_DIR / "data" / "company-info" / "mineru_testset_content.sqlite3"
)
PACKAGE_ENV_TEMPLATE = ROOT / "build" / ".env.example"


def run(command: list[str], cwd: Path | None = None) -> None:
    """执行命令，失败时保留原始返回码。"""

    print(f">>> {format_command(command)}  (cwd={cwd or ROOT})", flush=True)
    executable = shutil.which(command[0])
    if executable is None:
        raise SystemExit(f"找不到构建命令：{command[0]}")
    resolved_command = [executable, *command[1:]]
    environment = os.environ.copy()
    # pnpm 在 CI 模式下不会因需要重建 node_modules 而等待交互确认。
    environment.setdefault("CI", "true")
    try:
        if Path(executable).suffix.lower() in {".cmd", ".bat"}:
            # Windows 的 pnpm 通常是 .cmd 包装器，CreateProcess 不能直接执行。
            subprocess.run(
                subprocess.list2cmdline(resolved_command),
                cwd=cwd,
                check=True,
                env=environment,
                shell=True,
            )
        else:
            subprocess.run(
                resolved_command,
                cwd=cwd,
                check=True,
                env=environment,
            )
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode) from error


def build_frontend() -> None:
    """按锁文件安装依赖并始终生成当前源码对应的前端产物。"""

    run(
        [
            "pnpm",
            "install",
            "--frozen-lockfile",
            "--prefer-offline",
            "--network-concurrency=16",
        ],
        cwd=ROOT / "front",
    )
    run(["pnpm", "build"], cwd=ROOT / "front")


def sync_deps() -> None:
    """严格按 uv.lock 同步依赖（默认依赖组包含 PyInstaller）。"""

    run(["uv", "sync", "--frozen"], cwd=ROOT)


def _remove_build_tree(target: Path) -> None:
    """只清理项目根内明确的打包产物目录。"""

    resolved_root = ROOT.resolve()
    resolved_target = target.resolve()
    if (
        resolved_target == resolved_root
        or resolved_root not in resolved_target.parents
    ):
        raise RuntimeError(f"拒绝清理项目目录之外的路径：{resolved_target}")
    if resolved_target.exists():
        print(f"清理旧产物：{resolved_target}", flush=True)
        shutil.rmtree(resolved_target)


def ensure_output_is_disposable(*, force: bool) -> None:
    """避免重新打包时误删已经投入使用的便携版数据。"""

    if force or not DIST_DIR.exists():
        return
    runtime_markers = [
        DIST_DIR / ".env",
        DIST_DIR / "data" / "workflow-state.sqlite3",
        DIST_DIR / "data" / "auth.sqlite3",
        DIST_DIR / "data" / "evolution.sqlite3",
        DIST_DIR / "data" / "reports",
        DIST_DIR / "data" / "logs",
        # 兼容旧版 .env 产生的目录。
        DIST_DIR / "var" / "workflow-state.sqlite3",
        DIST_DIR / "reports",
        DIST_DIR / "logs",
    ]
    existing = [path for path in runtime_markers if path.exists()]
    if not existing:
        return
    rendered = "\n".join(f"  - {path}" for path in existing)
    raise SystemExit(
        "检测到便携版运行数据，拒绝清理 dist：\n"
        f"{rendered}\n"
        "请先备份或改名旧的 dist/xunjian；确认可以删除时增加 "
        "--force-clean-runtime-data。"
    )


def clean_outputs(*, force_runtime_data: bool = False) -> None:
    """清理旧的 PyInstaller 产物，避免过期文件混入分发目录。"""

    ensure_output_is_disposable(force=force_runtime_data)
    _remove_build_tree(ROOT / "dist")
    _remove_build_tree(ROOT / "build" / "xunjian")


def run_pyinstaller() -> None:
    """执行 PyInstaller onedir 打包。"""

    run(["uv", "run", "pyinstaller", str(SPEC), "--noconfirm"], cwd=ROOT)


def assemble_distribution(*, include_company_db: bool) -> None:
    """组装不能或不应内嵌到 PyInstaller `_internal` 的外置文件。"""

    if not DIST_DIR.is_dir():
        raise RuntimeError(f"PyInstaller 产物不存在：{DIST_DIR}")

    shutil.copy2(PACKAGE_ENV_TEMPLATE, DIST_DIR / ".env.example")
    if include_company_db:
        if not COMPANY_DB.is_file():
            raise FileNotFoundError(
                "公司全文库不存在："
                f"{COMPANY_DB}。若只想验证 exe，请增加 --skip-company-db。"
            )
        PACKAGED_COMPANY_DB.parent.mkdir(parents=True, exist_ok=True)
        print(
            f"复制公司全文库（{COMPANY_DB.stat().st_size / 1024**3:.2f} GiB）："
            f"{PACKAGED_COMPANY_DB}",
            flush=True,
        )
        shutil.copy2(COMPANY_DB, PACKAGED_COMPANY_DB)


def validate_distribution(*, include_company_db: bool) -> None:
    """检查启动所需的关键产物，尽早暴露漏包。"""

    required = [
        DIST_DIR / "xunjian.exe",
        DIST_DIR / ".env.example",
        DIST_DIR / "_internal" / "web" / "index.html",
        DIST_DIR / "_internal" / "results.sqlite3",
        DIST_DIR / "_internal" / "xunjianagent" / "skills",
        DIST_DIR / "_internal" / "xunjianagent" / "LightGBM",
        DIST_DIR / "_internal" / "xunjianagent" / "risk_hypothesis" / "data",
    ]
    if include_company_db:
        required.append(PACKAGED_COMPANY_DB)
    missing = [path for path in required if not path.exists()]
    if missing:
        rendered = "\n".join(f"  - {path}" for path in missing)
        raise RuntimeError(f"分发目录缺少关键文件：\n{rendered}")


def validate_frozen_runtime() -> None:
    """运行 exe 内部自检，验证动态 Python 模块、DLL 与模型均可加载。"""

    executable = DIST_DIR / "xunjian.exe"
    run(
        [str(executable), "--packaging-self-test"],
        cwd=DIST_DIR,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-frontend-build",
        action="store_true",
        help="复用已有 front/dist；仅用于本地加速调试",
    )
    parser.add_argument(
        "--skip-company-db",
        action="store_true",
        help="不复制 MinerU 公司全文库；产物只能做启动/界面验证",
    )
    parser.add_argument(
        "--force-clean-runtime-data",
        action="store_true",
        help="确认已备份后，允许清理 dist 中的 .env、状态库和报告",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    # 在耗时的依赖安装和构建前先失败，避免用户等到最后才发现 dist 受保护。
    ensure_output_is_disposable(force=args.force_clean_runtime_data)
    if not args.skip_frontend_build:
        build_frontend()
    elif not (ROOT / "front" / "dist" / "index.html").is_file():
        raise SystemExit("front/dist 不存在，不能使用 --skip-frontend-build")

    sync_deps()
    clean_outputs(force_runtime_data=args.force_clean_runtime_data)
    run_pyinstaller()
    assemble_distribution(include_company_db=not args.skip_company_db)
    validate_distribution(include_company_db=not args.skip_company_db)
    validate_frozen_runtime()

    exe = DIST_DIR / "xunjian.exe"
    print("\n打包完成。", flush=True)
    print(f"  可执行程序：{exe}", flush=True)
    print(f"  分发目录：{DIST_DIR}", flush=True)
    print("  使用前：复制 .env.example 为 .env，并填写模型配置。", flush=True)
    if args.skip_company_db:
        print(
            "  注意：本次未包含公司全文库，正式分发前请重新运行且不要传 "
            "--skip-company-db。",
            flush=True,
        )


if __name__ == "__main__":
    main()
