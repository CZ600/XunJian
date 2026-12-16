#!/usr/bin/env python3
"""询鉴 Windows 精简便携版打包脚本（目标 tar.xz ≤ 450MB）。

在 ``build/build_exe.py`` 全量便携版（约 2.5GB）基础上的精简版，差异：

- spec 裁掉本地向量化链与 LightGBM 训练数据（见 ``xunjian-slim.spec``）；
- 外置 RAG 索引到 exe 同级 ``var/case-index``（``ApiSettings`` 默认相对
  路径在 frozen 下解析到 exe 同级，无需改 server.py）；
- ``.env`` 打包时从本地 ``.env`` 注入模型与向量化凭据，解压后双击
  ``xunjian.exe`` 即用（Key 只进分发 tar 包，不进 git）；
- 产物整体 tar.xz 多线程压缩，输出 ``output/deployment/`` 下。

LightGBM 裁剪依据（2026-10-25 实证）：predict 链读取
``data/问询函列表.csv`` 与 ``data/announcements_events_filled.csv``，
不读 ``train_samples_*.csv``（``SAMPLES_CSV`` 仅训练路径使用）；
``sz_disclosure_output`` 披露宽表在本仓库与全量便携版中本就不存在，
特征降级为缺失是既有行为，精简包无回归。

用法::

    uv run python build/build_exe_slim.py
    可选：--skip-frontend-build（复用 front/dist，调试）
          --skip-company-db（不带 1.7GB 公司全文库，调体积）
          --skip-compress（只出目录不出 tar.xz，调试）
          --force-clean-runtime-data（确认后清理含运行数据的旧产物）
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD_DIR = ROOT / "build"
sys.path.insert(0, str(BUILD_DIR))
sys.path.insert(0, str(ROOT))

from build_exe import (  # noqa: E402  （依赖上面的 sys.path 注入）
    build_frontend,
    run,
    sync_deps,
)

# 随精简包注入 .env 的配置项：大模型端点/Key/模型名，以及远程向量化端点
# （精简包不含本地向量化权重，语义检索只能走远程编码）。
_INJECTED_ENV_KEYS = (
    "XUNJIAN_OPENAI_BASE_URL",
    "XUNJIAN_OPENAI_API_KEY",
    "XUNJIAN_MODEL_NAME",
    "XUNJIAN_EMBEDDING_BASE_URL",
    "XUNJIAN_EMBEDDING_API_KEY",
    "XUNJIAN_EMBEDDING_MODEL",
)


def _load_local_model_config() -> dict[str, str]:
    """读取本地 .env 中待注入精简包的模型配置。

    只取 _INJECTED_ENV_KEYS 列出的项，其余本地配置（开发库路径等）一律
    不带入包。Key 值仅进入分发包，不写入任何 git 跟踪文件。
    """

    env_path = ROOT / ".env"
    values: dict[str, str] = {}
    for line in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        if key in _INJECTED_ENV_KEYS and value:
            values[key] = value
    missing = [k for k in _INJECTED_ENV_KEYS if k not in values]
    if missing:
        rendered = "\n".join(f"  {k}" for k in missing)
        raise SystemExit(
            f"本地 .env 缺少待注入项，无法生成开箱即用的部署配置：\n{rendered}"
        )
    return values

SPEC = BUILD_DIR / "xunjian-slim.spec"
DIST_DIR = ROOT / "dist" / "xunjian-slim"
COMPANY_DB = ROOT / "var" / "mineru_testset" / "mineru_testset_content.sqlite3"
CASE_INDEX_DIR = ROOT / "var" / "case-index"

# 分发包体积预算（MB）：超出时明确警告而非静默交付超重包。
SIZE_BUDGET_MB = 450

# Windows 便携精简版 .env：只预填凭据与远程向量化端点；监听地址与数据
# 路径保持默认（127.0.0.1:8000；可写数据由 server.py 落 exe 同级 data/）。
DEPLOY_ENV_TEMPLATE = """\
# 询鉴 Windows 精简便携版配置（打包脚本自动生成）。
# 大模型与向量化凭据已按打包机配置预填，解压后双击 xunjian.exe 即可使用。
# 如需更换模型服务，同步修改 BASE_URL / MODEL_NAME / API_KEY 三项即可。
XUNJIAN_OPENAI_BASE_URL={XUNJIAN_OPENAI_BASE_URL}
XUNJIAN_OPENAI_API_KEY={XUNJIAN_OPENAI_API_KEY}
XUNJIAN_MODEL_NAME={XUNJIAN_MODEL_NAME}

# 文本向量化：远程向量化端点（取自打包机本地 .env）。RAG 索引按该模型
# 构建，勿改模型名；本精简包不含本地向量化权重，若删除本节，案例语义
# 检索将不可用（远程端点是唯一编码途径）。
XUNJIAN_EMBEDDING_BASE_URL={XUNJIAN_EMBEDDING_BASE_URL}
XUNJIAN_EMBEDDING_API_KEY={XUNJIAN_EMBEDDING_API_KEY}
XUNJIAN_EMBEDDING_MODEL={XUNJIAN_EMBEDDING_MODEL}
"""

USAGE_README = """\
询鉴 Windows 精简便携版 使用说明
====================================

1. 解压（三选一）：
   - Windows 10 (1803+) 命令行：tar -xJf xunjian-windows-slim-*.tar.xz
   - 7-Zip / WinRAR 图形界面右键解压
   - 解压后磁盘占用约 2.2 GB，请确保目标盘有足够空间

2. 启动：双击 xunjian.exe（保留控制台窗口；关闭窗口即停止服务）。
   默认地址 http://127.0.0.1:8000，浏览器会自动打开；端口被占用时
   自动顺延（至 9000）。

3. 登录：内置账号 admin，初始密码 Xunjian@2026（首次登录后请修改）。

4. 模型与向量化配置已按打包机的本地 .env 预填（见同目录 .env），
   开箱即用；案例语义检索依赖其中的向量化端点配置。

5. 运行产生的状态库、报告与日志保存在 data/ 子目录，升级程序时先
   备份并保留该目录。
"""


def ensure_output_is_disposable(*, force: bool) -> None:
    """避免重新打包时误删已投入使用的精简版运行数据。

    与全量版不同，本目录的 ``.env`` 由打包脚本生成（凭据来自本地
    ``.env``，可随时再生成），不作为运行数据保护。
    """

    if force or not DIST_DIR.exists():
        return
    runtime_markers = [
        DIST_DIR / "data" / "workflow-state.sqlite3",
        DIST_DIR / "data" / "auth.sqlite3",
        DIST_DIR / "data" / "evolution.sqlite3",
        DIST_DIR / "data" / "reports",
        DIST_DIR / "data" / "logs",
    ]
    existing = [path for path in runtime_markers if path.exists()]
    if not existing:
        return
    rendered = "\n".join(f"  - {path}" for path in existing)
    raise SystemExit(
        "检测到精简版运行数据，拒绝清理 dist/xunjian-slim：\n"
        f"{rendered}\n"
        "请先备份或改名旧目录；确认可以删除时增加 "
        "--force-clean-runtime-data。",
    )


def clean_outputs() -> None:
    """清理旧的精简版产物，避免过期文件混入分发目录。"""

    if DIST_DIR.exists():
        print(f"清理旧产物：{DIST_DIR}", flush=True)
        shutil.rmtree(DIST_DIR)


def run_pyinstaller() -> None:
    run(["uv", "run", "pyinstaller", str(SPEC), "--noconfirm"], cwd=ROOT)


def validate_frozen_runtime() -> None:
    """运行精简版 exe 内部自检，验证动态模块、DLL 与模型可加载。

    不能复用 ``build_exe.validate_frozen_runtime``：其内部硬编码全量版
    产物目录 dist/xunjian，会检错 exe。
    """

    executable = DIST_DIR / "xunjian.exe"
    run([str(executable), "--packaging-self-test"], cwd=DIST_DIR)


def assemble_distribution(*, include_company_db: bool) -> None:
    """组装外置数据、预填 .env 与使用说明。"""

    if not DIST_DIR.is_dir():
        raise RuntimeError(f"PyInstaller 产物不存在：{DIST_DIR}")

    config = _load_local_model_config()
    (DIST_DIR / ".env").write_text(
        DEPLOY_ENV_TEMPLATE.format(**config),
        encoding="utf-8",
    )
    print("已生成预填 .env（凭据来自本地 .env，仅进入分发包）", flush=True)

    (DIST_DIR / "使用说明.txt").write_text(USAGE_README, encoding="utf-8")

    if not CASE_INDEX_DIR.is_dir():
        raise FileNotFoundError(
            f"RAG 案例索引不存在：{CASE_INDEX_DIR}（需先按平台 BGE-M3 构建）",
        )
    target_index = DIST_DIR / "var" / "case-index"
    print(f"复制 RAG 案例索引：{CASE_INDEX_DIR} -> {target_index}", flush=True)
    shutil.copytree(CASE_INDEX_DIR, target_index)

    if include_company_db:
        if not COMPANY_DB.is_file():
            raise FileNotFoundError(
                f"公司全文库不存在：{COMPANY_DB}。若只想调体积，请增加 "
                "--skip-company-db。",
            )
        packaged = (
            DIST_DIR / "data" / "company-info" / "mineru_testset_content.sqlite3"
        )
        packaged.parent.mkdir(parents=True, exist_ok=True)
        print(
            f"复制公司全文库（{COMPANY_DB.stat().st_size / 1024**3:.2f} GiB）："
            f"{packaged}",
            flush=True,
        )
        shutil.copy2(COMPANY_DB, packaged)


def validate_distribution(*, include_company_db: bool) -> None:
    """检查启动所需关键产物，并防"裁剪失效"倒退。"""

    required = [
        DIST_DIR / "xunjian.exe",
        DIST_DIR / ".env",
        DIST_DIR / "_internal" / "web" / "index.html",
        DIST_DIR / "_internal" / "results.sqlite3",
        DIST_DIR / "_internal" / "xunjianagent" / "skills",
        DIST_DIR / "_internal" / "xunjianagent" / "LightGBM" / "models",
        DIST_DIR / "_internal" / "xunjianagent" / "LightGBM" / "data",
        DIST_DIR / "var" / "case-index" / "case_index.sqlite3",
    ]
    if include_company_db:
        required.append(
            DIST_DIR / "data" / "company-info" / "mineru_testset_content.sqlite3",
        )
    missing = [path for path in required if not path.exists()]
    if missing:
        rendered = "\n".join(f"  {path}" for path in missing)
        raise RuntimeError(f"分发目录缺少关键文件：\n{rendered}")

    # 精简版红线：excludes 失效会让 torch 静默回到包里，体积超标且无
    # 运行时报错，这里直接断言挡住。
    leaked = [
        name
        for name in ("torch", "transformers", "sentence_transformers", "sympy")
        if (DIST_DIR / "_internal" / name).exists()
    ]
    if leaked:
        rendered = "、".join(leaked)
        raise RuntimeError(
            f"精简失效：_internal 中出现被排除的包（{rendered}），"
            "请检查 spec 的 excludes 是否被覆盖。",
        )


def _find_tar() -> tuple[str, list[str]]:
    """返回 tar 可执行文件与处理盘符绝对路径所需的前置参数。

    Git 的 GNU tar 会把 ``D:\\path`` 中的盘符当作远程主机名（tar 的
    ``host:path`` 语法）导致 "Cannot connect to D:"，需 ``--force-local``；
    Windows 10+ 自带的 bsdtar（System32）按 Windows 路径处理，优先使用。
    """

    system_tar = (
        Path(os.environ.get("SystemRoot", r"C:\Windows"))
        / "System32"
        / "tar.exe"
    )
    if system_tar.is_file():
        return str(system_tar), []
    tar = shutil.which("tar")
    if tar is None:
        raise SystemExit(
            "找不到 tar（需要 Windows 10+ 自带 tar 或 GNU tar）；"
            "只想出目录请加 --skip-compress",
        )
    return tar, ["--force-local"]


def compress_distribution() -> Path:
    """tar + xz 多线程压缩，输出 tar.xz（xz 压完自动删除中间 .tar）。"""

    xz = shutil.which("xz")
    if xz is None:
        raise SystemExit(
            "找不到 xz（Git for Windows 自带，或安装 XZ Utils）；"
            "只想出目录请加 --skip-compress",
        )
    tar, tar_prefix = _find_tar()
    out_dir = ROOT / "output" / "deployment"
    out_dir.mkdir(parents=True, exist_ok=True)
    archive = out_dir / f"xunjian-windows-slim-{date.today().isoformat()}.tar.xz"
    if archive.exists():
        archive.unlink()
    tar_file = archive.with_suffix("")  # ...tar
    # 中间 .tar 落在被打包目录之外，避免 tar 把输出文件自身打进去。
    run([
        tar, *tar_prefix,
        "-cf", str(tar_file),
        "-C", str(DIST_DIR.parent),
        DIST_DIR.name,
    ])
    # -T0：用满全部核心；成功后 xz 默认删除中间 .tar。
    run([xz, "-T0", "-9", str(tar_file)])
    return archive


def directory_size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(
        item.stat().st_size for item in path.rglob("*") if item.is_file()
    )


def report_sizes(archive: Path | None) -> None:
    parts = [
        ("xunjian.exe", DIST_DIR / "xunjian.exe"),
        ("_internal（程序本体）", DIST_DIR / "_internal"),
        ("var/case-index（RAG 索引）", DIST_DIR / "var" / "case-index"),
        ("data/company-info（公司全文库）", DIST_DIR / "data" / "company-info"),
        (".env 与说明", DIST_DIR / ".env"),
    ]
    print("\n体积构成（解压后）：", flush=True)
    for label, path in parts:
        if path.exists():
            size = directory_size(path)
            print(f"  {label}: {size / 1024**2:.1f} MB", flush=True)
    if archive is not None:
        size_mb = archive.stat().st_size / 1024**2
        verdict = "达标" if size_mb <= SIZE_BUDGET_MB else "超出预算"
        print(
            f"\n分发包：{archive}\n"
            f"  tar.xz 总体积：{size_mb:.1f} MB / 预算 {SIZE_BUDGET_MB} MB"
            f"（{verdict}）",
            flush=True,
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
        help="不复制公司全文库；产物仅用于体积与启动验证",
    )
    parser.add_argument(
        "--skip-compress",
        action="store_true",
        help="不生成 tar.xz，只保留 dist/xunjian-slim 目录",
    )
    parser.add_argument(
        "--force-clean-runtime-data",
        action="store_true",
        help="确认已备份后，允许清理 dist 中的状态库和报告",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_output_is_disposable(force=args.force_clean_runtime_data)
    if not args.skip_frontend_build:
        build_frontend()
    elif not (ROOT / "front" / "dist" / "index.html").is_file():
        raise SystemExit("front/dist 不存在，不能使用 --skip-frontend-build")

    sync_deps()
    clean_outputs()
    run_pyinstaller()
    assemble_distribution(include_company_db=not args.skip_company_db)
    validate_distribution(include_company_db=not args.skip_company_db)
    validate_frozen_runtime()

    archive = None
    if not args.skip_compress:
        archive = compress_distribution()
    report_sizes(archive)

    print("\n精简版打包完成。", flush=True)
    print(f"  分发目录：{DIST_DIR}", flush=True)
    if archive is not None:
        print(f"  分发压缩包：{archive}", flush=True)
    if args.skip_company_db:
        print(
            "  注意：本次未包含公司全文库，正式分发前请重新运行且不要传 "
            "--skip-company-db。",
            flush=True,
        )


if __name__ == "__main__":
    main()
