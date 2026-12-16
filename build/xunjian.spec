# -*- mode: python ; coding: utf-8 -*-
"""询鉴 PyInstaller 打包配置（onedir 模式）。

产物为 ``dist/xunjian/`` 目录，入口 ``dist/xunjian/xunjian.exe``。
打包脚本会在 PyInstaller 完成后把大体积 MinerU 公司全文库放到 exe 外部，
并复制 ``.env.example``。实际模型密钥继续由使用者在外置 ``.env`` 中配置。
"""

from PyInstaller.utils.hooks import (
    collect_submodules,
    collect_data_files,
    collect_dynamic_libs,
)

# PyInstaller 解析 spec 内相对路径的基准为 spec 文件所在目录（build/），
# 故显式锚定到项目根，确保与从项目根执行 pyinstaller 时行为一致。
import os

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))


def _p(rel: str) -> str:
    """把相对项目根的路径转为 spec 内可用的绝对路径字符串。"""

    return os.path.join(ROOT, rel.replace("/", os.sep))


# ----------------------------------------------------------------------------
# 数据文件（只读资源，随包内嵌）
# ----------------------------------------------------------------------------
datas = []
# 第三方库自带资源
datas += collect_data_files("agentscope")          # _models/*.yaml、alembic 迁移、内置脚本
datas += collect_data_files("lightgbm")            # LightGBM 运行时数据

# 项目自带只读资源（路径需与 frozen 后 __file__ 定位自洽）
datas += [(_p("front/dist"), "web")]               # 前端 SPA 静态资源
datas += [(
    _p("xunjianagent/LightGBM"),
    "xunjianagent/LightGBM",
)]                                                 # code/*.py(importlib 动态加载) + models + data
datas += [(
    _p("xunjianagent/risk_hypothesis/data"),
    "xunjianagent/risk_hypothesis/data",
)]                                                 # 风险清单、行业映射与风险先验
datas += [(_p("xunjianagent/skills"), "xunjianagent/skills")]   # 含中文子目录 SKILL.md
datas += [(_p("results.sqlite3"), ".")]            # 只读历史案例库（根目录）

# ----------------------------------------------------------------------------
# 动态链接库
# ----------------------------------------------------------------------------
binaries = []
binaries += collect_dynamic_libs("lightgbm")
binaries += collect_dynamic_libs("tree_sitter")
binaries += collect_dynamic_libs("tree_sitter_bash")

# ----------------------------------------------------------------------------
# 隐式导入（PyInstaller 静态分析抓不到的模块）
# ----------------------------------------------------------------------------
hiddenimports = []
# LightGBM 只在项目的预测适配器中动态导入；仅收集 DLL/数据会让 frozen
# 环境得到一个没有 Booster 的空命名空间包，必须显式收集 Python 子模块。
hiddenimports += collect_submodules("lightgbm")
# agentscope 子树通过 tool._adapters 模块级 import 强制拉入 mcp / tree_sitter，
# 且有插件式子模块，整体收集最稳妥。
hiddenimports += collect_submodules("agentscope")
hiddenimports += collect_submodules("mcp")
hiddenimports += collect_submodules("opentelemetry")
# uvicorn 字符串导入的协议/循环/日志/生命周期实现
hiddenimports += [
    "xunjianagent.api.app",
    "xunjianagent.api.routes",
    "xunjianagent.api.routes.auth",
    "xunjianagent.api.routes.conversations",
    "xunjianagent.api.routes.health",
    "xunjianagent.api.routes.tasks",
    "xunjianagent.api.routes.events",
    "xunjianagent.api.routes.reports",
    "xunjianagent.api.routes.evolution",
]
hiddenimports += [
    "uvicorn.logging",
    "uvicorn.loops",
    "uvicorn.loops.auto",
    "uvicorn.protocols",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan",
    "uvicorn.lifespan.on",
]
# 含 .pyd 扩展的二进制依赖
hiddenimports += ["tree_sitter", "tree_sitter_bash", "sklearn.metrics"]

# ----------------------------------------------------------------------------
# 排除（运行时不需要，瘦身）
# ----------------------------------------------------------------------------
excludes = [
    "pytest",
    "_pytest",
    "mypy",
    "IPython",
    "notebook",
    "matplotlib",
    "jupyter",
    "jupyterlab",
    # 运行时不调用 Word COM（仅离线构建索引脚本需要），排除以瘦身
    "win32com",
    "pythoncom",
    "pywin32",
    "pywin",
]

a = Analysis(
    [_p("server.py")],
    pathex=[ROOT],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)
pyz = PYZ(a.pure)

# onedir 模式：启动快、结构清晰、便于排错。
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="xunjian",
    console=True,
    icon=None,
)
coll = COLLECT(exe, a.binaries, a.datas, name="xunjian")
