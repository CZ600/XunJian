# -*- mode: python ; coding: utf-8 -*-
"""询鉴精简版 PyInstaller 打包配置（onedir 模式，目标 tar.xz ≤ 450MB）。

与 ``build/xunjian.spec``（全量便携版）的差异：

1. ``excludes`` 裁掉本地向量化链（torch / transformers / sympy 等，
   合计约 470MB）：生产查询编码走远程向量化服务，``.env``
   预填 ``XUNJIAN_EMBEDDING_*`` 后 ``rag_cases.resolve_query_encoder``
   不会 import 本地 ``sentence_transformers``；
2. LightGBM 只内嵌推理必需文件：``code/`` + ``models/`` +
   ``data/问询函列表.csv`` + ``data/announcements_events_filled.csv``。
   训练样本表（train_samples_*.csv，55MB）与训练产物（results/）不进
   包——predict 链实证只读上述两份 CSV（见 build/build_exe_slim.py
   头部注释）；
3. RAG 索引与公司全文库不内嵌本 spec，由 ``build/build_exe_slim.py``
   外置到 exe 同级（``var/case-index``、``data/company-info``），
   ``ApiSettings`` 默认相对路径在 frozen 下正好解析到该布局。
"""

from PyInstaller.utils.hooks import (
    collect_submodules,
    collect_data_files,
    collect_dynamic_libs,
)

import glob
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
    _p("xunjianagent/risk_hypothesis/data"),
    "xunjianagent/risk_hypothesis/data",
)]                                                 # 风险清单、行业映射与风险先验
datas += [(_p("xunjianagent/skills"), "xunjianagent/skills")]   # 含中文子目录 SKILL.md
datas += [(_p("results.sqlite3"), ".")]            # 只读历史案例库（根目录）

# LightGBM 推理必需文件（精简清单，替代全量版的整目录内嵌）。
for code_file in sorted(glob.glob(_p("xunjianagent/LightGBM/code/*.py"))):
    datas.append((code_file, "xunjianagent/LightGBM/code"))
for model_file in sorted(glob.glob(_p("xunjianagent/LightGBM/models/*"))):
    datas.append((model_file, "xunjianagent/LightGBM/models"))
# predict 链实证读取的两份特征数据（问询历史 + 公告事件）。
for data_name in ("问询函列表.csv", "announcements_events_filled.csv"):
    datas.append((
        os.path.join(_p("xunjianagent/LightGBM/data"), data_name),
        "xunjianagent/LightGBM/data",
    ))

# ----------------------------------------------------------------------------
# 动态链接库
# ----------------------------------------------------------------------------
binaries = []
binaries += collect_dynamic_libs("lightgbm")
binaries += collect_dynamic_libs("tree_sitter")
binaries += collect_dynamic_libs("tree_sitter_bash")
# sqlite-vec 的 vec0 扩展（vec0.dll）经 conn.load_extension 运行时加载，
# 静态分析发现不了；不带它，frozen 下打开 RAG 向量索引即失败。
binaries += collect_dynamic_libs("sqlite_vec")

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
# sqlite_vec 在 rag_cases.py 中函数内导入，实测未被静态分析收集，
# 显式声明（模块本体 + vec0.dll，见上方 binaries）。
hiddenimports += ["sqlite_vec"]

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
    # 本地向量化链：查询编码走远程向量化服务，以下包不会被
    # import；不排除的话仅 torch 一项就占约 370MB。
    "torch",
    "sentence_transformers",
    "transformers",
    "tokenizers",
    "safetensors",
    "sympy",
    "hf_xet",
    "tensorboard",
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
# exe 文件名保持 xunjian（分发体验不变），但 COLLECT 目录名用
# xunjian-slim——与全量版 dist/xunjian 隔离，避免相互覆盖污染。
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="xunjian",
    console=True,
    icon=None,
)
coll = COLLECT(exe, a.binaries, a.datas, name="xunjian-slim")
