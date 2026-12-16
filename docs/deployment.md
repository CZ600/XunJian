# Windows 便携版打包

项目采用 PyInstaller `onedir` 方案：用户双击 `xunjian.exe` 后，后端在控制台窗口中
运行，并自动打开默认浏览器；React 生产构建由同一个 FastAPI 服务托管。因此分发的
是整个 `dist/xunjian/` 目录，不是只复制其中一个 exe。`onefile` 会让约 1.7 GB 的
公司全文库在每次启动时解压，不适合当前数据规模。

本章描述的是**全量便携版**（约 2.5 GB，含本地向量化链）。如需 450MB 以内的
分发压缩包，见文末[「精简直携版」](#精简直携版450mb-分发压缩包)一节。

打包环境需要 Python 3.12、`uv`、Node.js 和 `pnpm`。在项目根目录执行：

```powershell
uv run python build/build_exe.py
```

脚本会严格按锁文件构建前端和 Python 依赖、清理旧产物、运行 PyInstaller，并把
`var/mineru_testset/mineru_testset_content.sqlite3` 复制到分发目录的外置数据区
（`dist/xunjian/data/company-info/mineru_testset_content.sqlite3`）。分发版使用
独立的 `build/.env.example`，其中只有模型地址、Key 和模型名处于启用状态；数据库、
报告与日志路径由 exe 自动管理，不要复制项目根目录的开发版 `.env.example`。

完成后：

1. 将 `dist/xunjian/.env.example` 复制为 `dist/xunjian/.env`；
2. 填写 `XUNJIAN_OPENAI_BASE_URL`、`XUNJIAN_OPENAI_API_KEY` 和
   `XUNJIAN_MODEL_NAME`；
3. 双击 `dist/xunjian/xunjian.exe`，保留控制台窗口即可运行；关闭该窗口会停止服务。

便携版默认监听 8000 端口。如果该端口已被占用，会依次尝试 8001、8002……直到 9000，
并在控制台显示实际地址、自动打开对应页面。若 8000-9000 全部不可用，程序会给出
明确错误后停止。

仅调试 exe、暂不复制公司全文库时，可以执行：

```powershell
uv run python build/build_exe.py --skip-frontend-build --skip-company-db
```

这种精简产物可以验证启动、登录和页面资源，但不能运行依赖公司公告资料的自主研判。
正式分发必须重新执行默认命令。运行产生的状态库、认证库、报告和日志都保存在
`dist/xunjian/data/`，升级程序时应先备份并保留该目录。

如果 `dist/xunjian/` 已经运行并包含 `.env`、状态库或报告，打包脚本会拒绝删除它。
请先备份或改名旧目录；只有确认其中数据可以丢弃时，才使用
`--force-clean-runtime-data`。构建产物不要直接作为唯一的长期数据副本。

## 精简便携版（450MB 分发压缩包）

在全量便携版基础上的精简形态：解压后目录结构与全量版一致（双击 `xunjian.exe`
使用），但分发压缩包控制在 450MB 内（实测约 330MB）。与全量版的差异：

| | 全量便携版 | 精简直携版 |
| --- | --- | --- |
| 分发形态 | 未压缩目录约 2.5 GB | `tar.xz` 约 330 MB（解压后约 2.1 GB） |
| 本地向量化链（torch/transformers 等） | 内嵌（约 470 MB） | 裁掉；查询编码走平台 BGE-M3 远程服务 |
| LightGBM | 整目录（含 79 MB 训练数据） | 仅推理必需的 `code/ + models/ + 两份特征 CSV` |
| RAG 案例索引 | 不随包 | 随包外置 `var/case-index`（约 143 MB） |
| 配置 | 手动复制 `.env.example` 并填 Key | 打包时预填团队凭据，开箱即用 |

构建（在项目根执行，前置条件与全量版相同，另需 `tar`/`xz`，Git for Windows
自带）：

```powershell
uv run python build/build_exe_slim.py
```

产物：`dist/xunjian-slim/`（分发目录）与
`output/deployment/xunjian-windows-slim-<日期>.tar.xz`（分发压缩包）。脚本内置
自检（LightGBM 模型加载 + sqlite-vec 向量索引加载）与体积预算检查（450MB）。

使用者解压（Windows 10 1803+ 自带 `tar`，或 7-Zip/WinRAR）后直接双击
`xunjian.exe`：默认地址 `http://127.0.0.1:8000`，内置账号 `admin`，初始密码
`Xunjian@2026`。模型与向量化凭据已在包内 `.env` 预填；注意 `.env` 含真实
密钥，请勿公开分发压缩包。

裁剪依据与红线（修改前先读）：

- `build/xunjian-slim.spec` 的 `excludes` 裁掉本地向量化链的前提是 `.env`
  预填 `XUNJIAN_EMBEDDING_BASE_URL`——没有该配置时 `rag_cases` 会回退
  import `sentence_transformers`，在精简包内直接 ImportError；
- LightGBM 只带 `data/问询函列表.csv` 与 `data/announcements_events_filled.csv`
  （predict 链实证读取），训练样本表不进包；`sz_disclosure_output` 披露宽表
  仓库中本就不存在，`disc_*` 特征缺失为既有降级行为；
- `sqlite_vec` 为函数内导入，PyInstaller 静态分析收集不到，spec 中已显式
  收集模块与 `vec0.dll`，并由自检 `PACKAGING_SELF_TEST_CASE_INDEX_OK`
  守护；漏收时 frozen 下 RAG 检索会直接失败。
