# 询鉴 Linux 部署镜像（目标平台 linux/amd64）。
#
# 构建（在 ARM/Apple Silicon 设备上须显式指定平台）：
#   docker buildx build --platform linux/amd64 -t xunjian:1.0 .
#
# 运行（模型 API Key 等通过 --env-file 注入，不打入镜像）：
#   docker run -d --name xunjian -p 8000:8000 \
#     --env-file .env xunjian:1.0
#
# 构建上下文需要包含：源码、web/（前端构建产物，由 front/ 执行 pnpm build
# 后复制得到）、results.sqlite3（历史案例库）、var/mineru_testset（公司
# 信息库）。RAG 案例索引 var/case-index 不随仓库分发：镜像内缺失时案例检索
# 自动回退为分类浏览；需要语义检索时在运行时挂载到 /app/var/case-index。

FROM python:3.12-slim

# uv 用于严格按 uv.lock 复现依赖；国内网络拉取 ghcr 镜像受限时，可改为
# COPY 本地 uv 二进制或 pip install uv。
COPY --from=ghcr.io/astral-sh/uv:0.9.5 /uv /uvx /usr/local/bin/

WORKDIR /app

# 依赖层：仅锁文件变化时重建。pyproject 将 torch 指向 CPU 官方源，
# Linux 下同样解析为 CPU 变体。
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --no-dev

# 应用代码
COPY server.py ./
COPY xunjianagent ./xunjianagent
RUN uv sync --frozen --no-dev

# 前端构建产物与只读数据资源
COPY web ./web
COPY results.sqlite3 ./
COPY var/mineru_testset ./var/mineru_testset

# 相对路径均以容器内 /app 为项目根；模型与向量化配置由运行时环境变量提供。
ENV XUNJIAN_API_HOST=0.0.0.0 \
    XUNJIAN_API_PORT=8000 \
    XUNJIAN_API_COMPANY_INFO_DB=var/mineru_testset/mineru_testset_content.sqlite3

EXPOSE 8000

# --no-sync：依赖已在构建期锁定，运行时不触网。
CMD ["uv", "run", "--no-sync", "python", "server.py"]
