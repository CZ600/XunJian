#!/usr/bin/env bash
# run_full_backtest.sh —— 多路并行全量回测驱动（key 池模式）。
#
# 对应 .scratch/full-backtest-parallel/spec.md。API key 全部在 .env 中
# 配置：主 key XUNJIAN_OPENAI_API_KEY + 编号附加 key
# XUNJIAN_OPENAI_API_KEY_2、_3…（同一 URL 渠道，编号可不连续，上限 _32）。
# 运行前增删 key = 编辑 .env 后启动/重启本命令。
#
# 每路进程挂同一个 key 池：
# - 负载均衡：每次调用从池中选「窗口用量占比 + 在途请求数」负载最低的
#   可用 key（可配每 key 权重 XUNJIAN_OPENAI_API_KEY_WEIGHT{,_2..}，
#   额度大的 key 多分担）；
# - 429：命中的 key 被惩罚默认 60 秒（XUNJIAN_MODEL_429_DEFERRAL_SECONDS），
#   进程立即换池内其他 key 重试；全部 key 不可用时等到最早解禁；
# - 每 key 额度（KEY_RPM/KEY_TPM，默认 60/1500000，可环境覆盖）由共享池
#   的路数均分为每路基准限额（权重仅在 Python 侧按 key 放大），单 key
#   跨进程总量不超额度；
# - 增减 key 或并行路数：改 .env / 改路数参数后重跑本命令，断点续跑
#   零浪费（已完成的子 run 直接跳过）。
#
# 用法（仓库根目录、Git Bash 下执行）：
#   bash scripts/evolution/run_full_backtest.sh \
#     var/full-selection.json logs/full-backtest/batch-001
#   # 可选第 3 参数总路数（默认 key 数 × 2），其余参数透传 run_backtest：
#   bash scripts/evolution/run_full_backtest.sh sel dir 6 --limit 4
#
# 进度查询（另开终端，随时可看）：
#   uv run python -m scripts.evolution.run_backtest --progress logs/full-backtest/batch-001
#
# 中断恢复：直接重跑本命令即可——已完成的子 run 会跳过，不重复耗 token。

set -u

SELECTION=${1:?用法: run_full_backtest.sh <selection.json> <批目录> [总路数] [run_backtest其余参数...]}
BATCH_DIR=${2:?缺少批目录参数}
# 第 3 参数仅在不以 - 开头时视为总路数，否则视为透传参数的开头。
if [ $# -ge 3 ] && [ "${3#-}" != "$3" ]; then
    LANES_TOTAL=""
    shift 2
else
    LANES_TOTAL=${3:-}
    shift 2
    if [ $# -gt 0 ] && [ -n "$LANES_TOTAL" ]; then shift; fi
fi

cd "$(dirname "$0")/../.." || exit 1  # 锚定仓库根

if [ ! -f .env ]; then
    echo "错误: 找不到 .env（模型端点与 API key 配置）" >&2
    exit 1
fi
if [ ! -f "$SELECTION" ]; then
    echo "错误: 找不到选样清单 $SELECTION（先跑 build_full_selection）" >&2
    exit 1
fi

# 从 .env 统计 key（主 key + 编号附加 key，与 RuntimeConfig 同规则）。
# Windows 下 Python stdout 文本模式会把换行写成 CRLF，统一去掉非数字字符。
N_KEYS=$(python - <<'PY' | tr -d '\r\n[:space:]'
import re
from pathlib import Path

text = Path(".env").read_text(encoding="utf-8-sig")

def get(name: str) -> str:
    m = re.search(rf"^{name}=(.*)$", text, re.M)
    return m.group(1).strip() if m else ""

count = 1 if get("XUNJIAN_OPENAI_API_KEY") else 0
count += sum(1 for i in range(2, 33) if get(f"XUNJIAN_OPENAI_API_KEY_{i}"))
print(count)
PY
)
if [ "${N_KEYS:-0}" -eq 0 ]; then
    echo "错误: .env 中没有任何 API key（主 key XUNJIAN_OPENAI_API_KEY）" >&2
    exit 1
fi
# 总路数默认 = key 数 × 2；加 key 后想让池吃满新额度可显式传更大路数。
if [ -z "$LANES_TOTAL" ]; then
    LANES_TOTAL=$((N_KEYS * 2))
fi

# 每 key 服务商额度（可用环境变量覆盖），由共享池的路数均分为每路基准
# 限额（每 key 权重仅在 Python 侧按 key 放大生效）。
KEY_RPM=${KEY_RPM:-60}
KEY_TPM=${KEY_TPM:-1500000}
LANE_RPM=$((KEY_RPM / LANES_TOTAL))
LANE_TPM=$((KEY_TPM / LANES_TOTAL))

mkdir -p "$BATCH_DIR/logs"

# 批级 manifest：单点写一次（各分片进程不写此文件）。只记 key 的 SHA-256
# 前 8 位指纹用于排查，绝不落明文 key。
{
    printf '{\n'
    printf '  "created_at": "%s",\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    printf '  "keys_initial": %s,\n' "$N_KEYS"
    printf '  "total_lanes": %s,\n' "$LANES_TOTAL"
    printf '  "rate_limit_per_lane": {"rpm": %s, "tpm": %s},\n' "$LANE_RPM" "$LANE_TPM"
    printf '  "deferral_seconds": %s,\n' "${XUNJIAN_MODEL_429_DEFERRAL_SECONDS:-60}"
    printf '  "selection": "%s",\n' "$SELECTION"
    printf '  "key_fingerprints": [\n'
    python - <<'PY'
import hashlib
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(newline="\n")

text = Path(".env").read_text(encoding="utf-8-sig")

def get(name: str) -> str:
    m = re.search(rf"^{name}=(.*)$", text, re.M)
    return m.group(1).strip() if m else ""

keys = []
if get("XUNJIAN_OPENAI_API_KEY"):
    keys.append(get("XUNJIAN_OPENAI_API_KEY"))
keys += [get(f"XUNJIAN_OPENAI_API_KEY_{i}") for i in range(2, 33)
         if get(f"XUNJIAN_OPENAI_API_KEY_{i}")]
for idx, key in enumerate(keys):
    fp = hashlib.sha256(key.encode("utf-8")).hexdigest()[:8]
    sep = "," if idx < len(keys) - 1 else ""
    print(f'    {{"key_index": {idx}, "fingerprint": "{fp}"}}{sep}')
PY
    printf '  ]\n}\n'
} > "$BATCH_DIR/_manifest.json"

echo "[驱动] .env 中 $N_KEYS 个 key × 池化 $LANES_TOTAL 路分片，批目录 $BATCH_DIR"
echo "[驱动] 每路每 key 基准限流：RPM $LANE_RPM / TPM $LANE_TPM（权重按 key 放大）；负载均衡选 key，429 惩罚 ${XUNJIAN_MODEL_429_DEFERRAL_SECONDS:-60} 秒并换 key"
echo "[驱动] 增删 key：编辑 .env 的编号附加 key（_2、_3…）后重跑本命令即生效"
for ((i = 0; i < LANES_TOTAL; i++)); do
    XUNJIAN_MODEL_KEY_RPM="$KEY_RPM" \
    XUNJIAN_MODEL_KEY_TPM="$KEY_TPM" \
    XUNJIAN_MODEL_KEY_LANES="$LANES_TOTAL" \
        uv run --env-file .env python -m scripts.evolution.run_backtest \
        --selection "$SELECTION" \
        --batch-dir "$BATCH_DIR" \
        --shard "$i/$LANES_TOTAL" \
        "$@" \
        > "$BATCH_DIR/logs/shard-$i.log" 2>&1 &
    echo "[驱动] shard $i/$LANES_TOTAL (pid $!, 日志 logs/shard-$i.log)"
done

wait
echo "[驱动] 全部分片进程已结束"
echo "[驱动] 查看总进度: uv run python -m scripts.evolution.run_backtest --progress $BATCH_DIR"
