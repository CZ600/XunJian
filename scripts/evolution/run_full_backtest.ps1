# run_full_backtest.ps1 —— 多路并行全量回测驱动（key 池模式，PowerShell 版）。
#
# 对应 .scratch/full-backtest-parallel/spec.md，与 run_full_backtest.sh 功能
# 一致。API key 全部在 .env 中配置：主 key XUNJIAN_OPENAI_API_KEY + 编号
# 附加 key XUNJIAN_OPENAI_API_KEY_2、_3…（同一 URL 渠道，编号可不连续，
# 上限 _32）。运行前增删 key = 编辑 .env 后启动/重启本命令。
#
# 每路进程挂同一个 key 池：调用时按负载均衡选 key（窗口用量占比 + 在途
# 请求数，可配每 key 权重 XUNJIAN_OPENAI_API_KEY_WEIGHT{,_2..}，额度大的
# key 多分担）；429 的 key 惩罚默认 60 秒并立即换 key 重试；每 key 额度
# （KEY_RPM/KEY_TPM，默认 60/1500000，可环境变量覆盖）由总路数均分为每路
# 基准限额，单 key 跨进程总量不超额度。
#
# 用法（仓库根目录 PowerShell）：
#   powershell -ExecutionPolicy Bypass -File scripts/evolution/run_full_backtest.ps1 `
#     -Selection var/full-selection.json -BatchDir logs/full-backtest/batch-001
#   # 可选 -Lanes 显式总路数（默认 key 数 × 2）；-Limit 试跑前 N 家
#   # （0 只演练编排不跑样本）；-ExtraArgs 透传其余 run_backtest 参数，
#   # 多值用逗号语法（如 -ExtraArgs --limit,4 --ingest）：
#   ... -Lanes 6 -Limit 4
#
# 进度查询（另开终端，随时可看）：
#   uv run python -m scripts.evolution.run_backtest --progress logs/full-backtest/batch-001
#
# 中断恢复：直接重跑本命令即可——已完成的子 run 会跳过，不重复耗 token。

param(
    [Parameter(Mandatory = $true)][string]$Selection,
    [Parameter(Mandatory = $true)][string]$BatchDir,
    [int]$Lanes = 0,
    # -1（默认）不传 --limit（全量）；0 只演练编排；>0 只跑前 N 家。
    [int]$Limit = -1,
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$ExtraArgs
)

$ErrorActionPreference = 'Stop'

# 锚定仓库根（脚本位于 scripts/evolution/ 下）。
Set-Location (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))

if (-not (Test-Path .env)) {
    throw "错误: 找不到 .env（模型端点与 API key 配置）"
}
if (-not (Test-Path $Selection)) {
    throw "错误: 找不到选样清单 $Selection（先跑 build_full_selection）"
}

# ---- 从 .env 读取 key（主 key + 编号附加 key，与 RuntimeConfig 同规则）----
$envText = Get-Content .env -Raw -Encoding UTF8

function Get-EnvValue([string]$Name) {
    $matched = [regex]::Match($envText, "(?m)^$([regex]::Escape($Name))=(.*)$")
    if ($matched.Success) { $matched.Groups[1].Value.Trim() } else { "" }
}

$keys = @()
$mainKey = Get-EnvValue 'XUNJIAN_OPENAI_API_KEY'
if ($mainKey) { $keys += $mainKey }
for ($index = 2; $index -le 32; $index++) {
    $value = Get-EnvValue "XUNJIAN_OPENAI_API_KEY_$index"
    if ($value) { $keys += $value }
}
if ($keys.Count -eq 0) {
    throw "错误: .env 中没有任何 API key（主 key XUNJIAN_OPENAI_API_KEY）"
}
$KeyCount = $keys.Count

# 总路数默认 = key 数 × 2；加 key 后想让池吃满新额度可显式传 -Lanes。
if ($Lanes -le 0) { $Lanes = $KeyCount * 2 }

# 每 key 服务商额度（可用环境变量覆盖），由共享池的路数均分为每路基准
# 限额（每 key 权重仅在 Python 侧按 key 放大生效）。
$KeyRpm = if ($env:KEY_RPM) { [int]$env:KEY_RPM } else { 60 }
$KeyTpm = if ($env:KEY_TPM) { [int]$env:KEY_TPM } else { 1500000 }
$LaneRpm = [math]::Floor($KeyRpm / $Lanes)
$LaneTpm = [math]::Floor($KeyTpm / $Lanes)

New-Item -ItemType Directory -Force -Path (Join-Path $BatchDir 'logs') | Out-Null

# ---- 批级 manifest（只记 key 指纹，绝不落明文 key）----
$sha256 = [System.Security.Cryptography.SHA256]::Create()
$fingerprints = foreach ($key in $keys) {
    $hash = $sha256.ComputeHash([System.Text.Encoding]::UTF8.GetBytes($key))
    -join ($hash | Select-Object -First 4 | ForEach-Object { $_.ToString('x2') })
}
$manifest = [ordered]@{
    created_at       = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
    keys_initial     = $KeyCount
    total_lanes      = $Lanes
    rate_limit_per_lane = [ordered]@{ rpm = $LaneRpm; tpm = $LaneTpm }
    deferral_seconds = if ($env:XUNJIAN_MODEL_429_DEFERRAL_SECONDS) { $env:XUNJIAN_MODEL_429_DEFERRAL_SECONDS } else { 60 }
    selection        = $Selection
    key_fingerprints = @(for ($i = 0; $i -lt $keys.Count; $i++) {
        [ordered]@{ key_index = $i; fingerprint = $fingerprints[$i] }
    })
}
$manifest | ConvertTo-Json -Depth 5 | Set-Content -Encoding UTF8 (Join-Path $BatchDir '_manifest.json')

Write-Host "[驱动] .env 中 $KeyCount 个 key × 池化 $Lanes 路分片，批目录 $BatchDir"
Write-Host "[驱动] 每路每 key 基准限流：RPM $LaneRpm / TPM $LaneTpm（权重按 key 放大）；负载均衡选 key，429 惩罚 60 秒并换 key"
Write-Host "[驱动] 增删 key：编辑 .env 的编号附加 key（_2、_3…）后重跑本命令即生效"

# ---- 启动分片进程（继承当前会话环境：池化配置对每路相同，统一注入）----
$env:XUNJIAN_MODEL_KEY_RPM = "$KeyRpm"
$env:XUNJIAN_MODEL_KEY_TPM = "$KeyTpm"
$env:XUNJIAN_MODEL_KEY_LANES = "$Lanes"

$processes = @()
for ($i = 0; $i -lt $Lanes; $i++) {
    $arguments = @(
        'run', '--env-file', '.env', 'python', '-m',
        'scripts.evolution.run_backtest',
        '--selection', $Selection,
        '--batch-dir', $BatchDir,
        '--shard', "$i/$Lanes"
    )
    if ($Limit -ge 0) { $arguments += @('--limit', "$Limit") }
    if ($ExtraArgs) { $arguments += @($ExtraArgs) }
    $outLog = Join-Path $BatchDir "logs/shard-$i.log"
    $errLog = Join-Path $BatchDir "logs/shard-$i.err.log"
    $proc = Start-Process -FilePath 'uv' -ArgumentList $arguments `
        -RedirectStandardOutput $outLog -RedirectStandardError $errLog `
        -PassThru -WindowStyle Hidden
    $processes += $proc
    Write-Host "[驱动] shard $i/$Lanes (pid $($proc.Id), 日志 logs/shard-$i.log)"
}

$processes | Wait-Process
Write-Host "[驱动] 全部分片进程已结束"
Write-Host "[驱动] 查看总进度: uv run python -m scripts.evolution.run_backtest --progress $BatchDir"
