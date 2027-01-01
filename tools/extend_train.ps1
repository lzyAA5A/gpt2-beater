# 第二轮续训（备用方案）：从 out\ckpt.pt 接上，用更低的峰值学习率重启余弦，
# 吃进新分片的数据。只在第一轮结果不够好（val loss > 3.33）时启动。
# 用法: powershell -File tools\extend_train.ps1 -MaxIters 128000 -Lr 5e-4 -MinLr 5e-5
param(
    [int]$MaxIters = 128000,
    [string]$Lr = '5e-4',
    [string]$MinLr = '5e-5'
)
$ErrorActionPreference = 'Continue'
$root = 'F:\1231\gpt2-beater'
Set-Location $root
$log  = Join-Path $root 'data\train2.log'
$wlog = Join-Path $root 'data\watch2.log'
$ckpt = Join-Path $root 'out\ckpt.pt'
if (-not (Test-Path $ckpt)) { Write-Error "no $ckpt - first run must finish first"; exit 1 }

# warmup-iters 设成"当前 iter 之后一点点"，get_lr 会立刻给到新的峰值 lr，
# 然后从那里开始新的余弦。
$trainArgs = @(
    '-u', 'train\train.py',
    '--out', 'out',
    '--train-glob', 'F:\1231\gpt2-beater\data\tok\train_*.bin',
    '--val-glob', 'F:\1231\gpt2-beater\data\tok\val_*.bin',
    '--seq-len', '1024',
    '--micro-batch', '4',
    '--grad-accum', '8',
    '--max-iters', "$MaxIters",
    '--warmup-iters', '64600',
    '--lr', $Lr,
    '--min-lr', $MinLr,
    '--weight-decay', '0.1',
    '--beta2', '0.95',
    '--grad-clip', '1.0',
    '--log-every', '20',
    '--eval-every', '250',
    '--eval-batches', '8',
    '--loss-chunk', '2048',
    '--init-from', $ckpt
)

$round = 0
while ($true) {
    $round++
    "[$(Get-Date -Format 'MM-dd HH:mm:ss')] ext round $round start" | Out-File -Append -Encoding utf8 $wlog
    $p = Start-Process -FilePath 'python' -ArgumentList $trainArgs -WorkingDirectory $root `
        -RedirectStandardOutput $log -RedirectStandardError (Join-Path $root 'data\train2.err') `
        -NoNewWindow -PassThru
    $p.WaitForExit()
    $finished = (Select-String -Path $log -SimpleMatch '[train] done' -Quiet -ErrorAction SilentlyContinue)
    "[$(Get-Date -Format 'MM-dd HH:mm:ss')] ext round $round exit $($p.ExitCode) finished=$finished" | Out-File -Append -Encoding utf8 $wlog
    if ($finished) { break }
    Start-Sleep -Seconds 5
}
"[$(Get-Date -Format 'MM-dd HH:mm:ss')] EXT WATCHDOG DONE" | Out-File -Append -Encoding utf8 $wlog
