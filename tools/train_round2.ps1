# Round-2 continued-pretraining watchdog: resume from out\ckpt.pt on data\tok2
# (fineweb 004/005 + wikipedia mix), restart a cosine at peak lr 5e-4 -> 5e-5.
# Usage: powershell -File tools\train_round2.ps1 -MaxIters 88000
param(
    [int]$MaxIters = 88000,
    [string]$Lr = '5e-4',
    [string]$MinLr = '5e-5',
    [string]$TrainGlob = 'F:\1231\gpt2-beater\data\tok2\*.bin'
)
$ErrorActionPreference = 'Continue'
$root = 'F:\1231\gpt2-beater'
Set-Location $root
$log  = Join-Path $root 'data\train2.log'
$wlog = Join-Path $root 'data\watch2.log'
$ckpt = Join-Path $root 'out\ckpt.pt'
if (-not (Test-Path $ckpt)) { Write-Error "no $ckpt"; exit 1 }

$trainArgs = @(
    '-u', 'train\train.py',
    '--out', 'out',
    '--train-glob', $TrainGlob,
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
    "[$(Get-Date -Format 'MM-dd HH:mm:ss')] r2 round $round start" | Out-File -Append -Encoding utf8 $wlog
    $p = Start-Process -FilePath 'python' -ArgumentList $trainArgs -WorkingDirectory $root `
        -RedirectStandardOutput $log -RedirectStandardError (Join-Path $root 'data\train2.err') `
        -NoNewWindow -PassThru
    $p.WaitForExit()
    $finished = (Select-String -Path $log -SimpleMatch '[train] done' -Quiet -ErrorAction SilentlyContinue)
    "[$(Get-Date -Format 'MM-dd HH:mm:ss')] r2 round $round exit $($p.ExitCode) finished=$finished" | Out-File -Append -Encoding utf8 $wlog
    if ($finished) { break }
    Start-Sleep -Seconds 5
}
"[$(Get-Date -Format 'MM-dd HH:mm:ss')] R2 WATCHDOG DONE" | Out-File -Append -Encoding utf8 $wlog
