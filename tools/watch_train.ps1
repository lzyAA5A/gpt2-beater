# Watchdog: keep train.py alive until it prints "[train] done".
# Restarts from out\ckpt.pt (which carries iter_num / optimizer / best_val) so the
# cosine schedule and optimizer state continue where they left off.
$ErrorActionPreference = 'Continue'
$root = 'F:\1231\gpt2-beater'
Set-Location $root
$log = Join-Path $root 'data\train.log'
$wlog = Join-Path $root 'data\watch.log'
$ckpt = Join-Path $root 'out\ckpt.pt'

$trainArgs = @(
    '-u', 'train\train.py',
    '--out', 'out',
    '--train-glob', 'F:\1231\gpt2-beater\data\tok\train_*.bin',
    '--val-glob', 'F:\1231\gpt2-beater\data\tok\val_*.bin',
    '--seq-len', '1024',
    '--micro-batch', '4',
    '--grad-accum', '8',
    '--max-iters', '64000',
    '--warmup-iters', '500',
    '--lr', '1.5e-3',
    '--min-lr', '1.5e-4',
    '--weight-decay', '0.1',
    '--beta2', '0.95',
    '--grad-clip', '1.0',
    '--log-every', '20',
    '--eval-every', '250',
    '--eval-batches', '8',
    '--loss-chunk', '2048'
)

$round = 0
while ($true) {
    $round++
    $args2 = $trainArgs
    if (Test-Path $ckpt) { $args2 += @('--init-from', $ckpt) }
    "[$(Get-Date -Format 'MM-dd HH:mm:ss')] round $round start (resume=$(Test-Path $ckpt))" | Out-File -Append -Encoding utf8 $wlog
    $p = Start-Process -FilePath 'python' -ArgumentList $args2 -WorkingDirectory $root `
        -RedirectStandardOutput $log -RedirectStandardError (Join-Path $root 'data\train.err') `
        -NoNewWindow -PassThru
    $p.WaitForExit()
    $finished = (Select-String -Path $log -SimpleMatch '[train] done' -Quiet -ErrorAction SilentlyContinue)
    "[$(Get-Date -Format 'MM-dd HH:mm:ss')] round $round exit code $($p.ExitCode) finished=$finished" | Out-File -Append -Encoding utf8 $wlog
    if ($finished) { break }
    Start-Sleep -Seconds 5
}
"[$(Get-Date -Format 'MM-dd HH:mm:ss')] WATCHDOG DONE" | Out-File -Append -Encoding utf8 $wlog
