# Short low-lr anneal on fineweb-only shards (000..005), resuming from out\ckpt.pt.
# Use it when the wiki-mixed round-2 model regressed on the fineweb held-out set:
# a few thousand low-lr steps usually recover the in-domain loss without throwing
# away the wikipedia adaptation.
# Usage: powershell -File tools\anneal.ps1 -MaxIters 92000 -Lr 1.5e-4 -MinLr 1.5e-5
param(
    [int]$MaxIters = 92000,
    [string]$Lr = '1.5e-4',
    [string]$MinLr = '1.5e-5',
    [string]$InitFrom = 'F:\1231\gpt2-beater\out\ckpt.pt',
    [string]$TrainGlob = 'F:\1231\gpt2-beater\data\tok\train_00*.bin',
    [string]$OutDir = 'F:\1231\gpt2-beater\out'
)
$ErrorActionPreference = 'Continue'
$root = 'F:\1231\gpt2-beater'
Set-Location $root
$log  = Join-Path $root 'data\train3.log'
$wlog = Join-Path $root 'data\watch3.log'
if (-not (Test-Path $InitFrom)) { Write-Error "no $InitFrom"; exit 1 }
$iter = [int](python -c "import torch;print(torch.load(r'$InitFrom',map_location='cpu',weights_only=False).get('iter_num',0))")
$warm = $iter + 400
$trainArgs = @(
    '-u', 'train\train.py',
    '--out', $OutDir,
    '--train-glob', $TrainGlob,
    '--val-glob', 'F:\1231\gpt2-beater\data\tok\val_*.bin',
    '--seq-len', '1024',
    '--micro-batch', '4',
    '--grad-accum', '8',
    '--max-iters', "$MaxIters",
    '--warmup-iters', "$warm",
    '--lr', $Lr,
    '--min-lr', $MinLr,
    '--weight-decay', '0.1',
    '--beta2', '0.95',
    '--grad-clip', '1.0',
    '--log-every', '20',
    '--eval-every', '250',
    '--eval-batches', '8',
    '--loss-chunk', '2048',
    '--init-from', $InitFrom
)
$round = 0
while ($true) {
    $round++
    "[$(Get-Date -Format 'MM-dd HH:mm:ss')] r3 round $round start (from iter $iter, lr $Lr)" | Out-File -Append -Encoding utf8 $wlog
    $p = Start-Process -FilePath 'python' -ArgumentList $trainArgs -WorkingDirectory $root `
        -RedirectStandardOutput $log -RedirectStandardError (Join-Path $root 'data\train3.err') `
        -NoNewWindow -PassThru
    $p.WaitForExit()
    $finished = (Select-String -Path $log -SimpleMatch '[train] done' -Quiet -ErrorAction SilentlyContinue)
    "[$(Get-Date -Format 'MM-dd HH:mm:ss')] r3 round $round exit $($p.ExitCode) finished=$finished" | Out-File -Append -Encoding utf8 $wlog
    if ($finished) { break }
    Start-Sleep -Seconds 5
}
"[$(Get-Date -Format 'MM-dd HH:mm:ss')] R3 WATCHDOG DONE" | Out-File -Append -Encoding utf8 $wlog
