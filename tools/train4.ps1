# Round-4: targeted continuation training (fix the three losses from the
# independent eval: natural-format wikitext BPB, LAMBADA/novel domain, thin
# fineweb margin).  Corpus = data\tok4 (see tools\make_tok4.py).
# Resumes from the eval champion out\model_final.pt (iter 94000).
# Usage: powershell -File tools\train4.ps1 -Iters 33000 -Lr 1.5e-4 -MinLr 1.5e-5
param(
    [int]$Iters = 33000,
    [string]$Lr = '1.5e-4',
    [string]$MinLr = '1.5e-5',
    [string]$InitFrom = 'F:\1231\gpt2-beater\out\model_final.pt',
    [string]$TrainGlob = 'F:\1231\gpt2-beater\data\tok4\*.bin',
    [string]$OutDir = 'F:\1231\gpt2-beater\out4'
)
$ErrorActionPreference = 'Continue'
$root = 'F:\1231\gpt2-beater'
Set-Location $root
$log  = Join-Path $root 'data\train4.log'
$err  = Join-Path $root 'data\train4.err'
$wlog = Join-Path $root 'data\watch4.log'
if (-not (Test-Path $InitFrom)) { Write-Error "no $InitFrom"; exit 1 }
$iter = [int](python -c "import torch;print(torch.load(r'$InitFrom',map_location='cpu',weights_only=False).get('iter_num',0))")
$maxIters = $iter + $Iters
$warm = $iter + 400
$trainArgs = @(
    '-u', 'train\train.py',
    '--out', $OutDir,
    '--train-glob', $TrainGlob,
    '--val-glob', 'F:\1231\gpt2-beater\data\tok\val_*.bin',
    '--seq-len', '1024',
    '--micro-batch', '4',
    '--grad-accum', '8',
    '--max-iters', "$maxIters",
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
    "[$(Get-Date -Format 'MM-dd HH:mm:ss')] r4 round $round start (from iter $iter, target $maxIters, lr $Lr)" | Out-File -Append -Encoding utf8 $wlog
    $p = Start-Process -FilePath 'python' -ArgumentList $trainArgs -WorkingDirectory $root `
        -RedirectStandardOutput $log -RedirectStandardError $err -NoNewWindow -PassThru
    $p.WaitForExit()
    $finished = (Select-String -Path $log -SimpleMatch '[train] done' -Quiet -ErrorAction SilentlyContinue)
    "[$(Get-Date -Format 'MM-dd HH:mm:ss')] r4 round $round exit $($p.ExitCode) finished=$finished" | Out-File -Append -Encoding utf8 $wlog
    if ($finished) { break }
    Start-Sleep -Seconds 5
}
"[$(Get-Date -Format 'MM-dd HH:mm:ss')] R4 WATCHDOG DONE" | Out-File -Append -Encoding utf8 $wlog
