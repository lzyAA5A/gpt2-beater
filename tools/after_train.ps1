# 训练结束后自动跑完交付物：双数据集 BPB 对比 + 样例生成。
# 轮询 train.log 等 '[train] done' 出现（最多等 40 小时）。
$ErrorActionPreference = 'Continue'
$B   = 'F:\1231\gpt2-beater'
$log = "$B\data\after_train.log"
function W($m) { "[$(Get-Date -Format 'MM-dd HH:mm:ss')] $m" | Out-File -Append -Encoding utf8 $log }

W 'watcher start'
$deadline = (Get-Date).AddHours(40)
while ((Get-Date) -lt $deadline) {
    $hit = Select-String -Path "$B\data\train.log" -Pattern '\[train\] done' -Quiet -ErrorAction SilentlyContinue
    if ($hit) { break }
    Start-Sleep -Seconds 60
}
if (-not $hit) { W 'TIMEOUT waiting for train done'; exit 1 }
W 'train done detected; waiting 30s for files to settle'
Start-Sleep -Seconds 30

W 'running compare.py'
& python "$B\eval\compare.py" *> "$B\data\final_compare.txt"
W "compare rc=$LASTEXITCODE"

W 'running sample.py'
& python "$B\sample.py" *> "$B\data\final_samples.txt"
W "sample rc=$LASTEXITCODE"

W 'ALL DONE'
