# 等 github.com 恢复后自动把本地未推的提交 + LFS 权重（out\model_chat_fp16.pt）推上去。
# 背景循环：每 60 秒试一次 fetch；成功就 reset 对齐 origin/main、提交工作区改动、push。
# 用法: powershell -File tools\push_when_online.ps1 [-MaxMinutes 90]
param([int]$MaxMinutes = 90)
$ErrorActionPreference = 'Continue'
$root = 'F:\1231\gpt2-beater'
Set-Location $root
$log = Join-Path $root 'logs\push_when_online.log'
function Say($m) { "[$(Get-Date -Format 'MM-dd HH:mm:ss')] $m" | Out-File -Append -Encoding utf8 $log }
Say "watchdog start (max $MaxMinutes min)"
$deadline = (Get-Date).AddMinutes($MaxMinutes)
$done = $false
while ((Get-Date) -lt $deadline -and -not $done) {
    git fetch origin 2>&1 | Out-Null
    if ($LASTEXITCODE -eq 0) {
        Say "fetch ok"
        git reset --mixed origin/main 2>&1 | Out-Null
        # 只提交工作区里真正需要的改动（out4 已被 gitignore）
        git add -A 2>&1 | Out-Null
        $staged = (git diff --cached --name-only 2>$null)
        if ($staged) {
            Say ("staged: " + ($staged -join ', '))
            git commit -q -m "docs+chore: 第4轮补短训练说明与工具；.gitignore 排除 out4 断点" 2>&1 | Out-Null
            Say "committed $(git rev-parse --short HEAD)"
        }
        for ($i = 1; $i -le 3; $i++) {
            $out = git push origin main 2>&1
            if ($LASTEXITCODE -eq 0) { Say "PUSH OK: $((git rev-parse --short HEAD))"; $done = $true; break }
            Say ("push try $i failed: " + (($out | Select-Object -Last 1) -replace '\s+', ' '))
            Start-Sleep -Seconds 20
        }
    }
    if (-not $done) { Start-Sleep -Seconds 60 }
}
Say $(if ($done) { 'DONE pushed' } else { 'TIMEOUT not pushed' })
