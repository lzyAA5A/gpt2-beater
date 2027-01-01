# Assemble the round-3 (stage A) corpus dir data\tok3: wiki-heavy mix.
#   ptb_*  (wikipedia rendered in wikitext-103's PTB style) x2 hardlinks
#   wiki_* (clean wikipedia)
#   train_004 (fineweb-edu shard 4)
# Usage: powershell -File tools\make_tok3.ps1 [-PtbCopies 2] [-Fineweb '004']
param(
    [int]$PtbCopies = 2,
    [string]$Fineweb = '004'
)
$ErrorActionPreference = 'Continue'
Set-Location F:\1231\gpt2-beater
$dir = 'data\tok3'
if (Test-Path $dir) { Remove-Item "$dir\*" -Force -ErrorAction SilentlyContinue } else { New-Item -ItemType Directory -Path $dir | Out-Null }

$ptb = Get-ChildItem data\tok\ptb_*.bin | Sort-Object Name
$wk  = Get-ChildItem data\tok\wiki_*.bin | Sort-Object Name
$fw  = Get-ChildItem "data\tok\train_$($Fineweb)_*.bin" | Sort-Object Name
if (-not $ptb -or -not $wk -or -not $fw) { Write-Error 'missing shards'; exit 1 }

foreach ($f in $fw) { New-Item -ItemType HardLink -Path (Join-Path $dir $f.Name) -Target $f.FullName | Out-Null }
foreach ($f in $wk) { New-Item -ItemType HardLink -Path (Join-Path $dir $f.Name) -Target $f.FullName | Out-Null }
for ($c = 0; $c -lt $PtbCopies; $c++) {
    foreach ($f in $ptb) {
        $n = $f.Name
        if ($c -gt 0) { $n = "ptbX${c}_" + $f.Name }
        New-Item -ItemType HardLink -Path (Join-Path $dir $n) -Target $f.FullName | Out-Null
    }
}
$tot = (Get-ChildItem $dir\*.bin | Measure-Object -Property Length -Sum).Sum / 2
$pt  = (Get-ChildItem "$dir\ptb*.bin" | Measure-Object -Property Length -Sum).Sum / 2
$wt  = (Get-ChildItem "$dir\wiki*.bin" | Measure-Object -Property Length -Sum).Sum / 2
$ft  = (Get-ChildItem "$dir\train*.bin" | Measure-Object -Property Length -Sum).Sum / 2
"tok3 total {0:N0} tok | ptb {1:P1} | clean-wiki {2:P1} | fineweb {3:P1} | files {4}" -f $tot, ($pt/$tot), ($wt/$tot), ($ft/$tot), (Get-ChildItem $dir\*.bin).Count | Write-Host
