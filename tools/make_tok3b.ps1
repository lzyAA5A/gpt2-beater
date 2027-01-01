# Round-3 stage B corpus dir data\tok3b: fineweb-heavy anneal mix.
#   train_004 + train_005 (fineweb-edu 1.51B)  +  ptb_* x1 (0.605B)  => 71% fineweb / 29% PTB-wiki
param(
    [int]$PtbCopies = 1
)
$ErrorActionPreference = 'Continue'
Set-Location F:\1231\gpt2-beater
$dir = 'data\tok3b'
if (Test-Path $dir) { Remove-Item "$dir\*" -Force -ErrorAction SilentlyContinue } else { New-Item -ItemType Directory -Path $dir | Out-Null }
$ptb = Get-ChildItem data\tok\ptb_*.bin | Sort-Object Name
$fw  = Get-ChildItem data\tok\train_00[45]_*.bin | Sort-Object Name
foreach ($f in $fw) { New-Item -ItemType HardLink -Path (Join-Path $dir $f.Name) -Target $f.FullName | Out-Null }
for ($c = 0; $c -lt $PtbCopies; $c++) {
    foreach ($f in $ptb) {
        $n = $f.Name
        if ($c -gt 0) { $n = "ptbX${c}_" + $f.Name }
        New-Item -ItemType HardLink -Path (Join-Path $dir $n) -Target $f.FullName | Out-Null
    }
}
$tot = (Get-ChildItem $dir\*.bin | Measure-Object -Property Length -Sum).Sum / 2
$pt  = (Get-ChildItem "$dir\ptb*.bin" | Measure-Object -Property Length -Sum).Sum / 2
"tok3b total {0:N0} tok | ptb {1:P1} | fineweb {2:P1} | files {3}" -f $tot, ($pt/$tot), (1-($pt/$tot)), (Get-ChildItem $dir\*.bin).Count | Write-Host
