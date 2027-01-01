# Assemble the round-2 corpus dir data\tok2:
#   fineweb-edu shards 004/005  +  wikipedia(en) shards (hardlinked N copies to weight them)
# Hardlinks cost no disk. Shards samples proportional to file size, so byte share = mix share.
param(
    [double]$WikiShare = 0.33
)
$ErrorActionPreference = 'Continue'
Set-Location F:\1231\gpt2-beater
$dir = 'data\tok2'
if (Test-Path $dir) { Remove-Item "$dir\*" -Force -ErrorAction SilentlyContinue } else { New-Item -ItemType Directory -Path $dir | Out-Null }

$fw = Get-ChildItem data\tok\train_00[45]_*.bin | Sort-Object Name
$wk = Get-ChildItem data\tok\wiki_*.bin | Sort-Object Name
if (-not $wk) { Write-Error 'no wiki shards yet'; exit 1 }

$fwTok = ($fw | Measure-Object -Property Length -Sum).Sum / 2
$wkTok = ($wk | Measure-Object -Property Length -Sum).Sum / 2
$wantWk = $fwTok * $WikiShare / (1 - $WikiShare)
$copies = [math]::Max(1, [math]::Ceiling($wantWk / $wkTok))
"fineweb {0:N0} tok, wiki {1:N0} tok, copies={2}" -f $fwTok, $wkTok, $copies | Write-Host

foreach ($f in $fw) { New-Item -ItemType HardLink -Path (Join-Path $dir $f.Name) -Target $f.FullName | Out-Null }
for ($c = 0; $c -lt $copies; $c++) {
    foreach ($f in $wk) {
        $n = $f.Name
        if ($c -gt 0) { $n = "wikiX${c}_" + $f.Name }
        New-Item -ItemType HardLink -Path (Join-Path $dir $n) -Target $f.FullName | Out-Null
    }
}
$tot = (Get-ChildItem $dir\*.bin | Measure-Object -Property Length -Sum).Sum / 2
$wt  = (Get-ChildItem "$dir\wiki*.bin" | Measure-Object -Property Length -Sum).Sum / 2
"tok2 total {0:N0} tok, wiki share {1:P1}, files {2}" -f $tot, ($wt / $tot), (Get-ChildItem $dir\*.bin).Count | Write-Host
