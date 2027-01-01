$ErrorActionPreference = 'Continue'
$base = 'https://hf-mirror.com/datasets/HuggingFaceFW/fineweb-edu/resolve/main/sample/10BT'
$out  = 'F:\1231\gpt2-beater\data\fw'
New-Item -ItemType Directory -Force -Path $out | Out-Null
$log  = 'F:\1231\gpt2-beater\data\dl_fw.log'
Remove-Item (Join-Path $out 'probe.bin') -ErrorAction SilentlyContinue

foreach ($i in 0..3) {
    $name = '{0:d3}_00000.parquet' -f $i
    $url  = "$base/$name"
    $dst  = Join-Path $out $name
    $tmp  = "$dst.part"
    if ((Test-Path $dst) -and ((Get-Item $dst).Length -gt 1500MB)) {
        "[$(Get-Date -Format HH:mm:ss)] skip $name ($([math]::Round((Get-Item $dst).Length/1MB,0)) MB)" | Out-File -Append -Encoding utf8 $log
        continue
    }
    Remove-Item $tmp -ErrorAction SilentlyContinue
    "[$(Get-Date -Format HH:mm:ss)] start $name" | Out-File -Append -Encoding utf8 $log
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    & curl.exe -L --fail --retry 5 --retry-delay 5 -o $tmp $url 2>$null
    $rc = $LASTEXITCODE
    $sec = $sw.Elapsed.TotalSeconds
    if ($rc -eq 0 -and (Test-Path $tmp)) {
        Move-Item -Force $tmp $dst
        $mb = [math]::Round((Get-Item $dst).Length / 1MB, 1)
        $rate = if ($sec -gt 0) { [math]::Round($mb / $sec, 1) } else { 0 }
        "[$(Get-Date -Format HH:mm:ss)] OK $name $mb MB in $([math]::Round($sec,0))s = $rate MB/s" | Out-File -Append -Encoding utf8 $log
    } else {
        "[$(Get-Date -Format HH:mm:ss)] FAIL $name rc=$rc" | Out-File -Append -Encoding utf8 $log
    }
}
"[$(Get-Date -Format HH:mm:ss)] DONE" | Out-File -Append -Encoding utf8 $log
