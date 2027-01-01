$env:TOKENIZERS_PARALLELISM = 'true'
$env:RAYON_NUM_THREADS = '6'
Set-Location F:\1231\gpt2-beater
foreach ($i in 0..2) {
    $name = '{0:d3}_00000' -f $i
    $prefix = 'train_{0:d3}' -f $i
    python -u train\prep.py tokens --parquet "data\fw\$name.parquet" --tok data\tok\tok.json `
        --out data\tok --prefix $prefix --chunk-docs 256 2>&1 |
        Tee-Object -FilePath "data\tok_$prefix.log" | Select-Object -Last 2
}
Get-ChildItem data\tok\*.bin | Select-Object Name, @{n = 'GB'; e = { [math]::Round($_.Length / 1GB, 2) } } | Format-Table -AutoSize
