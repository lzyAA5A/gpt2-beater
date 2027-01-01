# 把 wikipedia 分片（data\wiki\en_*.parquet）分词成 token shard（前缀 wiki_），
# 供第二轮续训混入 wikipedia 域数据（修 wikitext-103 域偏移）。
$ErrorActionPreference = 'Continue'
$env:TOKENIZERS_PARALLELISM = 'true'
$env:RAYON_NUM_THREADS = '6'
Set-Location F:\1231\gpt2-beater
$log = 'data\wiki_tok.log'
foreach ($f in (Get-ChildItem data\wiki\en_*.parquet | Sort-Object Name)) {
    $name = $f.BaseName
    $out  = "data\tok\wiki_$name.bin"
    if (Test-Path $out) { "[$(Get-Date -Format HH:mm:ss)] skip $name" | Out-File -Append -Encoding utf8 $log; continue }
    "[$(Get-Date -Format HH:mm:ss)] tokenize $name" | Out-File -Append -Encoding utf8 $log
    python -u train\prep.py tokens --parquet "data\wiki\$($f.Name)" --tok data\tok\tok.json `
        --out data\tok --prefix wiki --chunk-docs 256 2>&1 |
        Tee-Object -FilePath "data\tok_wiki_$name.log" | Select-Object -Last 2
    "[$(Get-Date -Format HH:mm:ss)] done $name" | Out-File -Append -Encoding utf8 $log
}
"[$(Get-Date -Format HH:mm:ss)] WIKI TOKENS DONE" | Out-File -Append -Encoding utf8 $log
Get-ChildItem data\tok\wiki_*.bin | ForEach-Object { "{0}  {1:N2} GB" -f $_.Name, ($_.Length / 1GB) }
