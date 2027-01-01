# 把备用分片（004..0NN）分词成 token，供"第二轮续训"使用。
# 用法: powershell -File tools\prep_tokens_more.ps1 -From 4 -To 6
param(
    [int]$From = 4,
    [int]$To = 6
)
$ErrorActionPreference = 'Continue'
$env:TOKENIZERS_PARALLELISM = 'true'
$env:RAYON_NUM_THREADS = '6'
Set-Location F:\1231\gpt2-beater
foreach ($i in $From..$To) {
    $name   = '{0:d3}_00000' -f $i
    $prefix = 'train_{0:d3}' -f $i
    $exist = Get-ChildItem "data\tok\$prefix*.bin" -ErrorAction SilentlyContinue
    if ($exist) { "[$(Get-Date -Format HH:mm:ss)] skip $prefix (exists)" | Out-File -Append -Encoding utf8 data\tok_more.log; continue }
    "[$(Get-Date -Format HH:mm:ss)] tokenize $name -> $prefix" | Out-File -Append -Encoding utf8 data\tok_more.log
    python -u train\prep.py tokens --parquet "data\fw\$name.parquet" --tok data\tok\tok.json `
        --out data\tok --prefix $prefix --chunk-docs 256 2>&1 |
        Tee-Object -FilePath "data\tok_$prefix.log" | Select-Object -Last 2
    "[$(Get-Date -Format HH:mm:ss)] done $prefix" | Out-File -Append -Encoding utf8 data\tok_more.log
}
Get-ChildItem data\tok\train_*.bin | ForEach-Object {
    "{0}  {1:N2} GB" -f $_.Name, ($_.Length / 1GB)
}
