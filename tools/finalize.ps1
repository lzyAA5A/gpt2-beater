# Final deliverable run: head-to-head comparison (both datasets, both models)
# + sample generations, written into data\final_compare.txt / data\final_samples.txt
$ErrorActionPreference = 'Continue'
$root = 'F:\1231\gpt2-beater'
Set-Location $root
python -u eval\compare.py *>&1 | Tee-Object -FilePath data\final_compare.txt
"--- samples ---" | Out-File -Append -Encoding utf8 data\final_samples.txt
python -u sample.py --ckpt out\model.pt *>&1 | Tee-Object -FilePath data\final_samples_tail.txt
Write-Host "[finalize] done"
