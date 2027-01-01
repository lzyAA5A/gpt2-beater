# Round-4 evaluation suite: measure OURS on every axis the independent eval
# flagged, so we can see which losses closed.
#   - official pair      : eval\compare.py (wikitext-103 test + heldout fineweb)
#   - natural wikitext   : de-PTB'd wikitext-103 (GPT-2 wins this one by 1.79%)
#   - kernel C code      : the 45.7% domain-gap corpus
#   - Pride & Prejudice  : neutral-format cross-domain (ours +3.14%)
#   - LAMBADA            : greedy last-word accuracy (ours 17.8 vs GPT-2 25.4)
# Usage: powershell -File tools\eval_round4.ps1 -Ckpt F:\1231\gpt2-beater\out4\model.pt
param(
    [string]$Ckpt = 'F:\1231\gpt2-beater\out4\model.pt',
    [string]$Out  = 'F:\1231\gpt2-beater\logs\eval_round4.txt'
)
$ErrorActionPreference = 'Continue'
$root = 'F:\1231\gpt2-beater'
Set-Location $root
if (-not (Test-Path $Ckpt)) { Write-Error "no $Ckpt"; exit 1 }
"=== eval_round4 $Ckpt  $(Get-Date -Format 'yyyy-MM-dd HH:mm') ===" | Out-File -Encoding utf8 $Out

"--- natural wikitext (GPT-2 BPB 1.05946 / ce 3.32233) ---" | Out-File -Append -Encoding utf8 $Out
python -u eval\eval_bpb.py --which ours --ckpt $Ckpt --text data\raw\wikitext103_test_natural.txt --ctx 1024 --batch 4 2>&1 |
    Select-String 'RESULT' | Out-File -Append -Encoding utf8 $Out

"--- kernel C (GPT-2 BPB 3.48937 / ce 5.42168) ---" | Out-File -Append -Encoding utf8 $Out
python -u eval\eval_bpb.py --which ours --ckpt $Ckpt --text data\bench\code_kernel.txt --ctx 1024 --batch 4 2>&1 |
    Select-String 'RESULT' | Out-File -Append -Encoding utf8 $Out

"--- Pride & Prejudice (GPT-2 BPB 1.3454) ---" | Out-File -Append -Encoding utf8 $Out
python -u eval\eval_bpb.py --which ours --ckpt $Ckpt --text data\bench\book_pride_prejudice.txt --ctx 1024 --batch 4 2>&1 |
    Select-String 'RESULT' | Out-File -Append -Encoding utf8 $Out

"--- LAMBADA n=400 (GPT-2 acc 24.50%) ---" | Out-File -Append -Encoding utf8 $Out
python -u tools\lambada_probe.py 400 2>&1 |
    Select-String 'correct|acc =|步骤|步数' | Out-File -Append -Encoding utf8 $Out

"=== eval_round4 done ===" | Out-File -Append -Encoding utf8 $Out
Get-Content $Out
