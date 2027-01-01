# Push the working-tree files to GitHub through the REST API (git data API),
# for when github.com:443 is unreachable but api.github.com works.
# Usage: pwsh -File tools\push_via_api.ps1 -Message "..." -Paths "README.md","run_cpu.py"
param(
  [Parameter(Mandatory=$true)][string]$Message,
  [Parameter(Mandatory=$true)][string[]]$Paths,
  [string]$Owner = "lzyAA5A",
  [string]$Repo  = "gpt2-beater",
  [string]$Branch = "main"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
# -Paths may arrive as one comma-joined string (pwsh -File) or as a real array
$Paths = @($Paths | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim() } | Where-Object { $_ })
$credPath = Join-Path $env:USERPROFILE ".dsh\.credentials.yaml"
$line = (Get-Content $credPath) | Select-String 'GITHUB_TOKEN' | Select-Object -First 1
$tok = ($line.Line -split ':\s*', 2)[1].Trim()
if (-not $tok) { throw "no GITHUB_TOKEN in $credPath" }
Write-Host ("token len={0} prefix={1}" -f $tok.Length, $tok.Substring(0, 11))

$H = @{
  Authorization = "Bearer $tok"
  Accept = "application/vnd.github+json"
  "X-GitHub-Api-Version" = "2022-11-28"
}
$api = "https://api.github.com/repos/$Owner/$Repo"

$ref = Invoke-RestMethod -Uri "$api/git/ref/heads/$Branch" -Headers $H -Method Get
$headSha = $ref.object.sha
$commit = Invoke-RestMethod -Uri "$api/git/commits/$headSha" -Headers $H -Method Get
$treeSha = $commit.tree.sha
Write-Host "head $headSha tree $treeSha"

$treeEntries = @()
foreach ($rel in $Paths) {
  $full = Join-Path $root $rel
  if (-not (Test-Path $full)) { throw "missing file: $full" }
  $b64 = [Convert]::ToBase64String([IO.File]::ReadAllBytes($full))
  $blobBody = @{ content = $b64; encoding = "base64" } | ConvertTo-Json -Compress
  $blob = Invoke-RestMethod -Uri "$api/git/blobs" -Headers $H -Method Post -Body $blobBody -ContentType "application/json"
  Write-Host ("blob {0} {1}" -f $blob.sha.Substring(0,10), $rel)
  $treeEntries += @{ path = ($rel -replace '\\','/'); mode = "100644"; type = "blob"; sha = $blob.sha }
}

$treeBody = @{ base_tree = $treeSha; tree = $treeEntries } | ConvertTo-Json -Depth 6 -Compress
$newTree = Invoke-RestMethod -Uri "$api/git/trees" -Headers $H -Method Post -Body $treeBody -ContentType "application/json"

$cBody = @{ message = $Message; tree = $newTree.sha; parents = @($headSha) } | ConvertTo-Json -Compress
$newCommit = Invoke-RestMethod -Uri "$api/git/commits" -Headers $H -Method Post -Body $cBody -ContentType "application/json"
Write-Host "commit $($newCommit.sha)"

$uBody = @{ sha = $newCommit.sha; force = $false } | ConvertTo-Json -Compress
$null = Invoke-RestMethod -Uri "$api/git/refs/heads/$Branch" -Headers $H -Method Patch -Body $uBody -ContentType "application/json"
Write-Host "ref updated: $Branch -> $($newCommit.sha)"
