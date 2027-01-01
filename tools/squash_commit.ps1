# Rebuild the tip commit: keep the current tree (with local file edits), set an
# explicit parent, and force-update the branch. Used to drop stray commits made
# through the REST API while github.com:443 was unreachable.
# Usage: pwsh -File tools\squash_commit.ps1 -ParentSha <sha> -Message "..." -Paths "README.md"
param(
  [Parameter(Mandatory=$true)][string]$ParentSha,
  [Parameter(Mandatory=$true)][string]$Message,
  [string[]]$Paths = @(),
  [string]$Owner = "lzyAA5A",
  [string]$Repo = "gpt2-beater",
  [string]$Branch = "main"
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$Paths = @($Paths | ForEach-Object { $_ -split ',' } | ForEach-Object { $_.Trim() } | Where-Object { $_ })
$line = (Get-Content (Join-Path $env:USERPROFILE ".dsh\.credentials.yaml")) | Select-String 'GITHUB_TOKEN' | Select-Object -First 1
$tok = ($line.Line -split ':\s*', 2)[1].Trim()
$H = @{ Authorization = "Bearer $tok"; Accept = "application/vnd.github+json" }
$api = "https://api.github.com/repos/$Owner/$Repo"

$ref = Invoke-RestMethod -Uri "$api/git/ref/heads/$Branch" -Headers $H
$cur = Invoke-RestMethod -Uri "$api/git/commits/$($ref.object.sha)" -Headers $H
$baseTree = $cur.tree.sha
Write-Host "current $($ref.object.sha) tree $baseTree"

$entries = @()
foreach ($rel in $Paths) {
  $full = Join-Path $root $rel
  if (-not (Test-Path $full)) { throw "missing file: $full" }
  $b64 = [Convert]::ToBase64String([IO.File]::ReadAllBytes($full))
  $blob = Invoke-RestMethod -Uri "$api/git/blobs" -Headers $H -Method Post `
    -Body (@{ content = $b64; encoding = "base64" } | ConvertTo-Json -Compress) -ContentType "application/json"
  Write-Host ("blob {0} {1}" -f $blob.sha.Substring(0, 10), $rel)
  $entries += @{ path = ($rel -replace '\\', '/'); mode = "100644"; type = "blob"; sha = $blob.sha }
}
$treeBody = @{ base_tree = $baseTree; tree = $entries } | ConvertTo-Json -Depth 6 -Compress
$newTree = Invoke-RestMethod -Uri "$api/git/trees" -Headers $H -Method Post -Body $treeBody -ContentType "application/json"

$cBody = @{ message = $Message; tree = $newTree.sha; parents = @($ParentSha) } | ConvertTo-Json -Compress
$newCommit = Invoke-RestMethod -Uri "$api/git/commits" -Headers $H -Method Post -Body $cBody -ContentType "application/json"
Write-Host "new commit $($newCommit.sha) (parent $ParentSha)"
$null = Invoke-RestMethod -Uri "$api/git/refs/heads/$Branch" -Headers $H -Method Patch `
  -Body (@{ sha = $newCommit.sha; force = $true } | ConvertTo-Json -Compress) -ContentType "application/json"
Write-Host "ref updated"
