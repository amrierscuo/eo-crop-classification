$ErrorActionPreference = "Stop"

$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$workspaceRoot = (Resolve-Path (Join-Path $projectRoot "..\..")).Path
$environmentPrefix = Join-Path $workspaceRoot "work\envs\direction1_legacy_minimal"
$upstreamRoot = Join-Path $projectRoot "external\MultiviewCropClassification"

if (-not (Test-Path -LiteralPath (Join-Path $environmentPrefix "python.exe"))) {
    throw "Direction 1 legacy environment not found: $environmentPrefix"
}
if (-not (Test-Path -LiteralPath (Join-Path $upstreamRoot "src"))) {
    throw "Frozen upstream checkout not found: $upstreamRoot"
}

$condaHook = (& conda "shell.powershell" "hook") | Out-String
Invoke-Expression $condaHook
conda activate $environmentPrefix

$env:MPLBACKEND = "Agg"
$env:MPLCONFIGDIR = Join-Path $projectRoot "notebook_outputs\01_direction\.mplconfig_legacy"
$env:PYTHONPATH = $upstreamRoot
New-Item -ItemType Directory -Force -Path $env:MPLCONFIGDIR | Out-Null

Set-Location $upstreamRoot
Write-Host "Direction 1 legacy environment active: $environmentPrefix"
Write-Host "Frozen upstream root: $upstreamRoot"

