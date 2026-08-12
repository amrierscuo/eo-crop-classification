$ErrorActionPreference = "Stop"

$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$workspaceRoot = (Resolve-Path (Join-Path $projectRoot "..\..")).Path
$environmentPrefix = Join-Path $workspaceRoot "work\envs\direction1"

if (-not (Test-Path -LiteralPath (Join-Path $environmentPrefix "python.exe"))) {
    throw "Direction 1 environment not found: $environmentPrefix"
}

$condaHook = (& conda "shell.powershell" "hook") | Out-String
Invoke-Expression $condaHook
conda activate $environmentPrefix

$env:GDAL_DATA = Join-Path $environmentPrefix "Library\share\gdal"
$env:PROJ_DATA = Join-Path $environmentPrefix "Library\share\proj"
$env:MPLCONFIGDIR = Join-Path $projectRoot "notebook_outputs\01_direction\.mplconfig"
$env:JUPYTER_CONFIG_DIR = Join-Path $projectRoot "notebook_outputs\01_direction\.jupyter"
$env:JUPYTER_RUNTIME_DIR = Join-Path $env:JUPYTER_CONFIG_DIR "runtime"
$env:IPYTHONDIR = Join-Path $projectRoot "notebook_outputs\01_direction\.ipython"
$env:HF_HOME = Join-Path $projectRoot "data\direction1\.hf_cache"
$env:TORCH_HOME = Join-Path $projectRoot "models\direction1\.torch_cache"
$env:PYTHONPATH = Join-Path $projectRoot "src"

foreach ($directory in @(
    $env:MPLCONFIGDIR,
    $env:JUPYTER_CONFIG_DIR,
    $env:JUPYTER_RUNTIME_DIR,
    $env:IPYTHONDIR,
    $env:HF_HOME,
    $env:TORCH_HOME
)) {
    New-Item -ItemType Directory -Force -Path $directory | Out-Null
}

Set-Location $projectRoot
Write-Host "Direction 1 environment active: $environmentPrefix"
Write-Host "Project root: $projectRoot"
