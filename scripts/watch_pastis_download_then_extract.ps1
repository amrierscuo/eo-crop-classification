param(
    [Parameter(Mandatory = $true)]
    [int]$DownloadProcessId
)

$ErrorActionPreference = "Stop"
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$pythonPath = (Resolve-Path (Join-Path $projectRoot "..\..\work\envs\direction1\python.exe")).Path
$downloadScript = (Resolve-Path (Join-Path $projectRoot "src\download_direction1_pastis_r.py")).Path
$statusPath = Join-Path $projectRoot "notebook_outputs\01_direction\full_download\PASTIS_R_DOWNLOAD_STATUS.json"
$logPath = Join-Path $projectRoot "notebook_outputs\01_direction\full_download\extract.log"
$errorLogPath = Join-Path $projectRoot "notebook_outputs\01_direction\full_download\extract.stderr.log"

Wait-Process -Id $DownloadProcessId -ErrorAction SilentlyContinue
if (-not (Test-Path -LiteralPath $statusPath)) {
    throw "Download process ended without a status file: $statusPath"
}
$status = Get-Content -LiteralPath $statusPath -Raw | ConvertFrom-Json
if ($status.phase -ne "archive_verified") {
    throw "Download process ended before archive verification: phase=$($status.phase), status=$($status.status)"
}

$extract = Start-Process `
    -FilePath $pythonPath `
    -ArgumentList @($downloadScript, "--extract-only") `
    -WorkingDirectory $projectRoot `
    -WindowStyle Hidden `
    -RedirectStandardOutput $logPath `
    -RedirectStandardError $errorLogPath `
    -PassThru `
    -Wait

if ($extract.ExitCode -ne 0) {
    throw "PASTIS-R extraction failed with exit code $($extract.ExitCode)"
}
