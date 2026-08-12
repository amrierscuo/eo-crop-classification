$ErrorActionPreference = "Stop"
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$pythonPath = (Resolve-Path (Join-Path $projectRoot "..\..\work\envs\direction1\python.exe")).Path
$auditPath = Join-Path $projectRoot "notebook_outputs\01_direction\full_download\PASTIS_R_DATA_AUDIT.json"
$geometryScript = Join-Path $projectRoot "src\run_direction1_full_geometry.py"
$stdout = Join-Path $projectRoot "notebook_outputs\01_direction\full_geometry.stdout.log"
$stderr = Join-Path $projectRoot "notebook_outputs\01_direction\full_geometry.stderr.log"

$deadline = (Get-Date).AddHours(24)
while ((Get-Date) -lt $deadline) {
    if (Test-Path -LiteralPath $auditPath) {
        $audit = Get-Content -LiteralPath $auditPath -Raw | ConvertFrom-Json
        if ($audit.status -eq "invalid") {
            throw "Full PASTIS-R audit is invalid; geometry generation was not started"
        }
        if ($audit.status -eq "verified") {
            $geometry = Start-Process `
                -FilePath $pythonPath `
                -ArgumentList @($geometryScript) `
                -WorkingDirectory $projectRoot `
                -WindowStyle Hidden `
                -RedirectStandardOutput $stdout `
                -RedirectStandardError $stderr `
                -PassThru `
                -Wait
            if ($geometry.ExitCode -ne 0) {
                throw "Full geometry generation failed with exit code $($geometry.ExitCode)"
            }
            exit 0
        }
    }
    Start-Sleep -Seconds 30
}
throw "Timed out waiting for the verified full PASTIS-R audit"
