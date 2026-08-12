$ErrorActionPreference = "Stop"
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$pythonPath = (Resolve-Path (Join-Path $projectRoot "..\..\work\envs\direction1\python.exe")).Path
$statusPath = Join-Path $projectRoot "notebook_outputs\01_direction\full_download\PASTIS_R_DOWNLOAD_STATUS.json"
$auditScript = Join-Path $projectRoot "src\audit_direction1_pastis_r.py"
$validatorScript = Join-Path $projectRoot "src\validate_direction1_setup.py"
$auditLog = Join-Path $projectRoot "notebook_outputs\01_direction\full_download\audit.stdout.log"
$auditErrorLog = Join-Path $projectRoot "notebook_outputs\01_direction\full_download\audit.stderr.log"
$validatorLog = Join-Path $projectRoot "notebook_outputs\01_direction\full_download\validator.stdout.log"
$validatorErrorLog = Join-Path $projectRoot "notebook_outputs\01_direction\full_download\validator.stderr.log"

$deadline = (Get-Date).AddHours(24)
while ((Get-Date) -lt $deadline) {
    if (Test-Path -LiteralPath $statusPath) {
        $status = Get-Content -LiteralPath $statusPath -Raw | ConvertFrom-Json
        if ($status.status -eq "failed") {
            throw "PASTIS-R pipeline failed before audit: phase=$($status.phase), error=$($status.error)"
        }
        if ($status.phase -eq "complete" -and $status.status -eq "verified") {
            $audit = Start-Process `
                -FilePath $pythonPath `
                -ArgumentList @($auditScript) `
                -WorkingDirectory $projectRoot `
                -WindowStyle Hidden `
                -RedirectStandardOutput $auditLog `
                -RedirectStandardError $auditErrorLog `
                -PassThru `
                -Wait
            if ($audit.ExitCode -ne 0) {
                throw "PASTIS-R data audit failed with exit code $($audit.ExitCode)"
            }
            $validator = Start-Process `
                -FilePath $pythonPath `
                -ArgumentList @($validatorScript, "--require-full-data", "--skip-checkpoint-hashes") `
                -WorkingDirectory $projectRoot `
                -WindowStyle Hidden `
                -RedirectStandardOutput $validatorLog `
                -RedirectStandardError $validatorErrorLog `
                -PassThru `
                -Wait
            if ($validator.ExitCode -ne 0) {
                throw "Direction 1 validator failed after full data audit with exit code $($validator.ExitCode)"
            }
            exit 0
        }
    }
    Start-Sleep -Seconds 30
}
throw "Timed out waiting for the verified PASTIS-R extraction"
