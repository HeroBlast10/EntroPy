param(
    [Parameter(Mandatory=$true)][string]$Manifest,
    [Parameter(Mandatory=$true)][string]$Python,
    [switch]$Install
)
$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$manifestPath = (Resolve-Path -LiteralPath $Manifest).Path
$pythonPath = (Resolve-Path -LiteralPath $Python).Path
$spec = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
& $pythonPath (Join-Path $PSScriptRoot 'freeze_paper_strategy.py') verify --manifest $manifestPath
if ($LASTEXITCODE -ne 0) { throw 'Freeze verification failed' }
$taskName = 'EntroPy-Frozen-Paper-' + $spec.freeze_id.Substring(0, 12)
$runner = Join-Path $PSScriptRoot 'run_frozen_paper.py'
$arguments = '"{0}" --manifest "{1}"' -f $runner, $manifestPath
# pythonw avoids opening a console; the runner writes stdout/stderr to dated files.
$pythonwPath = Join-Path (Split-Path $pythonPath) 'pythonw.exe'
if (-not (Test-Path -LiteralPath $pythonwPath)) { throw 'pythonw.exe is required for a hidden scheduled run' }
$details = [ordered]@{TaskName=$taskName; AtLocalTime='21:05'; TimeZone=(Get-TimeZone).Id;
    Executable=$pythonwPath; Arguments=$arguments; Mode='Read-only; no submission flags'}
$details | ConvertTo-Json
if ($Install) {
    if (Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue) { throw 'Task already exists; inspect before replacing it' }
    $action = New-ScheduledTaskAction -Execute $pythonwPath -Argument $arguments -WorkingDirectory $projectRoot
    $trigger = New-ScheduledTaskTrigger -Daily -At '21:05'
    $settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Minutes 30)
    $identity = [Security.Principal.WindowsIdentity]::GetCurrent().Name
    $principal = New-ScheduledTaskPrincipal -UserId $identity -LogonType Interactive -RunLevel Limited
    Register-ScheduledTask -TaskName $taskName -Action $action -Trigger $trigger -Settings $settings -Principal $principal `
        -Description 'Frozen EntroPy paper strategy: read-only refresh, immutable decisions and broker reconciliation.' | Out-Null
}
