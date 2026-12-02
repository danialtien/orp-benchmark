<#
.SYNOPSIS
  Cap the GPU power limit and graphics clock for ORP runs; optionally re-apply at every boot.

.DESCRIPTION
  nvidia-smi -pl / -lgc are not persistent: they reset on reboot, including after a
  sudden power loss. -Install registers a boot task (runs as SYSTEM) that re-applies them.
  Run from an ELEVATED PowerShell.

.EXAMPLE
  .\tools\set_gpu_limit.ps1 -Status
  .\tools\set_gpu_limit.ps1 -Apply                  # now only
  .\tools\set_gpu_limit.ps1 -Install                # now + at every boot
  .\tools\set_gpu_limit.ps1 -Install -PowerLimit 220
  .\tools\set_gpu_limit.ps1 -Reset                  # defaults, now only
  .\tools\set_gpu_limit.ps1 -Uninstall              # remove boot task and reset
#>
param(
  [int]$PowerLimit = 260,
  [int]$MinClock   = 210,
  [int]$MaxClock   = 1500,
  [int]$Gpu        = 0,
  [switch]$Apply,
  [switch]$Install,
  [switch]$Uninstall,
  [switch]$Reset,
  [switch]$Status
)

$ErrorActionPreference = "Stop"
$TaskName = "ORP_GpuPowerLimit"

function Test-Admin {
  $id = [Security.Principal.WindowsIdentity]::GetCurrent()
  return ([Security.Principal.WindowsPrincipal]$id).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

function Find-Smi {
  $c = Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue
  if ($c) { return $c.Source }
  $p = "C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe"
  if (Test-Path $p) { return $p }
  throw "nvidia-smi.exe not found. Install the NVIDIA driver first."
}

$smi = Find-Smi

function Show-Status {
  Write-Host "--- GPU $Gpu ---"
  & $smi -i $Gpu --query-gpu=name,power.draw,power.limit,power.default_limit,temperature.gpu --format=csv
  $t = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
  if ($t) { Write-Host "Boot task '$TaskName': $($t.State)" } else { Write-Host "Boot task '$TaskName': not installed" }
}

if ($Status -or -not ($Apply -or $Install -or $Uninstall -or $Reset)) {
  Show-Status
  return
}

if (-not (Test-Admin)) { throw "Run this script from an elevated (Administrator) PowerShell." }

function Apply-Limits {
  $r = (& $smi -i $Gpu --query-gpu=power.min_limit,power.max_limit --format=csv,noheader,nounits) -split ","
  $min = [double]$r[0]; $max = [double]$r[1]
  if ($PowerLimit -lt $min -or $PowerLimit -gt $max) {
    throw "PowerLimit $PowerLimit W is outside this card's range ($min - $max W)."
  }
  & $smi -i $Gpu -pl $PowerLimit
  & $smi -i $Gpu -lgc "$MinClock,$MaxClock"
}

function Reset-Limits {
  $d = [double](& $smi -i $Gpu --query-gpu=power.default_limit --format=csv,noheader,nounits)
  & $smi -i $Gpu -pl $d
  & $smi -i $Gpu -rgc
}

if ($Reset)     { Reset-Limits; Show-Status; return }

if ($Uninstall) {
  if (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue) {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
    Write-Host "Removed boot task '$TaskName'."
  }
  Reset-Limits
  Show-Status
  return
}

Apply-Limits

if ($Install) {
  # call nvidia-smi directly, so the task does not depend on this script's path or drive
  $arg = "/c `"`"$smi`" -i $Gpu -pl $PowerLimit && `"$smi`" -i $Gpu -lgc $MinClock,$MaxClock`""
  $action    = New-ScheduledTaskAction -Execute "cmd.exe" -Argument $arg
  $trigger   = New-ScheduledTaskTrigger -AtStartup
  $trigger.Delay = "PT30S"      # give the NVIDIA driver time to load
  $principal = New-ScheduledTaskPrincipal -UserId "SYSTEM" -LogonType ServiceAccount -RunLevel Highest
  $settings  = New-ScheduledTaskSettingsSet -StartWhenAvailable -ExecutionTimeLimit (New-TimeSpan -Minutes 5)
  Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger `
    -Principal $principal -Settings $settings -Force | Out-Null
  Write-Host "Installed boot task '$TaskName' (power $PowerLimit W, clock $MinClock-$MaxClock MHz)."
}

Show-Status
