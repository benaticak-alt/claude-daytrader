# Make the bot start automatically, and keep it started.
#
#   powershell -ExecutionPolicy Bypass -File install_startup.ps1
#       Registers the scheduled task. NO ADMIN NEEDED - a task that runs as
#       the current user with an interactive token is registered through
#       schtasks.exe without elevation. (Register-ScheduledTask, the
#       PowerShell cmdlet, does need admin; that is what made an earlier
#       version of this script demand an elevated prompt.)
#
#   ... -WakeToRun       also wake the machine at 09:25 to run it.
#   ... -Shortcut        legacy Startup-folder shortcut instead (see below).
#   ... -Remove          remove the task and the shortcut.
#
# WHY A TASK AND NOT JUST A SHORTCUT. A Startup-folder shortcut only fires at
# logon, and this user logs in after 16:00 most days: the bot would start,
# log "market closed - sleeping", and die with the machine without ever being
# alive during market hours. Measured result over Oct-Dec 2026: 27 of 60
# weekdays had a single cycle, including a 23-weekday gap. The task adds a
# weekday 09:25 trigger and StartWhenAvailable, so a start missed because the
# machine was off happens as soon as it comes back.
#
# Two triggers would normally risk two bots at once; bot.lock makes the second
# exit immediately, so the redundancy is free.

[CmdletBinding()]
param(
    [switch]$Shortcut,
    [switch]$WakeToRun,
    [switch]$Remove
)

$ErrorActionPreference = "Stop"

$ProjectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$TaskName   = "ClaudeDaytrader"
$Startup    = [Environment]::GetFolderPath("Startup")
$LnkPath    = Join-Path $Startup "ClaudeDaytrader.lnk"

# Resolve python to an ABSOLUTE path that can actually import the project's
# dependencies. "python" on PATH is not good enough for a scheduled task: on
# this machine it resolves to a WindowsApps app-execution alias, a per-user
# shim that can break when the Store updates - and a task that fails leaves no
# window to see it in. So probe candidates and keep the first that works.
function Resolve-Python {
    $candidates = @()
    $venv = Join-Path $ProjectDir ".venv\Scripts\python.exe"
    if (Test-Path $venv) { $candidates += $venv }
    foreach ($c in (Get-Command python -All -ErrorAction SilentlyContinue)) {
        if ($c.Source -notlike "*\WindowsApps\*") { $candidates += $c.Source }
    }
    foreach ($c in (Get-Command python -All -ErrorAction SilentlyContinue)) {
        if ($c.Source -like "*\WindowsApps\*") { $candidates += $c.Source }
    }
    foreach ($exe in ($candidates | Select-Object -Unique)) {
        try {
            & $exe -c "import alpaca, pandas, dotenv" 2>$null | Out-Null
            if ($LASTEXITCODE -eq 0) { return $exe }
        } catch { }
    }
    return $null
}

# Does the task exist? schtasks writes to stderr when it does not, and in
# PowerShell 5.1 a native command's stderr becomes an ErrorRecord that trips
# $ErrorActionPreference = "Stop". Redirect inside cmd so PowerShell never
# sees it, and read the exit code instead.
function Test-Task {
    cmd /c "schtasks /query /TN ""$TaskName"" >nul 2>&1"
    return ($LASTEXITCODE -eq 0)
}

# ---------------------------------------------------------------- remove ----
if ($Remove) {
    $did = $false
    if (Test-Task) {
        cmd /c "schtasks /delete /TN ""$TaskName"" /F >nul 2>&1"
        Write-Host "Removed scheduled task '$TaskName'." -ForegroundColor Yellow
        $did = $true
    }
    if (Test-Path $LnkPath) {
        Remove-Item $LnkPath
        Write-Host "Removed startup shortcut." -ForegroundColor Yellow
        $did = $true
    }
    if (-not $did) { Write-Host "Nothing to remove." }
    Write-Host "A bot already running is unaffected - stop it with Ctrl+C in its window."
    return
}

$Python = Resolve-Python
if (-not $Python) {
    Write-Host "No python here can import the project's dependencies." -ForegroundColor Red
    Write-Host "Try:  pip install -r requirements.txt"
    exit 1
}
Write-Host "Project : $ProjectDir"
Write-Host "Python  : $Python"
Write-Host ""

# ----------------------------------------------- legacy shortcut variant ----
if ($Shortcut) {
    $shell = New-Object -ComObject WScript.Shell
    $lnk = $shell.CreateShortcut($LnkPath)
    $lnk.TargetPath = $Python
    $lnk.Arguments = "main.py"
    $lnk.WorkingDirectory = $ProjectDir
    $lnk.Description = "Claude Daytrader - paper-trading loop"
    $lnk.WindowStyle = 7
    $lnk.Save()
    Write-Host "Created $LnkPath" -ForegroundColor Green
    Write-Host "  Logon only. This is the configuration that produced 45% coverage;"
    Write-Host "  prefer the scheduled task unless you have a reason not to."
    return
}

# ------------------------------------------------------- scheduled task -----
# Registered from XML because schtasks' command-line switches cannot express
# two triggers, StartWhenAvailable, or an unlimited execution time - and each
# of those is load-bearing here.
$user = "$env:USERDOMAIN\$env:USERNAME"
$wake = if ($WakeToRun) { "true" } else { "false" }

$xml = @"
<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <RegistrationInfo>
    <Description>Claude Daytrader paper-trading loop. Starts at logon and each weekday 09:25; bot.lock refuses a second instance.</Description>
  </RegistrationInfo>
  <Triggers>
    <LogonTrigger>
      <Enabled>true</Enabled>
      <UserId>$user</UserId>
      <Delay>PT1M</Delay>
    </LogonTrigger>
    <CalendarTrigger>
      <StartBoundary>2026-01-05T09:25:00</StartBoundary>
      <Enabled>true</Enabled>
      <ScheduleByWeek>
        <DaysOfWeek><Monday /><Tuesday /><Wednesday /><Thursday /><Friday /></DaysOfWeek>
        <WeeksInterval>1</WeeksInterval>
      </ScheduleByWeek>
    </CalendarTrigger>
  </Triggers>
  <Principals>
    <Principal id="Author">
      <UserId>$user</UserId>
      <LogonType>InteractiveToken</LogonType>
      <RunLevel>LeastPrivilege</RunLevel>
    </Principal>
  </Principals>
  <Settings>
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <AllowHardTerminate>true</AllowHardTerminate>
    <StartWhenAvailable>true</StartWhenAvailable>
    <RunOnlyIfNetworkAvailable>false</RunOnlyIfNetworkAvailable>
    <IdleSettings>
      <StopOnIdleEnd>false</StopOnIdleEnd>
      <RestartOnIdle>false</RestartOnIdle>
    </IdleSettings>
    <AllowStartOnDemand>true</AllowStartOnDemand>
    <Enabled>true</Enabled>
    <Hidden>false</Hidden>
    <RunOnlyIfIdle>false</RunOnlyIfIdle>
    <WakeToRun>$wake</WakeToRun>
    <ExecutionTimeLimit>PT0S</ExecutionTimeLimit>
    <Priority>7</Priority>
    <RestartOnFailure>
      <Interval>PT5M</Interval>
      <Count>3</Count>
    </RestartOnFailure>
  </Settings>
  <Actions Context="Author">
    <Exec>
      <Command>$Python</Command>
      <Arguments>main.py</Arguments>
      <WorkingDirectory>$ProjectDir</WorkingDirectory>
    </Exec>
  </Actions>
</Task>
"@

$xmlPath = Join-Path $env:TEMP "ClaudeDaytraderTask.xml"
# schtasks /XML wants UTF-16, which is what the declaration above claims.
[System.IO.File]::WriteAllText($xmlPath, $xml, [System.Text.Encoding]::Unicode)

if (Test-Task) {
    Write-Host "Existing task found - replacing it."
    cmd /c "schtasks /delete /TN ""$TaskName"" /F >nul 2>&1"
}

cmd /c "schtasks /create /TN ""$TaskName"" /XML ""$xmlPath"" /F >nul 2>&1"
$rc = $LASTEXITCODE
Remove-Item $xmlPath -ErrorAction SilentlyContinue
if ($rc -ne 0) {
    Write-Host "Registration failed (exit $rc)." -ForegroundColor Red
    Write-Host "Fall back to: powershell -File install_startup.ps1 -Shortcut"
    exit 1
}

# A Startup-folder shortcut would now double up with the logon trigger. The
# lock makes that harmless, but the task supersedes it, so clear it.
if (Test-Path $LnkPath) {
    Remove-Item $LnkPath
    Write-Host "Removed the old Startup-folder shortcut (the task supersedes it)."
}

Write-Host "Registered scheduled task '$TaskName'." -ForegroundColor Green
Write-Host "  Triggers        : at logon (+1 min), and weekdays 09:25 local"
Write-Host "  Missed a start  : runs as soon as the machine is available again"
Write-Host "  On failure      : up to 3 restarts, 5 minutes apart"
Write-Host "  Time limit      : none (the loop sleeps itself when the market is closed)"
Write-Host "  Second instance : refused by bot.lock, so the triggers cannot collide"
if ($WakeToRun) {
    Write-Host "  Wake to run     : YES - the machine will wake at 09:25 on weekdays"
} else {
    Write-Host "  Wake to run     : no. If the machine sleeps through 09:25, re-run"
    Write-Host "                    this script with -WakeToRun to change that."
}
Write-Host ""
Write-Host "Start it now   : schtasks /run /TN $TaskName"
Write-Host "Check it       : schtasks /query /TN $TaskName /V /FO LIST"
Write-Host "Is it alive?   : python health_check.py"
Write-Host "Coverage       : python forward_report.py   (prints weekday uptime)"
Write-Host "Remove         : powershell -File install_startup.ps1 -Remove"
Write-Host ""
Write-Host "Trading mode comes from .env, not this script - check OBSERVE_MODE there."
