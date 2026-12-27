[CmdletBinding()]
param([Parameter(ValueFromRemainingArguments = $true)][string[]]$GuiArgs)
$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ChassisBin = if ($env:CHASSIS_BIN) { $env:CHASSIS_BIN } else { Join-Path $RootDir ".venv\Scripts\chassis.exe" }
if (-not (Test-Path $ChassisBin)) {
    Write-Error "[chassis] Virtual environment not initialized. Run .\setup.ps1 first."
    exit 1
}
if ($GuiArgs -contains "--help" -or $GuiArgs -contains "-h") {
    & $ChassisBin gui @GuiArgs; exit $LASTEXITCODE
}
$Foreground = $GuiArgs -contains "--foreground"
$HomeArgs = @()
for ($i = 0; $i -lt $GuiArgs.Count; $i++) {
    if ($GuiArgs[$i] -eq "--chassis-home" -and ($i + 1) -lt $GuiArgs.Count) {
        $HomeArgs = @("--chassis-home", $GuiArgs[$i + 1]); break
    } elseif ($GuiArgs[$i] -like "--chassis-home=*") {
        $HomeArgs = @("--chassis-home", $GuiArgs[$i].Substring("--chassis-home=".Length)); break
    }
}
& $ChassisBin daemon status @HomeArgs *> $null
if ($LASTEXITCODE -eq 0) {
    if (-not [Console]::IsInputRedirected) {
        $reply = Read-Host "[chassis] Daemon already running. Restart it? [y/N]"
        if ($reply -match '^(?i:y|yes)$') {
            $subcmd = if ($Foreground) { "stop" } else { "restart" }
            & $ChassisBin daemon $subcmd @HomeArgs
            if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        }
        else { exit 0 }
    } else {
        Write-Error "[chassis] Daemon already running (non-interactive). Use 'chassis daemon restart' first."
        exit 1
    }
}
& $ChassisBin gui @GuiArgs
