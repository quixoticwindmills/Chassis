[CmdletBinding()]
param([Parameter(ValueFromRemainingArguments = $true)][string[]]$GuiArgs)
$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ChassisBin = if ($env:CHASSIS_BIN) { $env:CHASSIS_BIN } else { Join-Path $RootDir ".venv\Scripts\chassis.exe" }
if (-not (Test-Path $ChassisBin)) {
    Write-Error "[chassis] Virtual environment not initialized. Run .\setup.ps1 first."
    exit 1
}
$HomeArgs = @()
$CliHome = $null
for ($i = 0; $i -lt $GuiArgs.Count; $i++) {
    if ($GuiArgs[$i] -eq "--chassis-home" -and ($i + 1) -lt $GuiArgs.Count) {
        $CliHome = $GuiArgs[$i + 1]; break
    } elseif ($GuiArgs[$i] -like "--chassis-home=*") {
        $CliHome = $GuiArgs[$i].Substring("--chassis-home=".Length); break
    }
}
# Resolve CHASSIS_HOME: --chassis-home > CHASSIS_HOME env > .chassis-home > legacy ~/.chassis > default.
if ($CliHome) {
    $env:CHASSIS_HOME = $CliHome
} elseif (-not $env:CHASSIS_HOME) {
    $pointer = Join-Path $RootDir ".chassis-home"
    $pointerHome = $null
    if (Test-Path $pointer) {
        $line = Get-Content $pointer | Where-Object { $_ -match '\S' -and $_ -notmatch '^\s*#' } | Select-Object -First 1
        if ($line) {
            $pointerHome = $line.Trim()
            if ($pointerHome.StartsWith("~")) { $pointerHome = $HOME + $pointerHome.Substring(1) }
            if (-not [System.IO.Path]::IsPathRooted($pointerHome)) { $pointerHome = Join-Path $RootDir $pointerHome }
        }
    }
    if ($pointerHome) {
        $env:CHASSIS_HOME = $pointerHome
    } elseif (Test-Path (Join-Path $HOME ".chassis")) {
        $env:CHASSIS_HOME = Join-Path $HOME ".chassis"
    } else {
        $env:CHASSIS_HOME = Join-Path $HOME ".local\share\chassis"
    }
}
$HomeArgs = @("--chassis-home", $env:CHASSIS_HOME)
$env:UV_PYTHON_INSTALL_DIR = Join-Path $env:CHASSIS_HOME "data\python"
$env:UV_CACHE_DIR = Join-Path $env:CHASSIS_HOME "data\cache\uv"
$env:HF_HOME = Join-Path $env:CHASSIS_HOME "data\cache\hf"
$env:HF_HUB_CACHE = Join-Path $env:HF_HOME "hub"
$env:NPM_CONFIG_CACHE = Join-Path $env:CHASSIS_HOME "data\cache\npm"
$env:npm_config_cache = $env:NPM_CONFIG_CACHE
$env:XDG_CACHE_HOME = Join-Path $env:CHASSIS_HOME "data\cache\xdg"
New-Item -ItemType Directory -Force -Path $env:UV_PYTHON_INSTALL_DIR, $env:UV_CACHE_DIR, $env:HF_HOME, $env:HF_HUB_CACHE, $env:NPM_CONFIG_CACHE, $env:XDG_CACHE_HOME | Out-Null
if ($GuiArgs -contains "--help" -or $GuiArgs -contains "-h") {
    & $ChassisBin gui @GuiArgs; exit $LASTEXITCODE
}
$Foreground = $GuiArgs -contains "--foreground"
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
