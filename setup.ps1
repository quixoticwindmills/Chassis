[CmdletBinding()]
param(
    [string]$ChassisHome = $(if ($env:CHASSIS_HOME) { $env:CHASSIS_HOME } else { Join-Path $HOME ".local\share\chassis" }),
    [switch]$NoWizard,
    [switch]$NoHf
)
$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvDir = Join-Path $RootDir ".venv"
$ChassisBin = Join-Path $VenvDir "Scripts\chassis.exe"
$env:CHASSIS_HOME = $ChassisHome
$env:UV_PYTHON_INSTALL_DIR = Join-Path $ChassisHome "data\python"
$env:UV_CACHE_DIR = Join-Path $ChassisHome "data\cache\uv"
New-Item -ItemType Directory -Force -Path $env:UV_PYTHON_INSTALL_DIR, $env:UV_CACHE_DIR | Out-Null
Set-Location $RootDir
if (-not (Test-Path $ChassisBin)) {
    Write-Host "[chassis] Setting up Python virtual environment in $VenvDir (CHASSIS_HOME=$ChassisHome)..."
    $extras = if ($NoHf) { "." } else { ".[hf]" }
    if (Get-Command uv -ErrorAction SilentlyContinue) {
        $prevEap = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        uv venv $VenvDir --python ">=3.12" 2>$null
        $uvRc = $LASTEXITCODE
        $ErrorActionPreference = $prevEap
        if ($uvRc -ne 0) { uv venv $VenvDir }
        uv pip install --python (Join-Path $VenvDir "Scripts\python.exe") -e $extras
    } else {
        python -m venv $VenvDir
        & (Join-Path $VenvDir "Scripts\python.exe") -m pip install --upgrade pip
        & (Join-Path $VenvDir "Scripts\python.exe") -m pip install -e $extras
    }
}
$dist = Join-Path $RootDir "src\chassis\web\dist\index.html"
if (-not (Test-Path $dist) -and (Get-Command npm -ErrorAction SilentlyContinue) -and (Test-Path (Join-Path $RootDir "web\package.json"))) {
    Write-Host "[chassis] Building Web SPA bundle..."
    npm --prefix (Join-Path $RootDir "web") install --no-audit --no-fund
    npm --prefix (Join-Path $RootDir "web") run build
}
if ($NoWizard) {
    & $ChassisBin init --workspace-only --home $ChassisHome --json
} else {
    & $ChassisBin init --chassis-home $ChassisHome
}
