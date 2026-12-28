[CmdletBinding()]
param(
    [string]$ChassisHome = $(if ($env:CHASSIS_HOME) { $env:CHASSIS_HOME } else { Join-Path $HOME ".local\share\chassis" }),
    [switch]$NoWizard,
    [switch]$NoHf
)
$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $PSBoundParameters.ContainsKey("ChassisHome") -and -not $env:CHASSIS_HOME) {
    $pointer = Join-Path $RootDir ".chassis-home"
    if (Test-Path $pointer) {
        $line = Get-Content $pointer | Where-Object { $_ -match '\S' -and $_ -notmatch '^\s*#' } | Select-Object -First 1
        if ($line) {
            $line = $line.Trim()
            if ($line.StartsWith("~")) { $line = $HOME + $line.Substring(1) }
            if (-not [System.IO.Path]::IsPathRooted($line)) { $line = Join-Path $RootDir $line }
            $ChassisHome = $line
        }
    }
}
$VenvDir = Join-Path $RootDir ".venv"
$ChassisBin = Join-Path $VenvDir "Scripts\chassis.exe"
New-Item -ItemType Directory -Force -Path $ChassisHome | Out-Null
$ChassisHome = (Resolve-Path -LiteralPath $ChassisHome).Path
$env:CHASSIS_HOME = $ChassisHome
$env:UV_PYTHON_INSTALL_DIR = Join-Path $ChassisHome "data\python"
$env:UV_CACHE_DIR = Join-Path $ChassisHome "data\cache\uv"
$env:HF_HOME = Join-Path $ChassisHome "data\cache\hf"
$env:HF_HUB_CACHE = Join-Path $env:HF_HOME "hub"
$env:NPM_CONFIG_CACHE = Join-Path $ChassisHome "data\cache\npm"
$env:npm_config_cache = $env:NPM_CONFIG_CACHE
$env:XDG_CACHE_HOME = Join-Path $ChassisHome "data\cache\xdg"
New-Item -ItemType Directory -Force -Path $env:UV_PYTHON_INSTALL_DIR, $env:UV_CACHE_DIR, $env:HF_HOME, $env:HF_HUB_CACHE, $env:NPM_CONFIG_CACHE, $env:XDG_CACHE_HOME | Out-Null
Set-Content -Path (Join-Path $RootDir ".chassis-home") -Value $ChassisHome -Encoding utf8
Set-Content -Path (Join-Path $RootDir "chassis.ps1") -Encoding utf8 -Value @'
[CmdletBinding()]
param([Parameter(ValueFromRemainingArguments = $true)][string[]]$ChassisArgs)
$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $env:CHASSIS_HOME) {
    $pointer = Join-Path $RootDir ".chassis-home"
    if (Test-Path $pointer) {
        $line = Get-Content $pointer | Where-Object { $_ -match '\S' -and $_ -notmatch '^\s*#' } | Select-Object -First 1
        if ($line) {
            $line = $line.Trim()
            if ($line.StartsWith("~")) { $line = $HOME + $line.Substring(1) }
            if (-not [System.IO.Path]::IsPathRooted($line)) { $line = Join-Path $RootDir $line }
            $env:CHASSIS_HOME = $line
        }
    }
}
if (-not $env:CHASSIS_HOME) { $env:CHASSIS_HOME = Join-Path $HOME ".local\share\chassis" }
$env:UV_PYTHON_INSTALL_DIR = Join-Path $env:CHASSIS_HOME "data\python"
$env:UV_CACHE_DIR = Join-Path $env:CHASSIS_HOME "data\cache\uv"
$env:HF_HOME = Join-Path $env:CHASSIS_HOME "data\cache\hf"
$env:HF_HUB_CACHE = Join-Path $env:HF_HOME "hub"
$env:NPM_CONFIG_CACHE = Join-Path $env:CHASSIS_HOME "data\cache\npm"
$env:npm_config_cache = $env:NPM_CONFIG_CACHE
$env:XDG_CACHE_HOME = Join-Path $env:CHASSIS_HOME "data\cache\xdg"
New-Item -ItemType Directory -Force -Path $env:UV_PYTHON_INSTALL_DIR, $env:UV_CACHE_DIR, $env:HF_HOME, $env:HF_HUB_CACHE, $env:NPM_CONFIG_CACHE, $env:XDG_CACHE_HOME | Out-Null
& (Join-Path $RootDir ".venv\Scripts\chassis.exe") @ChassisArgs
exit $LASTEXITCODE
'@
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
    & $ChassisBin init --workspace-only --chassis-home $ChassisHome --json
} else {
    & $ChassisBin init --chassis-home $ChassisHome
}
