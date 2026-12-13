# Build the Windows x64 release zip: embeddable Python + the tailor_rs wheel + deps + app + web UI + Toile.bat.
# Used by .github/workflows/release.yml; runs locally too (Windows PowerShell 5.1 or pwsh):
#   .venv\Scripts\python.exe -m maturin build --release -m crates\tailor-py\Cargo.toml -o build\wheels
#   powershell -ExecutionPolicy Bypass -File scripts\package_windows.ps1 -Version 0.1.0-dev
# Output: dist\Toile-<Version>-windows-x64.zip (unzip anywhere, run Toile.bat).
param(
    [Parameter(Mandatory = $true)][string]$Version,
    [string]$Wheel = "",                       # default: the newest build\wheels\tailor_rs-*.whl
    [string]$PythonVersion = "3.11.9",         # embeddable distribution; the wheel is abi3 >= 3.11
    [string]$Python = "python",                # host Python whose pip downloads the deps (any 3.x)
    [string]$OutDir = "dist"
)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $root

if (-not $Wheel) {
    $w = Get-ChildItem "build\wheels\tailor_rs-*.whl" -ErrorAction SilentlyContinue | Sort-Object LastWriteTime | Select-Object -Last 1
    if (-not $w) { throw "no wheel in build\wheels; build it with maturin first (see the header of this script)" }
    $Wheel = $w.FullName
}
Write-Host "wheel: $Wheel"

$name = "Toile-$Version-windows-x64"
$stage = Join-Path $root "build\package\$name"
if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
New-Item -ItemType Directory -Force $stage | Out-Null

# 1. embeddable Python (cached in build\cache)
$cache = Join-Path $root "build\cache"
New-Item -ItemType Directory -Force $cache | Out-Null
$embedZip = Join-Path $cache "python-$PythonVersion-embed-amd64.zip"
if (-not (Test-Path $embedZip)) {
    Invoke-WebRequest "https://www.python.org/ftp/python/$PythonVersion/python-$PythonVersion-embed-amd64.zip" -OutFile $embedZip
}
$runtime = Join-Path $stage "runtime"
Expand-Archive $embedZip -DestinationPath $runtime

# 2. the wheel + runtime deps into runtime\Lib\site-packages (binary wheels for cp311 win_amd64, whatever the host)
$site = Join-Path $runtime "Lib\site-packages"
$pyTag = ($PythonVersion -split "\.")[0..1] -join ""
& $Python -m pip install --disable-pip-version-check --no-compile --target $site `
    --platform win_amd64 --python-version $pyTag --implementation cp --only-binary=:all: `
    $Wheel numpy fastapi "uvicorn[standard]"
if ($LASTEXITCODE -ne 0) { throw "pip install failed" }

# 3. the embeddable Python ignores PYTHONPATH; its ._pth file is the whole sys.path
$pth = Get-ChildItem (Join-Path $runtime "python*._pth") | Select-Object -First 1
$zipName = (Get-ChildItem (Join-Path $runtime "python*.zip") | Select-Object -First 1).Name
Set-Content -Path $pth.FullName -Encoding ascii -Value @($zipName, ".", "Lib\site-packages", "..\python", "import site")

# 4. app, web UI and the data the server reads at runtime (pattern / garment presets)
New-Item -ItemType Directory -Force (Join-Path $stage "python") | Out-Null
Copy-Item -Recurse "python\toile" (Join-Path $stage "python\toile")
Get-ChildItem -Recurse -Directory -Filter "__pycache__" (Join-Path $stage "python") | Remove-Item -Recurse -Force
Copy-Item -Recurse "web" (Join-Path $stage "web")
foreach ($d in @("patterns", "garments")) {
    $dst = Join-Path $stage "tests\fixtures\$d"
    New-Item -ItemType Directory -Force (Split-Path $dst) | Out-Null
    Copy-Item -Recurse "tests\fixtures\$d" $dst
}
New-Item -ItemType Directory -Force (Join-Path $stage "data") | Out-Null
foreach ($d in @("garments", "decals")) { Copy-Item -Recurse "data\$d" (Join-Path $stage "data\$d") }
Copy-Item -Recurse "docs" (Join-Path $stage "docs")
foreach ($f in @("README.md", "GARMENTS.md", "LICENSE", "NOTICE")) { Copy-Item $f $stage }

# 5. launcher
$bat = @'
@echo off
rem Toile launcher (release build). somax-char: env SOMAX_CHAR, else a "somax-char" folder next to this one.
cd /d "%~dp0"
if "%SOMAX_CHAR%"=="" if not exist "..\somax-char\jobs" (
  echo [!] somax-char not found. Put it next to this folder or set SOMAX_CHAR, e.g.
  echo     set SOMAX_CHAR=D:\path\to\somax-char
  echo     The app starts anyway, without characters.
)
if "%PORT%"=="" set PORT=8770
start "" "http://127.0.0.1:%PORT%/"
"runtime\python.exe" -m toile
pause
'@
Set-Content -Path (Join-Path $stage "Toile.bat") -Encoding ascii -Value $bat

# 6. smoke test: the packaged interpreter imports the app and the native module, and finds the data files
& (Join-Path $runtime "python.exe") -B -c "import os, tailor_rs, toile.server as s, toile.specs as g, toile.decals as d; assert os.listdir(g.GARMENT_DIR) and d.names(); print('package ok, tailor_rs', tailor_rs.version())"
if ($LASTEXITCODE -ne 0) { throw "smoke test of the packaged runtime failed" }

# 7. zip (tar = bsdtar, ships with Windows 10+; Compress-Archive of PowerShell 5.1 writes backslash entry names)
New-Item -ItemType Directory -Force $OutDir | Out-Null
$zip = Join-Path (Resolve-Path $OutDir) "$name.zip"
if (Test-Path $zip) { Remove-Item -Force $zip }
tar -a -c -f $zip -C (Split-Path $stage) $name
if ($LASTEXITCODE -ne 0) { throw "zip failed" }
Write-Host "-> $zip ($([math]::Round((Get-Item $zip).Length / 1MB, 1)) MB)"
