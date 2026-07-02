Param(
    [string]$Version = "1.0.0",
    [string]$OutputDir = ".\portable_dist",
    [switch]$IncludeVenv
)

$ErrorActionPreference = "Stop"

$root = Resolve-Path -LiteralPath "."
$packageName = "DSEmbedded-portable-$Version"
$packageDir = Join-Path $OutputDir $packageName
$zipPath = Join-Path $OutputDir "$packageName.zip"

Write-Host "Creating portable package: $packageName"

if ($IncludeVenv -and -not (Test-Path ".\.venv\Scripts\python.exe")) {
    throw "Missing .venv while -IncludeVenv is set."
}

if (Test-Path -LiteralPath $packageDir) {
    Remove-Item -LiteralPath $packageDir -Recurse -Force
}
if (Test-Path -LiteralPath $zipPath) {
    Remove-Item -LiteralPath $zipPath -Force
}

New-Item -ItemType Directory -Path $packageDir -Force | Out-Null

$files = @(
    "streamlit_app.py",
    "requirements.txt",
    "README.md",
    "README_portable.txt",
    "start_app.bat",
    "start_app.command",
    "main.py",
    "anonymizer_cli.py",
    "varclass_cli.py",
    "CHANGELOG.md"
)

foreach ($file in $files) {
    if (Test-Path -LiteralPath $file) {
        Copy-Item -LiteralPath $file -Destination $packageDir -Force
    }
}

$dirs = @(
    "anonymizer",
    "docs",
    "examples"
)

foreach ($dir in $dirs) {
    if (Test-Path -LiteralPath $dir) {
        Copy-Item -LiteralPath $dir -Destination $packageDir -Recurse -Force
    }
}

if ($IncludeVenv -and (Test-Path -LiteralPath ".venv")) {
    Copy-Item -LiteralPath ".venv" -Destination $packageDir -Recurse -Force
}

# Remove runtime/cache artifacts from the copied environment/package.
$cleanupPatterns = @(
    "__pycache__",
    ".pytest_cache"
)

foreach ($pattern in $cleanupPatterns) {
    Get-ChildItem -LiteralPath $packageDir -Recurse -Force -Directory -Filter $pattern -ErrorAction SilentlyContinue |
        Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
}

Compress-Archive -LiteralPath $packageDir -DestinationPath $zipPath -Force

Write-Host "Portable package created:"
Write-Host "  Folder: $packageDir"
Write-Host "  ZIP:    $zipPath"
if (-not $IncludeVenv) {
    Write-Host "  Mode:   bootstrap (no prebuilt .venv included)"
}
