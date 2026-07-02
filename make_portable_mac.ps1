Param(
    [string]$Version = "1.0.0",
    [string]$OutputDir = ".\portable_dist"
)

$ErrorActionPreference = "Stop"

$packageName = "DSEmbedded-portable-mac-$Version"
$packageDir = Join-Path $OutputDir $packageName
$zipPath = Join-Path $OutputDir "$packageName.zip"

Write-Host "Creating macOS portable package: $packageName"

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

$cleanupPatterns = @(
    "__pycache__",
    ".pytest_cache"
)

foreach ($pattern in $cleanupPatterns) {
    Get-ChildItem -LiteralPath $packageDir -Recurse -Force -Directory -Filter $pattern -ErrorAction SilentlyContinue |
        Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
}

Compress-Archive -LiteralPath $packageDir -DestinationPath $zipPath -Force

Write-Host "macOS portable package created:"
Write-Host "  Folder: $packageDir"
Write-Host "  ZIP:    $zipPath"
Write-Host "  Mode:   bootstrap (no prebuilt .venv included)"

