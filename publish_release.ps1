Param(
    [Parameter(Mandatory = $true)]
    [string]$Version,

    [Parameter(Mandatory = $true)]
    [string]$ReleaseDir,

    [string]$ExePath = "",
    [string]$Notes = "",
    [string]$ManifestFileName = "update_manifest.json"
)

$ErrorActionPreference = "Stop"

function Get-NormalizedVersion([string]$v) {
    $x = $v.Trim()
    if ($x.StartsWith("v") -or $x.StartsWith("V")) {
        return $x.Substring(1)
    }
    return $x
}

$ver = Get-NormalizedVersion $Version
if (-not $ver) { throw "Version must not be empty." }

$releasePath = (Resolve-Path -LiteralPath $ReleaseDir -ErrorAction SilentlyContinue)
if (-not $releasePath) {
    New-Item -ItemType Directory -Path $ReleaseDir -Force | Out-Null
    $releasePath = Resolve-Path -LiteralPath $ReleaseDir
}
$releasePath = $releasePath.Path

if (-not $ExePath) {
    $ExePath = ".\dist\DSEmbedded-2.0-$ver.exe"
}

if (-not (Test-Path -LiteralPath $ExePath)) {
    throw "EXE not found: $ExePath"
}

$exeFileName = "DSEmbedded-2.0-$ver.exe"
$targetExePath = Join-Path $releasePath $exeFileName
Copy-Item -LiteralPath $ExePath -Destination $targetExePath -Force

$downloadUrl = $targetExePath
$manifestPath = Join-Path $releasePath $ManifestFileName

$manifest = @{
    version = $ver
    download_url = $downloadUrl
    notes = $Notes
}

$json = $manifest | ConvertTo-Json -Depth 4
[System.IO.File]::WriteAllText($manifestPath, $json, [System.Text.Encoding]::UTF8)

Write-Host "Published release:"
Write-Host "  EXE: $targetExePath"
Write-Host "  Manifest: $manifestPath"
Write-Host "Set UPDATE_MANIFEST_SOURCE to:"
Write-Host "  $manifestPath"

