param(
    [Parameter(Mandatory=$true)][string]$AppFolder,
    [Parameter(Mandatory=$true)][string]$IdentityName,
    [Parameter(Mandatory=$true)][string]$Publisher,
    [Parameter(Mandatory=$true)][string]$Output,
    [string]$Version = "0.1.1.0",
    [ValidateSet("x64", "arm64")][string]$Architecture = "x64"
)
$ErrorActionPreference = "Stop"
$AppFolder = (Resolve-Path $AppFolder).Path
if (!(Test-Path (Join-Path $AppFolder "Cell Genesis Studio.exe"))) { throw "Packaged Studio executable is missing" }
if (!(Test-Path (Join-Path $AppFolder "CellGenesisWorker.exe"))) { throw "Packaged algorithm worker is missing" }
if ($Version -notmatch '^\d+\.\d+\.\d+\.\d+$') { throw "Version must have four numeric components" }
$makeAppx = Get-Command MakeAppx.exe -ErrorAction SilentlyContinue
if (!$makeAppx) { throw "Run from a Windows SDK developer shell with MakeAppx.exe available" }
$temporary = Join-Path ([IO.Path]::GetTempPath()) ("studio-msix-" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory $temporary | Out-Null
try {
    Copy-Item -Path (Join-Path $AppFolder "*") -Destination $temporary -Recurse
    $assets = Join-Path $temporary "Assets"
    New-Item -ItemType Directory $assets | Out-Null
    $icon = Join-Path $PSScriptRoot "..\..\src\celluniverse_napari_app\resources\CellGenesisStudio.png"
    Add-Type -AssemblyName System.Drawing
    $sourceImage = [Drawing.Image]::FromFile((Resolve-Path $icon))
    try {
        foreach ($item in @(@("Square44x44Logo.png",44), @("Square150x150Logo.png",150), @("StoreLogo.png",50))) {
            $bitmap = New-Object Drawing.Bitmap($item[1], $item[1])
            $graphics = [Drawing.Graphics]::FromImage($bitmap)
            try {
                $graphics.DrawImage($sourceImage, 0, 0, $item[1], $item[1])
                $bitmap.Save((Join-Path $assets $item[0]), [Drawing.Imaging.ImageFormat]::Png)
            } finally { $graphics.Dispose(); $bitmap.Dispose() }
        }
    } finally { $sourceImage.Dispose() }
    $escapedIdentity = [Security.SecurityElement]::Escape($IdentityName)
    $escapedPublisher = [Security.SecurityElement]::Escape($Publisher)
    @"
<?xml version="1.0" encoding="utf-8"?>
<Package xmlns="http://schemas.microsoft.com/appx/manifest/foundation/windows10"
 xmlns:uap="http://schemas.microsoft.com/appx/manifest/uap/windows10"
 xmlns:rescap="http://schemas.microsoft.com/appx/manifest/foundation/windows10/restrictedcapabilities"
 IgnorableNamespaces="uap rescap">
 <Identity Name="$escapedIdentity" Publisher="$escapedPublisher" Version="$Version" ProcessorArchitecture="$Architecture"/>
 <Properties><DisplayName>Cell Genesis Studio</DisplayName><PublisherDisplayName>CellUniverse</PublisherDisplayName><Logo>Assets\StoreLogo.png</Logo></Properties>
 <Dependencies><TargetDeviceFamily Name="Windows.Desktop" MinVersion="10.0.19041.0" MaxVersionTested="10.0.26100.0"/></Dependencies>
 <Resources><Resource Language="en-US"/></Resources>
 <Applications><Application Id="Studio" Executable="Cell Genesis Studio.exe" EntryPoint="Windows.FullTrustApplication">
  <uap:VisualElements DisplayName="Cell Genesis Studio" Description="3D cell review and analysis" BackgroundColor="transparent"
   Square44x44Logo="Assets\Square44x44Logo.png" Square150x150Logo="Assets\Square150x150Logo.png"/>
 </Application></Applications>
 <Capabilities><rescap:Capability Name="runFullTrust"/></Capabilities>
</Package>
"@ | Set-Content -Path (Join-Path $temporary "AppxManifest.xml") -Encoding UTF8
    & $makeAppx.Source pack /d $temporary /p $Output /o
    if ($LASTEXITCODE -ne 0) { throw "MakeAppx failed with exit code $LASTEXITCODE" }
    Write-Output "Unsigned MSIX prepared: $Output. Sign and validate it before distribution."
} finally { Remove-Item -LiteralPath $temporary -Recurse -Force }
