param(
    [Parameter(Mandatory=$true)][string]$AppFolder,
    [Parameter(Mandatory=$true)][string]$IdentityName,
    [Parameter(Mandatory=$true)][string]$Publisher,
    [Parameter(Mandatory=$true)][string]$PublisherDisplayName,
    [Parameter(Mandatory=$true)][string]$Output,
    [Parameter(Mandatory=$true)][string]$MaxVersionTested,
    [string]$MinimumWindowsVersion = "10.0.19041.0",
    [string]$Version = "0.1.1.0",
    [ValidateSet("x64", "arm64")][string]$Architecture = "x64"
)
$ErrorActionPreference = "Stop"
$AppFolder = (Resolve-Path $AppFolder).Path
if ($IdentityName -notmatch '^[A-Za-z0-9][A-Za-z0-9.-]{1,48}[A-Za-z0-9]$' -or $IdentityName -match 'YOUR[_. -]|RESERVED_IDENTITY') {
    throw "Use the real 3 to 50 character Partner Center identity, not a placeholder"
}
if ($Publisher -notmatch '(^|,)\s*CN=' -or $Publisher -match 'YOUR[_ -]|YOUR_PUBLISHER') { throw "Use the real publisher distinguished name from your certificate or Partner Center" }
try { $null = New-Object System.Security.Cryptography.X509Certificates.X500DistinguishedName($Publisher) }
catch { throw "Publisher is not a valid X.500 distinguished name" }
if ([string]::IsNullOrWhiteSpace($PublisherDisplayName) -or $PublisherDisplayName -match 'YOUR[_ -]') { throw "Use your real publisher display name" }
if ($Version -notmatch '^\d+\.\d+\.\d+\.\d+$' -or @($Version.Split('.') | Where-Object { [double]$_ -gt 65535 }).Count -gt 0) {
    throw "Version must contain four integers from 0 through 65535"
}
foreach ($windowsVersion in @($MinimumWindowsVersion, $MaxVersionTested)) {
    if ($windowsVersion -notmatch '^10\.0\.\d+\.\d+$' -or @($windowsVersion.Split('.') | Where-Object { [double]$_ -gt 65535 }).Count -gt 0) {
        throw "Windows versions must be real 10.0.build.revision values with each component at most 65535"
    }
}
if ([version]$MaxVersionTested -lt [version]$MinimumWindowsVersion) { throw "MaxVersionTested must not precede minimum Windows version" }
function Assert-PeArchitecture([string]$Path) {
    if (!(Test-Path -LiteralPath $Path -PathType Leaf)) { throw "Required packaged executable is missing: $Path" }
    $stream = [IO.File]::OpenRead($Path)
    $reader = New-Object IO.BinaryReader($stream)
    try {
        if ($stream.Length -lt 64 -or $reader.ReadUInt16() -ne 0x5A4D) { throw "Not a Windows PE executable: $Path" }
        $stream.Position = 60
        $offset = $reader.ReadUInt32()
        if ($offset -gt ($stream.Length - 6)) { throw "Invalid Windows PE offset: $Path" }
        $stream.Position = $offset
        if ($reader.ReadUInt32() -ne 0x00004550) { throw "Invalid Windows PE signature: $Path" }
        $expected = if ($Architecture -eq "x64") { 0x8664 } else { 0xAA64 }
        if ($reader.ReadUInt16() -ne $expected) { throw "Executable architecture does not match $Architecture`: $Path" }
    } finally { $reader.Dispose(); $stream.Dispose() }
}
Assert-PeArchitecture (Join-Path $AppFolder "Cell Universe Studio.exe")
Assert-PeArchitecture (Join-Path $AppFolder "CellGenesisWorker.exe")
$native = Join-Path $AppFolder "_internal\algorithms\CellLumen\build"
Assert-PeArchitecture (Join-Path $native "celluniverse.exe")
Assert-PeArchitecture (Join-Path $native "standalone_candidate_ledger_audit.exe")
if (!(Test-Path -LiteralPath (Join-Path $AppFolder "_internal\python_dependencies.json") -PathType Leaf)) {
    throw "Finalize the standalone candidate and its dependency inventory before making MSIX"
}
$links = @(Get-ChildItem -LiteralPath $AppFolder -Force -Recurse | Where-Object { $_.Attributes -band [IO.FileAttributes]::ReparsePoint })
if ($links.Count) { throw "Application has reparse points; package a complete self contained directory, not external links" }
$Output = [IO.Path]::GetFullPath($Output)
if (Test-Path -LiteralPath $Output) { throw "Output already exists; choose a new MSIX filename" }
$appPrefix = $AppFolder.TrimEnd([IO.Path]::DirectorySeparatorChar) + [IO.Path]::DirectorySeparatorChar
if ($Output.StartsWith($appPrefix, [StringComparison]::OrdinalIgnoreCase)) { throw "MSIX output must be outside the application" }
$outputParent = Split-Path -Parent $Output
New-Item -ItemType Directory -Force -Path $outputParent | Out-Null
$makeAppx = Get-Command MakeAppx.exe -ErrorAction SilentlyContinue
if (!$makeAppx) { throw "Run from a Windows SDK developer shell with MakeAppx.exe available" }
# Keep the large staging copy on the requested output drive, not system TEMP.
$temporary = Join-Path $outputParent ("studio-msix-" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory $temporary | Out-Null
try {
    Get-ChildItem -LiteralPath $AppFolder -Force | Copy-Item -Destination $temporary -Recurse -Force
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
    $escapedPublisherDisplayName = [Security.SecurityElement]::Escape($PublisherDisplayName)
    @"
<?xml version="1.0" encoding="utf-8"?>
<Package xmlns="http://schemas.microsoft.com/appx/manifest/foundation/windows10"
 xmlns:uap="http://schemas.microsoft.com/appx/manifest/uap/windows10"
 xmlns:rescap="http://schemas.microsoft.com/appx/manifest/foundation/windows10/restrictedcapabilities"
 IgnorableNamespaces="uap rescap">
 <Identity Name="$escapedIdentity" Publisher="$escapedPublisher" Version="$Version" ProcessorArchitecture="$Architecture"/>
 <Properties><DisplayName>Cell Universe Studio</DisplayName><PublisherDisplayName>$escapedPublisherDisplayName</PublisherDisplayName><Logo>Assets\StoreLogo.png</Logo></Properties>
 <Dependencies><TargetDeviceFamily Name="Windows.Desktop" MinVersion="$MinimumWindowsVersion" MaxVersionTested="$MaxVersionTested"/></Dependencies>
 <Resources><Resource Language="en-US"/></Resources>
 <Applications><Application Id="Studio" Executable="Cell Universe Studio.exe" EntryPoint="Windows.FullTrustApplication">
  <uap:VisualElements DisplayName="Cell Universe Studio" Description="3D cell review and analysis" BackgroundColor="transparent"
   Square44x44Logo="Assets\Square44x44Logo.png" Square150x150Logo="Assets\Square150x150Logo.png"/>
 </Application></Applications>
 <Capabilities><rescap:Capability Name="runFullTrust"/></Capabilities>
</Package>
"@ | Set-Content -Path (Join-Path $temporary "AppxManifest.xml") -Encoding UTF8
    & $makeAppx.Source pack /d $temporary /p $Output
    if ($LASTEXITCODE -ne 0) { throw "MakeAppx failed with exit code $LASTEXITCODE" }
    Write-Output "Unsigned MSIX prepared: $Output. Sign and validate it before distribution."
} finally { Remove-Item -LiteralPath $temporary -Recurse -Force }
