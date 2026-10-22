# Windows PowerShell 5.1 compatible. ASCII source also works without a UTF-8 BOM.
[CmdletBinding()]
param(
    [string]$OutputRoot = '',
    [string]$AcceptanceManifest = '',
    [string]$DatasetReadCases = '',
    [ValidateRange(1, 32)][int]$Jobs = 2,
    [switch]$NoLaunch,
    [switch]$NonInteractive
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$transcribing = $false
$buildLock = $null

function Invoke-Checked([string]$Executable, [string[]]$Arguments) {
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Command failed ($LASTEXITCODE): $Executable $($Arguments -join ' ')" }
}
function Approve-Install([string]$Description) {
    if ($NonInteractive) { throw "Missing prerequisite: $Description. Install it then run again." }
    Write-Host "$Description is missing. Installation may download several GB and request administrator approval."
    if ((Read-Host 'Install using Microsoft winget? Type YES to allow') -cne 'YES') {
        throw "Install $Description manually, then double click Build Studio Windows.cmd again."
    }
    if (!(Get-Command winget.exe -ErrorAction SilentlyContinue)) {
        throw 'winget is missing. Install Microsoft App Installer, or install the prerequisite manually.'
    }
}
function Find-Python {
    # A missing py launcher target is expected during discovery, not a setup failure.
    $ErrorActionPreference = 'Continue'
    # Only the tested build interpreter series, not Store aliases or arbitrary Conda.
    $candidates = @()
    $launcher = Get-Command py.exe -ErrorAction SilentlyContinue
    if ($launcher) {
        $found = & $launcher.Source -3.11 -I -X utf8 -c 'import sys; print(sys.executable)' 2>$null
        if ($LASTEXITCODE -eq 0 -and $found) { $candidates += [string]($found | Select-Object -Last 1) }
    }
    $candidates += (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python311\python.exe')
    $candidates += (Join-Path $env:ProgramFiles 'Python311\python.exe')
    $command = Get-Command python.exe -ErrorAction SilentlyContinue
    if ($command -and $command.Source -notlike '*\WindowsApps\*') { $candidates += $command.Source }
    foreach ($candidate in $candidates) {
        if (!(Test-Path -LiteralPath $candidate -PathType Leaf)) { continue }
        & $candidate -I -c "import platform,struct,sys; sys.exit(0 if sys.version_info[:2]==(3,11) and struct.calcsize('P')==8 and platform.machine().lower() in ('amd64','x86_64') else 1)" 2>$null
        if ($LASTEXITCODE -eq 0) { return $candidate }
    }
    return $null
}
function Find-VisualStudio {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (!(Test-Path -LiteralPath $vswhere)) { return $null }
    $found = & $vswhere -latest -version '[17.0,18.0)' -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if ($LASTEXITCODE -eq 0 -and $found) { return [string]($found | Select-Object -Last 1) }
    return $null
}
try {
    if (![Environment]::Is64BitOperatingSystem -or $env:PROCESSOR_ARCHITECTURE -ne 'AMD64') {
        throw 'Use native Windows x64 on Intel or AMD. Windows ARM64 and a 32 bit shell are not supported by this build.'
    }
    [Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
    if (!(Test-Path -LiteralPath (Join-Path $repo 'pyproject.toml'))) { throw 'Incomplete Studio checkout.' }
    if (!$OutputRoot) {
        if ($NonInteractive) { $OutputRoot = Join-Path $repo 'output\windows-builds' }
        else {
            Write-Host 'Choose a build drive with at least 20 GiB free. Short paths like D:\StudioBuild are recommended.'
            $OutputRoot = Read-Host 'Build folder (Enter = output\windows-builds in this repository)'
            if (!$OutputRoot) { $OutputRoot = Join-Path $repo 'output\windows-builds' }
        }
    }
    $OutputRoot = [IO.Path]::GetFullPath($OutputRoot)
    $repoFull = [IO.Path]::GetFullPath($repo).TrimEnd('\')
    if ($OutputRoot.TrimEnd('\') -eq $repoFull -or $repoFull.StartsWith($OutputRoot.TrimEnd('\') + '\', [StringComparison]::OrdinalIgnoreCase)) {
        throw 'Choose a dedicated build folder, not the repository root or its parent.'
    }
    foreach ($protected in @('Dist','src','native','algorithms','scripts','tests','packaging','.git')) {
        $protectedPath = Join-Path $repoFull $protected
        if ($OutputRoot.TrimEnd('\') -eq $protectedPath -or $OutputRoot.StartsWith($protectedPath + '\', [StringComparison]::OrdinalIgnoreCase)) {
            throw 'Do not place build tools in source folders or Dist.'
        }
    }
    $drive = [IO.DriveInfo]::new([IO.Path]::GetPathRoot($OutputRoot))
    if ($drive.AvailableFreeSpace -lt 20GB) { throw 'At least 20 GiB free is required on the build drive. First setup may need more, plus Visual Studio space on C:.' }
    New-Item -ItemType Directory -Force -Path $OutputRoot | Out-Null
    $lockDirectory = Join-Path $repo 'output\windows'
    New-Item -ItemType Directory -Force -Path $lockDirectory | Out-Null
    try {
        $buildLock = [IO.File]::Open((Join-Path $lockDirectory 'build.lock'), [IO.FileMode]::OpenOrCreate, [IO.FileAccess]::ReadWrite, [IO.FileShare]::None)
    } catch {
        throw 'Another Studio build may be running in this checkout. Wait for it to finish; do not run two builds together.'
    }
    $log = Join-Path $OutputRoot ('setup-' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '-' + [Guid]::NewGuid().ToString('N').Substring(0,8) + '.log')
    Start-Transcript -LiteralPath $log | Out-Null
    $transcribing = $true
    Write-Host "Setup log: $log"
    # Process only. Do not modify the user's global Python or Qt settings.
    foreach ($name in @('PYTHONHOME','PYTHONPATH','PYTHONOPTIMIZE','QT_PLUGIN_PATH','QT_QPA_PLATFORM_PLUGIN_PATH','QT_QPA_PLATFORM')) {
        [Environment]::SetEnvironmentVariable($name, $null, 'Process')
    }
    $env:PYTHONNOUSERSITE = '1'
    $env:PYTHONUTF8 = '1'
    $env:PIP_DISABLE_PIP_VERSION_CHECK = '1'
    $env:VCPKG_DISABLE_METRICS = '1'
    foreach ($folder in @('temp','cache\pip','cache\vcpkg-downloads','cache\vcpkg-binaries')) {
        New-Item -ItemType Directory -Force -Path (Join-Path $OutputRoot $folder) | Out-Null
    }
    $env:TEMP = Join-Path $OutputRoot 'temp'
    $env:TMP = $env:TEMP
    $env:TMPDIR = $env:TEMP
    $env:PIP_CACHE_DIR = Join-Path $OutputRoot 'cache\pip'
    $env:VCPKG_DOWNLOADS = Join-Path $OutputRoot 'cache\vcpkg-downloads'
    $env:VCPKG_DEFAULT_BINARY_CACHE = Join-Path $OutputRoot 'cache\vcpkg-binaries'

    $python = Find-Python
    if (!$python) {
        Approve-Install 'Python 3.11 x64 (https://www.python.org/downloads/windows/)'
        Invoke-Checked 'winget.exe' @('install','--exact','--id','Python.Python.3.11','--architecture','x64','--scope','user','--source','winget','--accept-source-agreements','--accept-package-agreements')
        $python = Find-Python
        if (!$python) { throw 'Python install finished but Python 3.11 x64 is not available. Reopen this script after installation.' }
    }
    # Fail before large dependency downloads when Windows still enforces MAX_PATH.
    Invoke-Checked $python @('-I','-X','utf8',(Join-Path $PSScriptRoot 'build_windows.py'),'--check-paths','--output-root',$OutputRoot)
    $visualStudio = Find-VisualStudio
    if (!$visualStudio) {
        Approve-Install 'Visual Studio 2022 C++ Build Tools and Windows SDK (https://visualstudio.microsoft.com/downloads/)'
        Invoke-Checked 'winget.exe' @('install','--exact','--id','Microsoft.VisualStudio.2022.BuildTools','--source','winget','--accept-source-agreements','--accept-package-agreements','--override','--wait --passive --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended')
        $visualStudio = Find-VisualStudio
        if (!$visualStudio) { throw 'C++ tools are not ready. Finish the Visual Studio installer, restart Windows if requested, then run again.' }
    }
    Write-Host "Python: $python"
    Write-Host "C++ tools: $visualStudio"
    $git = Get-Command git.exe -ErrorAction SilentlyContinue
    if (!$git) { throw 'Git is missing. Install Git for Windows, pull this repository, then reopen this script.' }
    $venv = Join-Path $OutputRoot 'venv311'
    if (!(Test-Path -LiteralPath (Join-Path $venv 'Scripts\python.exe'))) {
        Invoke-Checked $python @('-I','-m','venv',$venv)
    }
    $buildPython = Join-Path $venv 'Scripts\python.exe'
    Invoke-Checked $buildPython @('-I','-c',"import platform,struct,sys; assert sys.version_info[:2]==(3,11) and struct.calcsize('P')==8 and platform.machine().lower() in ('amd64','x86_64')")
    $env:PATH = (Join-Path $venv 'Scripts') + ';' + $env:PATH
    Write-Host '[1/4] Installing isolated Python dependencies (CPU Torch, no CUDA).'
    Invoke-Checked $buildPython @('-m','pip','install','--upgrade','pip')
    Invoke-Checked $buildPython @('-m','pip','install','torch>=2.5,<3','--index-url','https://download.pytorch.org/whl/cpu')
    Invoke-Checked $buildPython @('-m','pip','install','-e',($repo + '[g2,packaging]'),'cmake>=3.27,<4','ninja>=1.11,<2','pytest>=8,<9')
    Write-Host '[2/4] Preparing official Microsoft vcpkg and OpenCV. First build may take a long time.'
    $vcpkg = Join-Path $OutputRoot 'tools\vcpkg'
    if (!(Test-Path -LiteralPath $vcpkg)) {
        Invoke-Checked $git.Source @('clone','--depth','1','https://github.com/microsoft/vcpkg.git',$vcpkg)
    }
    # Never pull or reset an existing tools checkout; record its exact revision.
    if (!(Test-Path -LiteralPath (Join-Path $vcpkg '.git'))) { throw 'Existing tools\vcpkg is not a Git checkout. Choose another build folder.' }
    if (!(Test-Path -LiteralPath (Join-Path $vcpkg 'vcpkg.exe'))) {
        Invoke-Checked (Join-Path $vcpkg 'bootstrap-vcpkg.bat') @('-disableMetrics')
    }
    $env:VCPKG_ROOT = $vcpkg
    $env:VCPKG_VISUAL_STUDIO_PATH = $visualStudio
    Invoke-Checked (Join-Path $vcpkg 'vcpkg.exe') @('install','opencv4[core,tiff]:x64-windows','--disable-metrics')
    $env:PATH = (Join-Path $vcpkg 'installed\x64-windows\bin') + ';' + $env:PATH
    Write-Host '[3/4] Building native backend and full standalone app; logs show every step.'
    $buildArguments = @('-B',(Join-Path $repo 'scripts\build_windows.py'),'--output-root',$OutputRoot,'--vcpkg-root',$vcpkg,'--visual-studio',$visualStudio,'--jobs',[string]$Jobs)
    if ($AcceptanceManifest) { $buildArguments += @('--acceptance-manifest',[IO.Path]::GetFullPath($AcceptanceManifest)) }
    if ($DatasetReadCases) { $buildArguments += @('--dataset-cases',[IO.Path]::GetFullPath($DatasetReadCases)) }
    Invoke-Checked $buildPython $buildArguments
    Write-Host '[4/4] Build checks passed. Windows scientific and normal GUI acceptance still need your testing.' -ForegroundColor Green
    if (!$NoLaunch -and !$NonInteractive -and (Read-Host 'Open the new app? [Y/n]') -notmatch '^[Nn]') {
        & (Join-Path $PSScriptRoot 'run_windows.ps1')
        if ($LASTEXITCODE -ne 0) { throw 'App launch failed. The checked build is still on disk.' }
    }
} catch {
    Write-Host $_ -ForegroundColor Red
    if ($log) { Write-Host "Please send this log: $log" }
    exit 1
} finally {
    if ($transcribing) { Stop-Transcript | Out-Null }
    if ($null -ne $buildLock) { $buildLock.Dispose() }
}
