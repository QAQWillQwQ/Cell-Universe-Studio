$ErrorActionPreference = 'Stop'
try {
    $repo = Split-Path -Parent $PSScriptRoot
    $receipt = Join-Path $repo 'output\windows\latest.json'
    if (!(Test-Path -LiteralPath $receipt)) { throw 'Double click Build Studio Windows.cmd first.' }
    $latest = Get-Content -LiteralPath $receipt -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($latest.status -ne 'checks_passed' -or !(Test-Path -LiteralPath $latest.executable -PathType Leaf)) {
        throw 'The last checked build was moved or is missing. Build again, or open the complete app folder manually.'
    }
    Start-Process -FilePath $latest.executable -WorkingDirectory (Split-Path -Parent $latest.executable)
} catch {
    Write-Host $_ -ForegroundColor Red
    exit 1
}
