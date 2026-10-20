@echo off
setlocal
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\run_windows.ps1"
set "studio_result=%ERRORLEVEL%"
if not "%studio_result%"=="0" pause
exit /b %studio_result%
