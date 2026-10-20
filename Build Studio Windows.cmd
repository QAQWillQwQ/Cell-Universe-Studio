@echo off
setlocal
cd /d "%~dp0"
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\build_windows.ps1" %*
set "studio_result=%ERRORLEVEL%"
echo.
if not "%studio_result%"=="0" echo Build failed. Keep the log shown above and send it to the developer.
pause
exit /b %studio_result%
