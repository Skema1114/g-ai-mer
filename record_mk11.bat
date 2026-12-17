@echo off
setlocal
cd /d "%~dp0"

powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\record_mk11.ps1" %*
set "EXIT_CODE=%ERRORLEVEL%"

echo.
echo [gAImer] Gravacao encerrada (codigo %EXIT_CODE%).
pause
exit /b %EXIT_CODE%
