@echo off
REM ============================================================
REM Run everything — Physics-Informed Groundwater project (Windows)
REM Double-click this file, or run it from a terminal:
REM     run_all.bat
REM It starts run_all.ps1 with the execution policy bypassed.
REM ============================================================
setlocal
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_all.ps1" %*
set EXITCODE=%ERRORLEVEL%
echo.
if not "%EXITCODE%"=="0" (
  echo Run failed with exit code %EXITCODE% . Read the messages above.
) else (
  echo Script finished. The dashboard stays open in the background.
)
pause
exit /b %EXITCODE%
