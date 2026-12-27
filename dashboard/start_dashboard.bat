@echo off
setlocal
cd /d "%~dp0"
if not exist "dist\index.html" (
  echo Build not found. Run npm.cmd ci and npm.cmd run build first.
  pause
  exit /b 1
)
where python >nul 2>&1
if errorlevel 1 (
  echo Python is not available on PATH.
  pause
  exit /b 1
)
start "" "http://127.0.0.1:4173/"
python -m http.server 4173 --bind 127.0.0.1 --directory dist
pause
