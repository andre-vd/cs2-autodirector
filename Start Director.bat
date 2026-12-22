@echo off
title CS2 Auto Director
cd /d "%~dp0"

where uv >nul 2>nul
if errorlevel 1 (
  echo Installing uv ^(Python package manager, from astral.sh^)...
  powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
  set "PATH=%USERPROFILE%\.local\bin;%PATH%"
)

echo Installing / updating dependencies (the first run downloads PyTorch, ~2.5 GB)...
uv sync --frozen
if errorlevel 1 (
  echo.
  echo Setup failed - see the messages above.
  pause
  exit /b 1
)

uv run autodirector app
pause
