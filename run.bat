@echo off
rem Launcher for the Crystal Image Viewer (Windows).
rem Creates and reuses a virtual environment INSIDE this folder.
setlocal
cd /d "%~dp0"

set "VENV=.venv"
set "PY=%VENV%\Scripts\python.exe"

if not exist "%PY%" (
    echo [crystal-viewer] creating virtual environment in %VENV% ...
    where python >nul 2>nul
    if errorlevel 1 (
        echo python not found - install Python 3.10+ from python.org
        exit /b 1
    )
    python -m venv "%VENV%"
    if errorlevel 1 (echo venv creation failed & exit /b 1)
    "%PY%" -m pip install --upgrade pip >nul
    "%PY%" -m pip install -r requirements.txt
    if errorlevel 1 (echo dependency install failed & exit /b 1)
)

if "%1"=="--selftest" (
    "%PY%" selftest.py %2 %3 %4
    exit /b %errorlevel%
)
if "%1"=="--info" (
    "%PY%" -m app --info %2 %3 %4
    exit /b %errorlevel%
)
if "%1"=="--demo" (
    "%PY%" -m app --demo %2
    exit /b %errorlevel%
)
"%PY%" -m app %*
endlocal
