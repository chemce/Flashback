@echo off
setlocal
cd /d "%~dp0"
set "PATH=%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%PATH%"

where uv >nul 2>nul
if %errorlevel% neq 0 (
    echo [ERREUR] "uv" est introuvable dans le PATH.
    echo Installez uv dans PowerShell avec :
    echo   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    pause
    exit /b 1
)

if not exist ".venv\Scripts\pythonw.exe" (
    echo Installation de Python et des dependances avec uv sync...
    uv sync
    if %errorlevel% neq 0 (
        echo [ERREUR] Echec de "uv sync".
        pause
        exit /b 1
    )
)

start "" ".venv\Scripts\pythonw.exe" "tray_app.py"
