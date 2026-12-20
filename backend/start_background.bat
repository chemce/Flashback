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
    echo Installation des dependances avec uv sync...
    uv sync
    if %errorlevel% neq 0 (
        echo [ERREUR] Echec de "uv sync".
        pause
        exit /b 1
    )
)

netstat -ano | findstr ":8765 " | findstr "LISTENING" >nul 2>nul
if %errorlevel% equ 0 (
    echo Flashback est deja actif sur http://127.0.0.1:8765.
    exit /b 0
)

start "" ".venv\Scripts\pythonw.exe" -c "import os, pathlib, sys, uvicorn; log=open(pathlib.Path('server.log'), 'a', encoding='utf-8', buffering=1); sys.stdout=log; sys.stderr=log; pathlib.Path('server.pid').write_text(str(os.getpid()), encoding='utf-8'); uvicorn.run('main:app', host='127.0.0.1', port=8765, use_colors=False)"

echo Flashback demarre en arriere-plan (http://127.0.0.1:8765).
echo Logs : "%~dp0server.log"
