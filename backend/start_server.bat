@echo off
setlocal
cd /d "%~dp0"
set "PATH=%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%PATH%"

echo ==================================================
echo   Flashback - Serveur Local (http://127.0.0.1:8765)
echo ==================================================
echo.

where uv >nul 2>nul
if %errorlevel% neq 0 (
    echo [ERREUR] "uv" est introuvable dans le PATH.
    echo Installez uv via PowerShell :
    echo   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    pause
    exit /b 1
)

if not exist ".venv" (
    echo Creation de l'environnement virtuel et installation des dependances...
    uv sync
    if %errorlevel% neq 0 (
        echo [ERREUR] Echec de "uv sync".
        pause
        exit /b 1
    )
)

echo Demarrage de FastAPI sur http://127.0.0.1:8765 ...
echo Appuyez sur Ctrl+C pour arreter le serveur.
echo.
uv run uvicorn main:app --host 127.0.0.1 --port 8765
if %errorlevel% neq 0 (
    echo.
    echo [ERREUR] Le serveur s'est arrete avec le code %errorlevel%.
    pause
)
