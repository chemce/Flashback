@echo off
setlocal
cd /d "%~dp0"

set "STOPPED=0"

if exist "server.pid" (
    set /p FB_PID=<server.pid
    if not "%FB_PID%"=="" (
        taskkill /PID %FB_PID% /F >nul 2>nul
        if %errorlevel% equ 0 set "STOPPED=1"
    )
    del /f /q "server.pid" >nul 2>nul
)

for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":8765 " ^| findstr "LISTENING"') do (
    taskkill /PID %%a /F >nul 2>nul
    if %errorlevel% equ 0 set "STOPPED=1"
)

if "%STOPPED%"=="1" (
    echo Serveur Flashback arrete.
) else (
    echo Aucun serveur Flashback actif trouve sur le port 8765.
)
