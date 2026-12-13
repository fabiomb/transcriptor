@echo off
chcp 65001 >nul
set "VPY=%~dp0.venv\Scripts\python.exe"

if not exist "%VPY%" (
    echo Primero ejecuta instalar.bat
    pause
    exit /b 1
)

"%VPY%" "%~dp0transcribir.py" %*
set "CODIGO=%ERRORLEVEL%"

rem Si se abrio con doble clic o arrastrando un archivo, no cerrar la ventana.
rem Para desactivar la pausa: set TRANSCRIPTOR_SIN_PAUSA=1
if defined TRANSCRIPTOR_SIN_PAUSA exit /b %CODIGO%
setlocal EnableDelayedExpansion
set "CL=!cmdcmdline!"
if /i not "!CL:/c=!"=="!CL!" pause
endlocal & exit /b %CODIGO%
