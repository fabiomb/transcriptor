@echo off
set "VPYW=%~dp0.venv\Scripts\pythonw.exe"
if not exist "%VPYW%" (
    echo Primero ejecuta instalar.bat
    pause
    exit /b 1
)
start "" "%VPYW%" "%~dp0transcriptor_gui.py" %*
