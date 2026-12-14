@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

rem Compila el ejecutable localmente (dist\Transcriptor) y, si Inno Setup 6 esta
rem instalado, tambien el instalador. Requiere haber ejecutado instalar.bat.

set "VPY=.venv\Scripts\python.exe"
if not exist "%VPY%" (
    echo Primero ejecuta instalar.bat
    goto :fin_error
)

echo Instalando herramientas de compilacion...
"%VPY%" -m pip install --upgrade pyinstaller pillow >nul || goto :fin_error

for /f "delims=" %%V in ('"%VPY%" -c "import app; print(app.VERSION)"') do set "VERSION=%%V"
echo Version: %VERSION%

"%VPY%" tools\generar_icono.py || goto :fin_error
"%VPY%" -m PyInstaller transcriptor.spec --noconfirm || goto :fin_error

echo.
echo Diagnostico del ejecutable:
dist\Transcriptor\transcribir.exe --diagnostico

set "ISCC=%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe"
if exist "%ISCC%" (
    echo.
    echo Generando instalador...
    "%ISCC%" /DVersion=%VERSION% installer\transcriptor.iss || goto :fin_error
) else (
    echo.
    echo Inno Setup 6 no esta instalado: se omite el instalador.
)

echo.
echo Listo: dist\Transcriptor\Transcriptor.exe
pause
exit /b 0

:fin_error
echo.
echo La compilacion no se completo.
pause
exit /b 1
