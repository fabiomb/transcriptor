@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

echo ============================================================
echo   Transcriptor - instalacion del entorno de desarrollo
echo ============================================================
echo.

rem --- Buscar Python 3.10 a 3.13 ---
set "PY="
for %%V in (3.12 3.11 3.13 3.10) do (
    if not defined PY (
        py -%%V -c "import sys" >nul 2>&1 && set "PY=py -%%V"
    )
)
if not defined PY (
    python -c "import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,13) else 1)" >nul 2>&1 && set "PY=python"
)
if not defined PY (
    echo [ERROR] No encontre Python 3.10, 3.11, 3.12 o 3.13.
    echo Instalalo desde https://www.python.org/downloads/ - recomendado 3.12 -
    echo y volve a ejecutar este archivo.
    goto :fin_error
)
echo Usando: %PY%

rem --- Entorno virtual ---
if not exist ".venv\Scripts\python.exe" (
    echo Creando entorno virtual en .venv ...
    %PY% -m venv .venv || goto :fin_error
)
set "VPY=.venv\Scripts\python.exe"

echo.
echo Instalando dependencias...
"%VPY%" -m pip install --upgrade pip >nul
"%VPY%" -m pip install -r requirements.txt || goto :fin_error

rem --- Librerias CUDA para GPU NVIDIA ---
rem   instalar.bat gpu  -> fuerza instalarlas
rem   instalar.bat cpu  -> no las instala
rem   sin argumento     -> las instala si detecta una GPU NVIDIA
rem   (tambien se pueden descargar desde la app: Herramientas - Modelos y GPU)
set "GPU=0"
if /i "%~1"=="gpu" set "GPU=1"
if /i not "%~1"=="cpu" if "%GPU%"=="0" (
    nvidia-smi >nul 2>&1 && set "GPU=1"
)
if "%GPU%"=="1" (
    echo.
    echo GPU NVIDIA: instalando cuBLAS, cuDNN y TensorRT RTX - puede tardar, son ~1,3 GB ...
    "%VPY%" -m pip install -r requirements-gpu.txt || echo [AVISO] No se pudieron instalar las librerias de GPU; se usara CPU.
) else (
    echo.
    echo Sin GPU NVIDIA detectada: se usara CPU.
)

echo.
echo ============================================================
echo   Listo. Abri la app con iniciar.bat
echo   Los modelos se descargan desde la app: boton "Modelos..."
echo ============================================================
pause
exit /b 0

:fin_error
echo.
echo La instalacion no se completo.
pause
exit /b 1
