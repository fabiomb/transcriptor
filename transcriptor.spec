# -*- mode: python ; coding: utf-8 -*-
"""
Empaquetado con PyInstaller (modo carpeta):
    dist/Transcriptor/Transcriptor.exe   app gráfica (sin consola)
    dist/Transcriptor/transcribir.exe    línea de comandos

Uso:  pyinstaller transcriptor.spec --noconfirm
"""
import re
import sys
from pathlib import Path

from PyInstaller.utils.hooks import (
    collect_data_files, collect_dynamic_libs, collect_submodules, copy_metadata,
)

RAIZ = Path(SPECPATH)
VERSION = re.search(r'VERSION = "([^"]+)"',
                    (RAIZ / "app" / "__init__.py").read_text(encoding="utf-8")).group(1)

# --- Datos y librerías que el análisis estático no detecta -------------------
datos = []
datos += collect_data_files("faster_whisper")      # silero_vad_v6.onnx (VAD)
datos += collect_data_files("onnx_asr")            # preprocesadores .onnx
datos += [(str(RAIZ / "LICENSE"), ".")]            # GPL 3.0
for paquete in ("onnx-asr", "faster-whisper", "ctranslate2", "onnxruntime", "av",
                "numpy", "tokenizers", "huggingface-hub", "tqdm"):
    try:
        datos += copy_metadata(paquete)             # importlib.metadata.version(...)
    except Exception:
        pass

binarios = collect_dynamic_libs("ctranslate2")
ocultos = collect_submodules("onnx_asr") + collect_submodules("faster_whisper") + ["app.motor"]

excluir = [
    "tkinter", "matplotlib", "IPython", "pytest", "pandas", "scipy", "torch", "PIL",
    "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtQuick",
    "PySide6.QtQml", "PySide6.Qt3DCore", "PySide6.QtMultimedia", "PySide6.QtPdf",
    "PySide6.QtCharts", "PySide6.QtDataVisualization", "PySide6.QtSql",
]

icono = str(RAIZ / "assets" / "transcriptor.ico")


def info_version(nombre_archivo: str, descripcion: str):
    if sys.platform != "win32":
        return None
    from PyInstaller.utils.win32.versioninfo import (
        FixedFileInfo, StringFileInfo, StringStruct, StringTable, VarFileInfo, VarStruct, VSVersionInfo,
    )
    numeros = tuple(int(x) for x in re.findall(r"\d+", VERSION)[:3])
    numeros = numeros + (0,) * (4 - len(numeros))
    return VSVersionInfo(
        ffi=FixedFileInfo(filevers=numeros, prodvers=numeros),
        kids=[
            StringFileInfo([StringTable("0C0A04B0", [
                StringStruct("CompanyName", "fabiomb"),
                StringStruct("FileDescription", descripcion),
                StringStruct("FileVersion", VERSION),
                StringStruct("InternalName", nombre_archivo),
                StringStruct("OriginalFilename", f"{nombre_archivo}.exe"),
                StringStruct("ProductName", "Transcriptor"),
                StringStruct("ProductVersion", VERSION),
                StringStruct("LegalCopyright", "fabiomb"),
            ])]),
            VarFileInfo([VarStruct("Translation", [0x0C0A, 1200])]),
        ],
    )


def analizar(script: str):
    return Analysis(
        [str(RAIZ / script)],
        pathex=[str(RAIZ)],
        binaries=binarios,
        datas=datos,
        hiddenimports=ocultos,
        excludes=excluir,
        noarchive=False,
    )


a_gui = analizar("transcriptor_gui.py")
a_cli = analizar("transcribir.py")

exe_gui = EXE(
    PYZ(a_gui.pure), a_gui.scripts, [],
    exclude_binaries=True, name="Transcriptor", console=False,
    icon=icono, version=info_version("Transcriptor", "Transcriptor - transcripción local de audio"),
    upx=False,
)
exe_cli = EXE(
    PYZ(a_cli.pure), a_cli.scripts, [],
    exclude_binaries=True, name="transcribir", console=True,
    icon=icono, version=info_version("transcribir", "Transcriptor - línea de comandos"),
    upx=False,
)

coll = COLLECT(
    exe_gui, a_gui.binaries, a_gui.datas,
    exe_cli, a_cli.binaries, a_cli.datas,
    name="Transcriptor", upx=False,
)
