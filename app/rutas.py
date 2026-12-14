"""Ubicación de los datos de la aplicación (modelos, configuración, librerías GPU)."""
from __future__ import annotations

import os
import sys
import uuid
from functools import lru_cache
from pathlib import Path

from . import NOMBRE_APP


def es_ejecutable() -> bool:
    """True cuando corre empaquetado (PyInstaller)."""
    return bool(getattr(sys, "frozen", False))


def carpeta_programa() -> Path:
    if es_ejecutable():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def _es_escribible(carpeta: Path) -> bool:
    try:
        carpeta.mkdir(parents=True, exist_ok=True)
        prueba = carpeta / f".prueba-{uuid.uuid4().hex}"
        prueba.write_bytes(b"")
        prueba.unlink()
        return True
    except OSError:
        return False


def es_instalacion() -> bool:
    """True si el ejecutable fue instalado con el instalador (no la versión portable)."""
    return es_ejecutable() and (carpeta_programa() / "unins000.exe").exists()


@lru_cache(maxsize=1)
def carpeta_datos() -> Path:
    """
    Versión instalada: %LOCALAPPDATA%\\Transcriptor (los modelos sobreviven a
    actualizaciones y desinstalaciones).
    Versión portable o código fuente: la carpeta del programa, si se puede escribir.
    Se puede forzar con la variable de entorno TRANSCRIPTOR_DATOS.
    """
    forzada = os.environ.get("TRANSCRIPTOR_DATOS")
    if forzada:
        destino = Path(forzada).expanduser()
        destino.mkdir(parents=True, exist_ok=True)
        return destino

    programa = carpeta_programa()
    if not es_instalacion() and _es_escribible(programa):
        return programa

    base = os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_DATA_HOME") \
        or str(Path.home() / ".local" / "share")
    destino = Path(base) / NOMBRE_APP
    destino.mkdir(parents=True, exist_ok=True)
    return destino


def archivo_config() -> Path:
    return carpeta_datos() / "config.json"


def carpeta_modelos_defecto() -> Path:
    return carpeta_datos() / "modelos"


def carpeta_cuda() -> Path:
    return carpeta_datos() / "cuda"


def carpeta_gpu_parakeet() -> Path:
    """Acelerador de Parakeet para GPU NVIDIA RTX (plugin TensorRT RTX de ONNX Runtime)."""
    return carpeta_datos() / "gpu-parakeet"


def archivo_log() -> Path:
    return carpeta_datos() / "transcriptor.log"
