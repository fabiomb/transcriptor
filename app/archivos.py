"""Reconocimiento de archivos de audio/video."""
from __future__ import annotations

import os
from pathlib import Path

EXTENSIONES_AUDIO = {
    ".mp3", ".wav", ".m4a", ".flac", ".ogg", ".oga", ".opus", ".aac", ".wma", ".aiff", ".aif",
    ".amr", ".3gp", ".mp4", ".m4v", ".mkv", ".webm", ".mov", ".avi", ".wmv", ".mpeg", ".mpg", ".ts",
}


def es_audio(ruta: Path) -> bool:
    return ruta.suffix.lower() in EXTENSIONES_AUDIO


def expandir_rutas(rutas: list[str]) -> list[Path]:
    """Archivos de audio/video sueltos o dentro de carpetas (recursivo)."""
    resultado: list[Path] = []
    for texto in rutas:
        p = Path(texto)
        if p.is_dir():
            for raiz, _, archivos in os.walk(p):
                for nombre in sorted(archivos):
                    q = Path(raiz) / nombre
                    if es_audio(q):
                        resultado.append(q)
        elif p.is_file():
            resultado.append(p)   # archivo soltado explícitamente: se acepta aunque la extensión sea rara
    return resultado
