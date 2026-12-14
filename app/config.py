"""Preferencias persistentes del usuario."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from . import rutas

FORMATOS_VALIDOS = ("txt", "srt", "vtt", "json")


@dataclass
class Config:
    modelo: str = "parakeet-v3"
    idioma: str = ""                  # "" = detección automática
    dispositivo: str = "auto"         # auto | cuda | cpu
    precision: str = "auto"           # auto | float32 | float16 | int8_float16 | int8
    formatos: list = field(default_factory=lambda: ["txt", "srt"])
    salida_modo: str = "junto"        # junto | carpeta
    salida_carpeta: str = ""
    prompt: str = ""
    beam: int = 5
    vad: bool = True
    contexto: bool = True
    palabras: bool = False
    pausa_parrafo: float = 2.0
    carpeta_modelos: str = ""         # "" = carpeta por defecto
    mostrar_tiempos: bool = True
    ultima_carpeta: str = ""
    geometria: str = ""

    # ------------------------------------------------------------------ #
    def carpeta_modelos_efectiva(self) -> Path:
        if self.carpeta_modelos:
            return Path(self.carpeta_modelos)
        return rutas.carpeta_modelos_defecto()

    @classmethod
    def cargar(cls, ruta: Path | None = None) -> "Config":
        ruta = ruta or rutas.archivo_config()
        cfg = cls()
        try:
            datos = json.loads(ruta.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return cfg
        validos = {f.name: f for f in fields(cls)}
        for clave, valor in datos.items():
            if clave not in validos:
                continue
            actual = getattr(cfg, clave)
            # Solo aceptar valores del mismo tipo que el por defecto.
            if isinstance(actual, bool) and not isinstance(valor, bool):
                continue
            if isinstance(actual, (int, float)) and not isinstance(actual, bool) \
                    and not isinstance(valor, (int, float)):
                continue
            if isinstance(actual, (str, list)) and not isinstance(valor, type(actual)):
                continue
            setattr(cfg, clave, valor)
        cfg.formatos = [f for f in cfg.formatos if f in FORMATOS_VALIDOS] or ["txt"]
        if cfg.dispositivo not in ("auto", "cuda", "cpu"):
            cfg.dispositivo = "auto"
        if cfg.salida_modo not in ("junto", "carpeta"):
            cfg.salida_modo = "junto"
        cfg.beam = max(1, min(10, int(cfg.beam)))
        return cfg

    def guardar(self, ruta: Path | None = None) -> None:
        ruta = ruta or rutas.archivo_config()
        try:
            ruta.parent.mkdir(parents=True, exist_ok=True)
            tmp = ruta.with_suffix(".tmp")
            tmp.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(ruta)
        except OSError:
            pass
