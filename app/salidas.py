"""Segmentos transcriptos y escritura de archivos de salida."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Segmento:
    inicio: float
    fin: float
    texto: str
    avg_logprob: float = 0.0
    no_speech_prob: float = 0.0
    palabras: list = field(default_factory=list)   # [(inicio, fin, palabra, prob)]

    @classmethod
    def desde_whisper(cls, s) -> "Segmento":
        palabras = []
        for w in getattr(s, "words", None) or []:
            palabras.append((float(w.start), float(w.end), str(w.word), float(w.probability)))
        return cls(float(s.start), float(s.end), s.text.strip(),
                   float(s.avg_logprob), float(s.no_speech_prob), palabras)


@dataclass
class InfoAudio:
    idioma: str
    probabilidad: float
    duracion: float


def marca_tiempo(segundos: float, separador: str = ",") -> str:
    ms = int(round(max(segundos, 0) * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{separador}{ms:03d}"


def marca_corta(segundos: float) -> str:
    total = int(max(segundos, 0))
    m, s = divmod(total, 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def _con_texto(segmentos):
    return [s for s in segmentos if s.texto.strip()]


def texto_plano(segmentos, pausa_parrafo: float = 2.0) -> str:
    parrafos: list[list[str]] = [[]]
    fin_anterior = None
    for s in _con_texto(segmentos):
        if fin_anterior is not None and s.inicio - fin_anterior >= pausa_parrafo and parrafos[-1]:
            parrafos.append([])
        parrafos[-1].append(s.texto.strip())
        fin_anterior = s.fin
    return "\n\n".join(" ".join(p) for p in parrafos if p) + "\n"


def texto_con_tiempos(segmentos) -> str:
    return "\n".join(f"[{marca_corta(s.inicio)}] {s.texto.strip()}" for s in _con_texto(segmentos)) + "\n"


def texto_srt(segmentos) -> str:
    bloques = []
    for n, s in enumerate(_con_texto(segmentos), 1):
        bloques.append(f"{n}\n{marca_tiempo(s.inicio)} --> {marca_tiempo(s.fin)}\n{s.texto.strip()}\n")
    return "\n".join(bloques)


def texto_vtt(segmentos) -> str:
    lineas = ["WEBVTT", ""]
    for s in _con_texto(segmentos):
        lineas += [f"{marca_tiempo(s.inicio, '.')} --> {marca_tiempo(s.fin, '.')}", s.texto.strip(), ""]
    return "\n".join(lineas)


def texto_json(segmentos, info: InfoAudio, audio: Path, modelo: str) -> str:
    datos = {
        "archivo": str(audio),
        "modelo": modelo,
        "idioma": info.idioma or None,
        "probabilidad_idioma": round(info.probabilidad, 4) if info.idioma else None,
        "duracion": round(info.duracion, 3),
        "segmentos": [],
    }
    for n, s in enumerate(segmentos, 1):
        item = {
            "id": n,
            "inicio": round(s.inicio, 3),
            "fin": round(s.fin, 3),
            "texto": s.texto.strip(),
            "avg_logprob": round(s.avg_logprob, 4),
            "no_speech_prob": round(s.no_speech_prob, 4),
        }
        if s.palabras:
            item["palabras"] = [
                {"inicio": round(a, 3), "fin": round(b, 3), "palabra": w, "probabilidad": round(p, 4)}
                for a, b, w, p in s.palabras
            ]
        datos["segmentos"].append(item)
    return json.dumps(datos, ensure_ascii=False, indent=2) + "\n"


def guardar(segmentos, info: InfoAudio, audio: Path, carpeta_salida: Path,
            formatos, modelo: str, pausa_parrafo: float = 2.0) -> list[Path]:
    audio = Path(audio)
    carpeta_salida = Path(carpeta_salida)
    carpeta_salida.mkdir(parents=True, exist_ok=True)
    generadores = {
        "txt": lambda: texto_plano(segmentos, pausa_parrafo),
        "srt": lambda: texto_srt(segmentos),
        "vtt": lambda: texto_vtt(segmentos),
        "json": lambda: texto_json(segmentos, info, audio, modelo),
    }
    escritos = []
    for fmt in formatos:
        destino = carpeta_salida / f"{audio.stem}.{fmt}"
        tmp = destino.with_name(destino.name + ".tmp")
        tmp.write_text(generadores[fmt](), encoding="utf-8")
        tmp.replace(destino)
        escritos.append(destino)
    return escritos
