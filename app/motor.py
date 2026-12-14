"""
Motor de transcripción. Se usa:
- en proceso aparte desde la GUI (proceso_hijo): permite cancelar en cualquier
  momento y aísla posibles cierres de las librerías nativas (GPU);
- directamente desde la línea de comandos (ejecutar).

Dos motores:
- Whisper (faster-whisper / CTranslate2);
- Parakeet v3 (NVIDIA, vía onnx-asr / ONNX Runtime). El audio se corta en tramos
  de voz con el VAD Silero de faster-whisper y luego se divide en frases usando
  las marcas de tiempo por token.
"""
from __future__ import annotations

import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

from . import entorno, salidas

Emitir = Callable[..., None]   # emitir(tipo, **datos)

MUESTREO = 16_000
NOMBRE_ONNX_PARAKEET = "nemo-parakeet-tdt-0.6b-v3"


@dataclass
class Trabajo:
    archivos: list
    carpeta_modelo: str
    nombre_modelo: str
    motor: str = "whisper"            # whisper | parakeet
    cuantizacion: str = ""            # Parakeet: "int8" o "" (fp32)
    dispositivo: str = "auto"
    precision: str = "auto"
    idioma: str = ""
    formatos: list = field(default_factory=lambda: ["txt", "srt"])
    carpeta_salida: str = ""          # "" = junto al audio
    prompt: str = ""
    beam: int = 5
    vad: bool = True
    contexto: bool = True
    palabras: bool = False
    pausa_parrafo: float = 2.0
    carpeta_cuda: str = ""

    def a_dict(self) -> dict:
        return asdict(self)


# =========================================================================== #
# Whisper
# =========================================================================== #
def _intentos_precision(dispositivo: str, precision: str) -> list[tuple[str, str]]:
    if dispositivo == "cuda":
        if precision != "auto":
            return [("cuda", precision), ("cpu", "int8")]
        return [("cuda", "float16"), ("cuda", "int8_float16"), ("cuda", "int8"), ("cpu", "int8")]
    cpu = "int8" if precision in ("auto", "float16", "int8_float16") else precision
    return [("cpu", cpu)]


class MotorWhisper:
    def __init__(self, t: Trabajo, emitir: Emitir):
        self.t, self.emitir = t, emitir
        self.modelo = None
        self.dispositivo = "cpu"

    def cargar(self) -> None:
        cuda = Path(self.t.carpeta_cuda) if self.t.carpeta_cuda else None
        dispositivo, aviso = entorno.resolver_dispositivo(self.t.dispositivo, cuda)
        if aviso:
            self.emitir("aviso", texto=aviso)
        self._cargar(dispositivo, self.t.precision)

    def _cargar(self, dispositivo: str, precision: str) -> None:
        import os
        from faster_whisper import WhisperModel

        ultimo_error = None
        for disp, compute in _intentos_precision(dispositivo, precision):
            try:
                self.emitir("estado", texto=f"Cargando Whisper en {disp.upper()} ({compute})…")
                self.modelo = WhisperModel(
                    self.t.carpeta_modelo, device=disp, compute_type=compute,
                    cpu_threads=(os.cpu_count() or 4) if disp == "cpu" else 0,
                )
                self.dispositivo = disp
                self.emitir("modelo", dispositivo=disp, precision=compute)
                return
            except Exception as e:  # tipo de cálculo no soportado, falta de memoria, etc.
                ultimo_error = e
                self.emitir("aviso", texto=f"No se pudo cargar en {disp.upper()} ({compute}): {e}")
        raise RuntimeError(f"No se pudo cargar el modelo: {ultimo_error}")

    def pasar_a_cpu(self, error: Exception) -> bool:
        if self.dispositivo == "cpu":
            return False
        self.emitir("aviso", texto=f"Falló la GPU ({error}). Reintentando en CPU…")
        self._cargar("cpu", "auto")
        return True

    def transcribir(self, ruta: Path, indice: int):
        t = self.t
        inicio = time.time()
        segmentos_iter, info = self.modelo.transcribe(
            str(ruta),
            language=t.idioma or None,
            task="transcribe",                       # nunca traducir
            beam_size=t.beam,
            vad_filter=t.vad,
            vad_parameters={"min_silence_duration_ms": 500},
            condition_on_previous_text=t.contexto,
            initial_prompt=t.prompt or None,
            word_timestamps=t.palabras,
        )
        datos = salidas.InfoAudio(info.language, float(info.language_probability), float(info.duration))
        self.emitir("info", indice=indice, idioma=datos.idioma, probabilidad=datos.probabilidad,
                    duracion=datos.duracion)
        lista = []
        for s in segmentos_iter:
            seg = salidas.Segmento.desde_whisper(s)
            lista.append(seg)
            self.emitir("segmento", indice=indice, inicio=seg.inicio, fin=seg.fin, texto=seg.texto,
                        transcurrido=time.time() - inicio)
        return lista, datos, time.time() - inicio


# =========================================================================== #
# Parakeet v3 (onnx-asr)
# =========================================================================== #
FINALES_FRASE = (".", "?", "!", "…", "。", "？", "！")
PAUSAS = (",", ";", ":")


def dividir_en_frases(base: float, fin_tramo: float, res, palabras: bool = False,
                      max_dur: float = 8.0, min_dur: float = 1.0) -> list[salidas.Segmento]:
    """
    Divide el resultado de un tramo de voz en frases usando las marcas por token.
    `res` tiene: text, tokens (con espacio inicial en comienzo de palabra),
    timestamps (inicio de cada token, relativo al tramo), end_timestamps y logprobs (opcionales).
    """
    tokens = list(res.tokens or [])
    ts = list(res.timestamps or [])
    n = len(tokens)
    if not n or len(ts) != n:
        texto = (res.text or "").strip()
        return [salidas.Segmento(base, fin_tramo, texto)] if texto else []
    fines = list(res.end_timestamps) if res.end_timestamps and len(res.end_timestamps) == n else None
    logprobs = list(res.logprobs) if res.logprobs and len(res.logprobs) == n else None

    def fin_token(i: int) -> float:
        if fines:
            return min(base + fines[i], fin_tramo)
        if i + 1 < n:
            return base + ts[i + 1]
        return fin_tramo

    def agrupar_palabras(a: int, b: int) -> list:
        grupos, actual = [], []
        for i in range(a, b + 1):
            if actual and tokens[i].startswith(" "):
                grupos.append(actual)
                actual = []
            actual.append(i)
        if actual:
            grupos.append(actual)
        resultado = []
        for g in grupos:
            texto = "".join(tokens[i] for i in g).strip()
            if not texto:
                continue
            prob = 1.0
            if logprobs:
                import math
                prob = math.exp(sum(logprobs[i] for i in g) / len(g))
            resultado.append((base + ts[g[0]], fin_token(g[-1]), texto, prob))
        return resultado

    segmentos: list[salidas.Segmento] = []

    def cerrar(a: int, b: int) -> None:
        texto = "".join(tokens[a:b + 1]).strip()
        if not texto:
            return
        inicio = base + ts[a]
        fin = fin_tramo if b == n - 1 else fin_token(b)
        fin = max(fin, inicio + 0.2)
        promedio = sum(logprobs[a:b + 1]) / (b - a + 1) if logprobs else 0.0
        segmentos.append(salidas.Segmento(inicio, fin, texto, promedio, 0.0,
                                          agrupar_palabras(a, b) if palabras else []))

    inicio_grupo = 0
    for i, token in enumerate(tokens):
        termina_palabra = i + 1 >= n or tokens[i + 1].startswith(" ")
        if not termina_palabra:
            continue
        duracion = fin_token(i) - (base + ts[inicio_grupo])
        limpio = token.strip()
        if (limpio.endswith(FINALES_FRASE) and duracion >= min_dur) or \
                (limpio.endswith(PAUSAS) and duracion >= max_dur) or \
                duracion >= max_dur * 1.5:
            cerrar(inicio_grupo, i)
            inicio_grupo = i + 1
    if inicio_grupo < n:
        cerrar(inicio_grupo, n - 1)
    return segmentos


VENTANA_MAX_S = 20.0
HUECO_MAX_S = 3.0


def agrupar_tramos(tramos: list[dict], max_s: float = VENTANA_MAX_S,
                   hueco_max_s: float = HUECO_MAX_S) -> list[dict]:
    """Une tramos de voz consecutivos mientras la ventana no supere max_s y el silencio
    entre ellos no supere hueco_max_s (en muestras de 16 kHz)."""
    grupos: list[dict] = []
    for tr in tramos:
        if grupos:
            g = grupos[-1]
            if (tr["end"] - g["start"]) / MUESTREO <= max_s and (tr["start"] - g["end"]) / MUESTREO <= hueco_max_s:
                g["end"] = tr["end"]
                continue
        grupos.append({"start": tr["start"], "end": tr["end"]})
    return grupos


class MotorParakeet:
    PROVEEDORES = {
        "cuda": ["CUDAExecutionProvider", "CPUExecutionProvider"],
        "directml": ["DmlExecutionProvider", "CPUExecutionProvider"],
        "cpu": ["CPUExecutionProvider"],
    }

    def __init__(self, t: Trabajo, emitir: Emitir):
        self.t, self.emitir = t, emitir
        self.modelo = None
        self.dispositivo = "cpu"

    def cargar(self) -> None:
        entorno.registrar_dlls_cuda(Path(self.t.carpeta_cuda) if self.t.carpeta_cuda else None)
        import onnxruntime as ort

        disponibles = ort.get_available_providers()
        dispositivo = "cpu"
        if self.t.dispositivo in ("auto", "cuda"):
            if "CUDAExecutionProvider" in disponibles:
                dispositivo = "cuda"
            elif "DmlExecutionProvider" in disponibles:
                dispositivo = "directml"
            elif self.t.dispositivo == "cuda":
                self.emitir("aviso", texto="Parakeet usa la CPU en esta instalación "
                                           "(ONNX Runtime sin soporte de GPU). Igual es muy rápido.")
        try:
            self._cargar(dispositivo)
        except Exception as e:
            if dispositivo == "cpu":
                raise
            self.emitir("aviso", texto=f"No se pudo usar la GPU con Parakeet ({e}); se usa la CPU.")
            self._cargar("cpu")

    def _cargar(self, dispositivo: str) -> None:
        import onnx_asr

        variante = self.t.cuantizacion or "fp32"
        self.emitir("estado", texto=f"Cargando Parakeet v3 en {dispositivo.upper()} ({variante})…")
        modelo = onnx_asr.load_model(
            NOMBRE_ONNX_PARAKEET, self.t.carpeta_modelo,
            quantization=self.t.cuantizacion or None,
            providers=self.PROVEEDORES[dispositivo],
        )
        self.modelo = modelo.with_timestamps()
        self.dispositivo = dispositivo
        self.emitir("modelo", dispositivo=dispositivo, precision=variante)

    def pasar_a_cpu(self, error: Exception) -> bool:
        if self.dispositivo == "cpu":
            return False
        self.emitir("aviso", texto=f"Falló la GPU ({error}). Reintentando en CPU…")
        self._cargar("cpu")
        return True

    def transcribir(self, ruta: Path, indice: int):
        from faster_whisper.audio import decode_audio
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        t = self.t
        inicio = time.time()
        audio = decode_audio(str(ruta), sampling_rate=MUESTREO)
        duracion = len(audio) / MUESTREO
        info = salidas.InfoAudio(t.idioma or "", 0.0, duracion)
        self.emitir("info", indice=indice, idioma=info.idioma, probabilidad=0.0, duracion=duracion)

        # Tramos de voz del VAD, agrupados en ventanas de hasta 20 s (el límite cómodo de
        # Parakeet). Cada ventana se reconoce por separado; agrupar evita partir frases
        # en pausas breves, que haría perder puntuación y mayúsculas.
        opciones = VadOptions(
            threshold=0.5 if t.vad else 0.2,
            min_silence_duration_ms=500,
            max_speech_duration_s=VENTANA_MAX_S,
            speech_pad_ms=200,
        )
        tramos = agrupar_tramos(get_speech_timestamps(audio, opciones, sampling_rate=MUESTREO))

        lote = 8 if self.dispositivo != "cpu" else 1
        lista: list[salidas.Segmento] = []
        for i in range(0, len(tramos), lote):
            grupo = tramos[i:i + lote]
            ondas = [audio[tr["start"]:tr["end"]] for tr in grupo]
            resultados = self.modelo.recognize(ondas, sample_rate=MUESTREO)
            for tramo, res in zip(grupo, resultados):
                base = tramo["start"] / MUESTREO
                fin = min(tramo["end"] / MUESTREO, duracion)
                for seg in dividir_en_frases(base, fin, res, palabras=t.palabras):
                    lista.append(seg)
                    self.emitir("segmento", indice=indice, inicio=seg.inicio, fin=seg.fin,
                                texto=seg.texto, transcurrido=time.time() - inicio)
        return lista, info, time.time() - inicio


# =========================================================================== #
# Ejecución
# =========================================================================== #
def crear_motor(t: Trabajo, emitir: Emitir):
    return MotorParakeet(t, emitir) if t.motor == "parakeet" else MotorWhisper(t, emitir)


def ejecutar(t: Trabajo, emitir: Emitir) -> None:
    entorno.parchear_pyav()
    motor = crear_motor(t, emitir)
    motor.cargar()

    for indice, ruta_txt in enumerate(t.archivos):
        ruta = Path(ruta_txt)
        emitir("archivo_inicio", indice=indice, ruta=str(ruta))
        try:
            if not ruta.is_file():
                raise FileNotFoundError(f"No existe el archivo: {ruta}")
            try:
                segmentos, info, segundos = motor.transcribir(ruta, indice)
            except RuntimeError as e:
                if not motor.pasar_a_cpu(e):
                    raise
                emitir("archivo_inicio", indice=indice, ruta=str(ruta))
                segmentos, info, segundos = motor.transcribir(ruta, indice)

            destino = Path(t.carpeta_salida) if t.carpeta_salida else ruta.parent
            escritos = salidas.guardar(segmentos, info, ruta, destino, t.formatos,
                                       t.nombre_modelo, t.pausa_parrafo)
            emitir("archivo_fin", indice=indice, salidas=[str(p) for p in escritos],
                   segundos=segundos, duracion=info.duracion)
        except Exception as e:
            emitir("archivo_error", indice=indice, mensaje=f"{type(e).__name__}: {e}",
                   detalle=traceback.format_exc())
    emitir("fin")


def proceso_hijo(trabajo: dict, cola) -> None:
    """Punto de entrada del proceso de transcripción lanzado por la GUI."""
    entorno.asegurar_flujos()

    def emitir(tipo: str, **datos):
        cola.put((tipo, datos))

    try:
        ejecutar(Trabajo(**trabajo), emitir)
    except Exception as e:
        emitir("fatal", mensaje=f"{type(e).__name__}: {e}", detalle=traceback.format_exc())
