#!/usr/bin/env python3
"""
Transcriptor local de audio con Whisper (faster-whisper).

- La primera vez descarga el modelo dentro de ./modelos/<nombre>.
- Transcribe en el idioma original (detección automática), sin traducir.
- Genera .txt / .srt / .vtt / .json al lado del audio (o en --salida).

Uso:
    python transcribir.py audio.mp3
    python transcribir.py *.mp3 --formatos txt,srt,json
    python transcribir.py --solo-descargar
    python transcribir.py            (modo interactivo: pide la ruta del audio)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shlex
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODELOS_DIR = BASE_DIR / "modelos"
MODELO_POR_DEFECTO = "large-v3"
FORMATOS_VALIDOS = ("txt", "srt", "vtt", "json")
EXTENSIONES_AUDIO = {
    ".mp3", ".wav", ".m4a", ".flac", ".ogg", ".opus", ".aac", ".wma",
    ".mp4", ".mkv", ".webm", ".mov", ".avi",
}
# Archivos que necesita faster-whisper de cada repositorio del modelo.
ARCHIVOS_MODELO = [
    "config.json",
    "preprocessor_config.json",
    "model.bin",
    "tokenizer.json",
    "vocabulary.*",
]
# Respaldo por si cambia la tabla interna de faster-whisper.
MODELOS_CONOCIDOS = {
    "tiny": "Systran/faster-whisper-tiny",
    "base": "Systran/faster-whisper-base",
    "small": "Systran/faster-whisper-small",
    "medium": "Systran/faster-whisper-medium",
    "large-v2": "Systran/faster-whisper-large-v2",
    "large-v3": "Systran/faster-whisper-large-v3",
    "large-v3-turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
    "turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
}

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


# --------------------------------------------------------------------------- #
# Utilidades
# --------------------------------------------------------------------------- #
def configurar_consola() -> None:
    for flujo in (sys.stdout, sys.stderr):
        try:
            flujo.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def error(mensaje: str, codigo: int = 1) -> None:
    print(f"\n[ERROR] {mensaje}", file=sys.stderr)
    sys.exit(codigo)


def marca_tiempo(segundos: float, separador: str = ",") -> str:
    ms = int(round(max(segundos, 0) * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{separador}{ms:03d}"


def marca_corta(segundos: float) -> str:
    m, s = divmod(int(segundos), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def parchear_pyav() -> None:
    """
    PyAV 19+ eliminó el argumento `metadata_errors` de av.open(), pero
    faster-whisper (hasta 1.2.1 al menos) lo sigue pasando. Si la versión
    instalada no lo acepta, se descarta y se reintenta.
    """
    import av

    original = av.open
    if getattr(original, "_transcriptor_parche", False):
        return

    def abrir(*args, **kwargs):
        try:
            return original(*args, **kwargs)
        except TypeError as e:
            if "metadata_errors" in kwargs and "metadata_errors" in str(e):
                kwargs.pop("metadata_errors")
                return original(*args, **kwargs)
            raise

    abrir._transcriptor_parche = True
    av.open = abrir


# --------------------------------------------------------------------------- #
# GPU / CUDA
# --------------------------------------------------------------------------- #
def registrar_dlls_cuda() -> bool:
    """
    En Windows agrega al PATH las DLL de CUDA instaladas con pip
    (paquetes nvidia-cublas-cu12 / nvidia-cudnn-cu12).
    Devuelve True si encuentra cuBLAS 12 y cuDNN 9.
    """
    if os.name != "nt":
        return True  # En Linux ctranslate2 las resuelve por su cuenta.

    import site

    rutas_sp = list(getattr(site, "getsitepackages", lambda: [])())
    try:
        rutas_sp.append(site.getusersitepackages())
    except Exception:
        pass
    rutas_sp.append(str(Path(sys.prefix) / "Lib" / "site-packages"))

    vistos = set()
    for sp in rutas_sp:
        nvidia = Path(sp) / "nvidia"
        if not nvidia.is_dir():
            continue
        for bin_dir in nvidia.glob("*/bin"):
            clave = str(bin_dir).lower()
            if clave in vistos or not bin_dir.is_dir():
                continue
            vistos.add(clave)
            os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")
            try:
                os.add_dll_directory(str(bin_dir))
            except Exception:
                pass

    def existe(nombre: str) -> bool:
        for carpeta in os.environ.get("PATH", "").split(os.pathsep):
            if carpeta and (Path(carpeta) / nombre).exists():
                return True
        return False

    return existe("cublas64_12.dll") and existe("cudnn64_9.dll")


def elegir_dispositivo(pedido: str) -> str:
    libs_ok = registrar_dlls_cuda()  # antes de importar ctranslate2
    import ctranslate2

    try:
        gpus = ctranslate2.get_cuda_device_count()
    except Exception:
        gpus = 0

    if pedido == "cpu":
        return "cpu"
    if pedido == "cuda":
        if gpus == 0:
            error("Pediste --dispositivo cuda pero no se detectó ninguna GPU NVIDIA compatible.")
        if not libs_ok:
            print("[AVISO] No encontré cuBLAS 12 / cuDNN 9. Si falla, ejecutá: instalar.bat gpu")
        return "cuda"

    # auto
    if gpus > 0 and libs_ok:
        return "cuda"
    if gpus > 0 and not libs_ok:
        print("[INFO] Hay GPU NVIDIA pero faltan las librerías CUDA; uso CPU.")
        print("       Para acelerar con GPU ejecutá: instalar.bat gpu")
    return "cpu"


# --------------------------------------------------------------------------- #
# Modelo
# --------------------------------------------------------------------------- #
def ruta_modelo(nombre: str) -> Path:
    posible = Path(nombre)
    if posible.is_dir():
        return posible.resolve()
    return MODELOS_DIR / nombre.replace("/", "__")


def modelo_completo(carpeta: Path) -> bool:
    return (carpeta / "model.bin").is_file() and (carpeta / "config.json").is_file()


def asegurar_modelo(nombre: str) -> Path:
    destino = ruta_modelo(nombre)
    if modelo_completo(destino):
        return destino

    try:
        from faster_whisper.utils import _MODELS as tabla  # type: ignore
        repos = {**MODELOS_CONOCIDOS, **dict(tabla)}
    except Exception:
        repos = dict(MODELOS_CONOCIDOS)

    repo = repos.get(nombre, nombre)
    if "/" not in repo:
        disponibles = ", ".join(sorted(repos))
        error(f"Modelo desconocido: '{nombre}'.\nModelos disponibles: {disponibles}\n"
              "También podés pasar un repositorio de Hugging Face (usuario/repo) o una carpeta local.")

    print(f"Descargando el modelo '{nombre}' ({repo})")
    print(f"Destino: {destino}")
    print("Esto pasa una sola vez; si se corta, volvé a ejecutarlo y sigue donde quedó.\n")

    from huggingface_hub import snapshot_download

    destino.mkdir(parents=True, exist_ok=True)
    try:
        snapshot_download(repo_id=repo, local_dir=str(destino), allow_patterns=ARCHIVOS_MODELO)
    except Exception as e:  # red, proxy, disco, etc.
        error(f"No se pudo descargar el modelo: {e}\n"
              "Revisá la conexión a internet (se descarga desde huggingface.co).")

    if not modelo_completo(destino):
        error(f"La descarga terminó pero faltan archivos en {destino}. Probá de nuevo.")
    print("\nModelo listo.\n")
    return destino


def cargar_modelo(carpeta: Path, dispositivo: str, compute_type: str | None):
    parchear_pyav()
    from faster_whisper import WhisperModel

    if compute_type is None:
        compute_type = "float16" if dispositivo == "cuda" else "int8"
    hilos = os.cpu_count() or 4
    print(f"Cargando modelo en {dispositivo.upper()} ({compute_type})...")
    return WhisperModel(
        str(carpeta),
        device=dispositivo,
        compute_type=compute_type,
        cpu_threads=hilos if dispositivo == "cpu" else 0,
    )


# --------------------------------------------------------------------------- #
# Escritura de resultados
# --------------------------------------------------------------------------- #
def texto_plano(segmentos, pausa_parrafo: float) -> str:
    parrafos: list[list[str]] = [[]]
    fin_anterior = None
    for s in segmentos:
        texto = s.text.strip()
        if not texto:
            continue
        if fin_anterior is not None and s.start - fin_anterior >= pausa_parrafo and parrafos[-1]:
            parrafos.append([])
        parrafos[-1].append(texto)
        fin_anterior = s.end
    return "\n\n".join(" ".join(p) for p in parrafos if p) + "\n"


def texto_srt(segmentos) -> str:
    bloques = []
    n = 0
    for s in segmentos:
        texto = s.text.strip()
        if not texto:
            continue
        n += 1
        bloques.append(f"{n}\n{marca_tiempo(s.start)} --> {marca_tiempo(s.end)}\n{texto}\n")
    return "\n".join(bloques)


def texto_vtt(segmentos) -> str:
    lineas = ["WEBVTT", ""]
    for s in segmentos:
        texto = s.text.strip()
        if not texto:
            continue
        lineas += [f"{marca_tiempo(s.start, '.')} --> {marca_tiempo(s.end, '.')}", texto, ""]
    return "\n".join(lineas)


def texto_json(segmentos, info, audio: Path, modelo: str) -> str:
    datos = {
        "archivo": str(audio),
        "modelo": modelo,
        "idioma": info.language,
        "probabilidad_idioma": round(info.language_probability, 4),
        "duracion": round(info.duration, 3),
        "segmentos": [],
    }
    for s in segmentos:
        item = {
            "id": s.id,
            "inicio": round(s.start, 3),
            "fin": round(s.end, 3),
            "texto": s.text.strip(),
            "avg_logprob": round(s.avg_logprob, 4),
            "no_speech_prob": round(s.no_speech_prob, 4),
        }
        if getattr(s, "words", None):
            item["palabras"] = [
                {"inicio": round(w.start, 3), "fin": round(w.end, 3),
                 "palabra": w.word, "probabilidad": round(w.probability, 4)}
                for w in s.words
            ]
        datos["segmentos"].append(item)
    return json.dumps(datos, ensure_ascii=False, indent=2) + "\n"


def guardar(segmentos, info, audio: Path, carpeta_salida: Path, formatos, modelo: str,
            pausa_parrafo: float) -> list[Path]:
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
        destino.write_text(generadores[fmt](), encoding="utf-8")
        escritos.append(destino)
    return escritos


# --------------------------------------------------------------------------- #
# Entrada de archivos
# --------------------------------------------------------------------------- #
def limpiar_ruta(texto: str) -> str:
    return texto.strip().strip('"').strip("'").strip()


def expandir_entradas(entradas: list[str]) -> list[Path]:
    archivos: list[Path] = []
    for crudo in entradas:
        ruta = limpiar_ruta(crudo)
        if not ruta:
            continue
        if any(c in ruta for c in "*?["):
            coincidencias = sorted(glob.glob(ruta))
            if not coincidencias:
                print(f"[AVISO] Ningún archivo coincide con: {ruta}")
            archivos += [Path(c) for c in coincidencias if Path(c).is_file()]
            continue
        p = Path(ruta)
        if p.is_dir():
            encontrados = sorted(x for x in p.iterdir()
                                 if x.is_file() and x.suffix.lower() in EXTENSIONES_AUDIO)
            if not encontrados:
                print(f"[AVISO] La carpeta no tiene audios reconocidos: {p}")
            archivos += encontrados
        elif p.is_file():
            archivos.append(p)
        else:
            print(f"[AVISO] No existe: {ruta}")
    # sin duplicados, manteniendo el orden
    vistos, unicos = set(), []
    for a in archivos:
        clave = str(a.resolve()).lower()
        if clave not in vistos:
            vistos.add(clave)
            unicos.append(a.resolve())
    return unicos


def pedir_archivos_interactivo() -> list[str]:
    print("Arrastrá uno o más archivos de audio a esta ventana y presioná Enter")
    print("(o escribí la ruta; Enter vacío para salir):")
    try:
        linea = input("> ")
    except EOFError:
        return []
    if not linea.strip():
        return []
    try:
        return shlex.split(linea, posix=False)
    except ValueError:
        return [linea]


# --------------------------------------------------------------------------- #
# Transcripción
# --------------------------------------------------------------------------- #
def transcribir_archivo(modelo, audio: Path, args):
    inicio = time.time()
    segmentos_iter, info = modelo.transcribe(
        str(audio),
        language=args.idioma,
        task="transcribe",  # nunca traducir
        beam_size=args.beam,
        vad_filter=not args.sin_vad,
        vad_parameters={"min_silence_duration_ms": 500},
        condition_on_previous_text=not args.sin_contexto,
        initial_prompt=args.prompt,
        word_timestamps=args.palabras,
    )
    print(f"Idioma: {info.language} (confianza {info.language_probability:.0%}) | "
          f"Duración: {marca_corta(info.duration)}")
    print("-" * 70)

    segmentos = []
    for s in segmentos_iter:
        segmentos.append(s)
        pct = min(100.0, s.end / info.duration * 100) if info.duration else 0.0
        print(f"[{pct:5.1f}%] [{marca_corta(s.start)} → {marca_corta(s.end)}] {s.text.strip()}",
              flush=True)

    transcurrido = time.time() - inicio
    velocidad = info.duration / transcurrido if transcurrido > 0 else 0
    print("-" * 70)
    print(f"Listo en {marca_corta(transcurrido)} ({velocidad:.1f}x tiempo real).")
    return segmentos, info


def construir_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="transcribir",
        description="Transcribe audio en su idioma original con Whisper (local, sin traducir).",
    )
    p.add_argument("audios", nargs="*", help="Archivos, carpetas o comodines (*.mp3).")
    p.add_argument("-m", "--modelo", default=MODELO_POR_DEFECTO,
                   help=f"Modelo Whisper (por defecto: {MODELO_POR_DEFECTO}). "
                        "Ej.: large-v3, large-v3-turbo, medium, small.")
    p.add_argument("-i", "--idioma", default=None,
                   help="Código de idioma (es, en, pt...). Por defecto se detecta solo.")
    p.add_argument("-f", "--formatos", default="txt,srt",
                   help="Formatos de salida separados por coma: txt,srt,vtt,json (por defecto: txt,srt).")
    p.add_argument("-o", "--salida", default=None,
                   help="Carpeta de salida (por defecto, la misma del audio).")
    p.add_argument("-d", "--dispositivo", choices=("auto", "cuda", "cpu"), default="auto",
                   help="auto (GPU si está disponible), cuda o cpu.")
    p.add_argument("--compute-type", default=None,
                   help="Precisión numérica (float16, int8_float16, int8...). Por defecto: "
                        "float16 en GPU, int8 en CPU.")
    p.add_argument("--beam", type=int, default=5, help="Beam size (por defecto 5).")
    p.add_argument("--prompt", default=None,
                   help="Texto de contexto: nombres propios, jerga o vocabulario esperado.")
    p.add_argument("--palabras", action="store_true",
                   help="Incluir marcas de tiempo por palabra (en el .json).")
    p.add_argument("--sin-vad", action="store_true",
                   help="No filtrar silencios (útil si se pierde audio muy bajo).")
    p.add_argument("--sin-contexto", action="store_true",
                   help="No condicionar cada fragmento con el texto anterior "
                        "(ayuda si aparecen repeticiones en bucle).")
    p.add_argument("--pausa-parrafo", type=float, default=2.0,
                   help="Segundos de silencio para empezar un párrafo nuevo en el .txt (por defecto 2).")
    p.add_argument("--solo-descargar", action="store_true",
                   help="Solo descargar el modelo y salir.")
    return p


def main() -> int:
    configurar_consola()
    args = construir_parser().parse_args()

    formatos = [f.strip().lower() for f in args.formatos.split(",") if f.strip()]
    invalidos = [f for f in formatos if f not in FORMATOS_VALIDOS]
    if invalidos or not formatos:
        error(f"Formato inválido: {', '.join(invalidos) or '(vacío)'}. "
              f"Válidos: {', '.join(FORMATOS_VALIDOS)}")

    carpeta_modelo = asegurar_modelo(args.modelo)
    if args.solo_descargar:
        print(f"Modelo disponible en: {carpeta_modelo}")
        return 0

    entradas = args.audios or pedir_archivos_interactivo()
    audios = expandir_entradas(entradas)
    if not audios:
        print("No hay archivos para transcribir.")
        return 1

    dispositivo = elegir_dispositivo(args.dispositivo)
    modelo = cargar_modelo(carpeta_modelo, dispositivo, args.compute_type)

    fallidos = 0
    for n, audio in enumerate(audios, 1):
        print(f"\n=== [{n}/{len(audios)}] {audio.name} ===")
        try:
            try:
                segmentos, info = transcribir_archivo(modelo, audio, args)
            except RuntimeError as e:
                if dispositivo != "cuda":
                    raise
                print(f"[AVISO] Falló la GPU ({e}). Reintento en CPU...")
                dispositivo = "cpu"
                modelo = cargar_modelo(carpeta_modelo, "cpu", None)
                segmentos, info = transcribir_archivo(modelo, audio, args)

            salida = Path(args.salida).resolve() if args.salida else audio.parent
            escritos = guardar(segmentos, info, audio, salida, formatos, args.modelo,
                               args.pausa_parrafo)
            for e in escritos:
                print(f"  → {e}")
        except KeyboardInterrupt:
            print("\nCancelado.")
            return 130
        except Exception as e:
            fallidos += 1
            print(f"[ERROR] No se pudo transcribir {audio.name}: {e}", file=sys.stderr)

    if len(audios) > 1:
        print(f"\nTerminado: {len(audios) - fallidos} ok, {fallidos} con error.")
    return 1 if fallidos else 0


if __name__ == "__main__":
    sys.exit(main())
