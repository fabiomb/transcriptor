#!/usr/bin/env python3
"""
Transcriptor: versión de línea de comandos (usa el mismo núcleo que la app gráfica).

Uso:
    python transcribir.py audio.mp3
    python transcribir.py *.mp3 --formatos txt,srt,json
    python transcribir.py -m large-v3-turbo --solo-descargar
    python transcribir.py            (modo interactivo: pide la ruta del audio)
"""
from __future__ import annotations

import argparse
import glob
import shlex
import sys
import time
from pathlib import Path

from app import VERSION, catalogo, descargas, entorno, rutas
from app.config import FORMATOS_VALIDOS, Config
from app.motor import Trabajo, ejecutar
from app.salidas import marca_corta
from app.archivos import EXTENSIONES_AUDIO


def error(mensaje: str, codigo: int = 1) -> None:
    print(f"\n[ERROR] {mensaje}", file=sys.stderr)
    sys.exit(codigo)


def barra(hecho: int, total: int, detalle: str, inicio: float) -> None:
    frac = hecho / total if total else 0
    llenos = int(frac * 30)
    vel = hecho / max(time.time() - inicio, 0.001)
    print(f"\r  [{'#' * llenos}{'.' * (30 - llenos)}] {frac:6.1%}  "
          f"{catalogo.formatear_tamano(hecho)} / {catalogo.formatear_tamano(total)}  "
          f"{catalogo.formatear_tamano(vel)}/s   ", end="", flush=True)


def asegurar_modelo(nombre: str, raiz: Path) -> Path:
    local = Path(nombre)
    if local.is_dir():
        if not catalogo.modelo_completo(local):
            error(f"La carpeta {local} no contiene un modelo completo (model.bin + config.json).")
        return local.resolve()

    carpeta = catalogo.carpeta_de(nombre, raiz)
    info = catalogo.obtener(nombre)
    if catalogo.modelo_completo(carpeta, info):
        return carpeta

    if info:
        repo = info.repo
    elif "/" in nombre:
        repo = nombre
    else:
        disponibles = ", ".join(m.clave for m in catalogo.CATALOGO)
        error(f"Modelo desconocido: «{nombre}».\nDisponibles: {disponibles}\n"
              "También podés pasar un repositorio de Hugging Face (usuario/repo) o una carpeta local.")

    print(f"Descargando el modelo «{nombre}» ({repo})\nDestino: {carpeta}")
    print("Esto pasa una sola vez; si se corta, volvé a ejecutarlo y sigue donde quedó.\n")
    inicio = time.time()
    try:
        progreso = lambda h, t, d: barra(h, t, d, inicio)  # noqa: E731
        if info:
            descargas.descargar_info(info, carpeta, progreso)
        else:
            descargas.descargar_modelo(repo, carpeta, progreso)
    except KeyboardInterrupt:
        print("\nDescarga interrumpida. La próxima vez sigue donde quedó.")
        sys.exit(130)
    except descargas.ErrorDescarga as e:
        print()
        error(f"No se pudo descargar el modelo: {e}")
    print("\nModelo listo.\n")
    return carpeta


def expandir_entradas(entradas: list[str]) -> list[Path]:
    archivos: list[Path] = []
    for crudo in entradas:
        ruta = crudo.strip().strip('"').strip("'").strip()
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
            encontrados = sorted(x for x in p.iterdir() if x.is_file() and x.suffix.lower() in EXTENSIONES_AUDIO)
            if not encontrados:
                print(f"[AVISO] La carpeta no tiene audios reconocidos: {p}")
            archivos += encontrados
        elif p.is_file():
            archivos.append(p)
        else:
            print(f"[AVISO] No existe: {ruta}")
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


def construir_parser(cfg: Config) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="transcribir",
        description="Transcribe audio en su idioma original con Whisper (local, sin traducir).",
    )
    p.add_argument("audios", nargs="*", help="Archivos, carpetas o comodines (*.mp3).")
    p.add_argument("-m", "--modelo", default=cfg.modelo,
                   help=f"Modelo (por defecto: {cfg.modelo}). Ej.: parakeet-v3, parakeet-v3-fp32, "
                        "large-v3, large-v3-turbo, medium.")
    p.add_argument("-i", "--idioma", default=None,
                   help="Código de idioma (es, en, pt...). Por defecto se detecta solo.")
    p.add_argument("-f", "--formatos", default="txt,srt",
                   help="Formatos separados por coma: txt,srt,vtt,json (por defecto: txt,srt).")
    p.add_argument("-o", "--salida", default=None, help="Carpeta de salida (por defecto, la del audio).")
    p.add_argument("-d", "--dispositivo", choices=("auto", "cuda", "cpu"), default="auto",
                   help="auto (GPU si está disponible), cuda o cpu.")
    p.add_argument("--compute-type", default="auto",
                   help="Precisión: auto, float32, float16, int8_float16, int8.")
    p.add_argument("--beam", type=int, default=5, help="Beam size (por defecto 5).")
    p.add_argument("--prompt", default=None, help="Vocabulario esperado: nombres propios, siglas, jerga.")
    p.add_argument("--palabras", action="store_true", help="Marcas de tiempo por palabra (en el .json).")
    p.add_argument("--sin-vad", action="store_true", help="No filtrar silencios.")
    p.add_argument("--sin-contexto", action="store_true",
                   help="No usar el texto anterior como contexto (si aparecen repeticiones en bucle).")
    p.add_argument("--pausa-parrafo", type=float, default=2.0,
                   help="Segundos de silencio para empezar párrafo nuevo en el .txt (por defecto 2).")
    p.add_argument("--solo-descargar", action="store_true", help="Solo descargar el modelo y salir.")
    p.add_argument("--descargar-acelerador", action="store_true",
                   help="Descargar el acelerador TensorRT RTX para usar Parakeet en GPU NVIDIA RTX "
                        "(serie 30 o posterior; unos 105 MB) y salir.")
    p.add_argument("--diagnostico", action="store_true",
                   help="Verificar librerías, GPU y lectura de audio, y salir.")
    p.add_argument("--version", action="version", version=f"Transcriptor {VERSION}")
    return p


def diagnostico() -> int:
    """Comprueba que el entorno (o el ejecutable empaquetado) tenga todo lo necesario."""
    import importlib
    import platform
    import tempfile
    import wave

    import numpy as np

    fallas = 0

    def linea(nombre: str, valor) -> None:
        print(f"  {nombre:<22} {valor}")

    print(f"Transcriptor {VERSION} — diagnóstico")
    linea("Python", f"{platform.python_version()} ({platform.system()} {platform.machine()})")
    linea("Ejecutable", "sí" if rutas.es_ejecutable() else "no (código fuente)")
    linea("Instalado", "sí" if rutas.es_instalacion() else "no")
    linea("Datos", rutas.carpeta_datos())

    print("Librerías:")
    for modulo in ("faster_whisper", "ctranslate2", "onnxruntime", "onnx_asr", "av", "numpy"):
        try:
            m = importlib.import_module(modulo)
            linea(modulo, getattr(m, "__version__", "ok"))
        except Exception as e:
            fallas += 1
            linea(modulo, f"ERROR: {e}")

    print("GPU:")
    libs = entorno.registrar_dlls_cuda(rutas.carpeta_cuda())
    gpus = entorno.contar_gpus()
    linea("GPU NVIDIA (CUDA)", f"{gpus} — {entorno.nombre_gpu() or '-'}" if gpus else "no detectada")
    linea("cuBLAS/cuDNN", "presentes" if libs else "faltan")
    try:
        import onnxruntime
        linea("ONNX Runtime", ", ".join(onnxruntime.get_available_providers()))
    except Exception:
        pass
    carpeta_trt = rutas.carpeta_gpu_parakeet()
    if entorno.ruta_plugin_trt_rtx(carpeta_trt) is None:
        linea("Parakeet en GPU", "acelerador TensorRT RTX no instalado")
    else:
        ok, motivo = entorno.registrar_trt_rtx(carpeta_trt)
        linea("Parakeet en GPU", "TensorRT RTX listo" if ok else f"no disponible: {motivo}")

    print("Modelos:")
    raiz = Config.cargar().carpeta_modelos_efectiva()
    instalados = [m.clave for m in catalogo.CATALOGO if catalogo.esta_instalado(m.clave, raiz)]
    linea("Carpeta", raiz)
    linea("Instalados", ", ".join(instalados + catalogo.modelos_extra(raiz)) or "ninguno")

    print("Audio:")
    try:
        from importlib.resources import files

        datos = files("onnx_asr.preprocessors").joinpath("data")
        n = sum(1 for x in datos.iterdir() if x.name.endswith(".onnx"))
        linea("Preprocesadores ONNX", n)
        if not n:
            fallas += 1
        from faster_whisper.audio import decode_audio
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        entorno.parchear_pyav()
        with tempfile.TemporaryDirectory() as tmp:
            ruta = Path(tmp) / "prueba.wav"
            t = np.arange(16000 * 2) / 16000
            onda = (0.3 * np.sin(2 * np.pi * 220 * t) * 32767).astype("<i2")
            with wave.open(str(ruta), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(16000)
                w.writeframes(onda.tobytes())
            audio = decode_audio(str(ruta))
            get_speech_timestamps(audio, VadOptions())
        linea("Decodificación + VAD", f"ok ({len(audio) / 16000:.1f} s)")
    except Exception as e:
        fallas += 1
        linea("Decodificación + VAD", f"ERROR: {type(e).__name__}: {e}")

    print("\nResultado:", "OK" if not fallas else f"{fallas} problema(s)")
    return 1 if fallas else 0


def descargar_acelerador() -> int:
    carpeta = rutas.carpeta_gpu_parakeet()
    if descargas.gpu_parakeet_instalado(carpeta):
        print(f"El acelerador TensorRT RTX ya está instalado en {carpeta}")
        return 0
    print(f"Descargando el acelerador TensorRT RTX para Parakeet\nDestino: {carpeta}\n")
    inicio = time.time()
    try:
        descargas.descargar_gpu_parakeet(carpeta, lambda h, t, d: barra(h, t, d, inicio))
    except KeyboardInterrupt:
        print("\nDescarga interrumpida. La próxima vez sigue donde quedó.")
        return 130
    except descargas.ErrorDescarga as e:
        print()
        error(f"No se pudo descargar el acelerador: {e}")
    print("\nListo. Parakeet va a usar la GPU si es una NVIDIA RTX serie 30 o posterior.")
    return 0


def main() -> int:
    entorno.asegurar_flujos()
    cfg = Config.cargar()
    args = construir_parser(cfg).parse_args()
    if args.diagnostico:
        return diagnostico()
    if args.descargar_acelerador:
        return descargar_acelerador()

    formatos = [f.strip().lower() for f in args.formatos.split(",") if f.strip()]
    invalidos = [f for f in formatos if f not in FORMATOS_VALIDOS]
    if invalidos or not formatos:
        error(f"Formato inválido: {', '.join(invalidos) or '(vacío)'}. Válidos: {', '.join(FORMATOS_VALIDOS)}")

    info = catalogo.obtener(args.modelo)
    if info and not info.soporta_idioma(args.idioma or ""):
        error(f"{info.nombre_visible} no reconoce el idioma «{args.idioma}». Usá un modelo Whisper.")
    carpeta_modelo = asegurar_modelo(args.modelo, cfg.carpeta_modelos_efectiva())
    if args.solo_descargar:
        print(f"Modelo disponible en: {carpeta_modelo}")
        return 0

    audios = expandir_entradas(args.audios or pedir_archivos_interactivo())
    if not audios:
        print("No hay archivos para transcribir.")
        return 1

    trabajo = Trabajo(
        archivos=[str(a) for a in audios], carpeta_modelo=str(carpeta_modelo),
        nombre_modelo=args.modelo, dispositivo=args.dispositivo, precision=args.compute_type,
        motor=info.motor if info else catalogo.MOTOR_WHISPER,
        cuantizacion=info.cuantizacion if info else "",
        idioma=args.idioma or "", formatos=formatos,
        carpeta_salida=str(Path(args.salida).resolve()) if args.salida else "",
        prompt=args.prompt or "", beam=args.beam, vad=not args.sin_vad,
        contexto=not args.sin_contexto, palabras=args.palabras,
        pausa_parrafo=args.pausa_parrafo, carpeta_cuda=str(rutas.carpeta_cuda()),
        carpeta_gpu_parakeet=str(rutas.carpeta_gpu_parakeet()),
    )
    estado = {"duracion": 0.0, "errores": 0}

    def emitir(tipo: str, **d):
        if tipo in ("estado", "aviso"):
            print(("[AVISO] " if tipo == "aviso" else "") + d["texto"])
        elif tipo == "archivo_inicio":
            print(f"\n=== [{d['indice'] + 1}/{len(audios)}] {Path(d['ruta']).name} ===")
        elif tipo == "info":
            estado["duracion"] = d["duracion"]
            idioma = (f"Idioma: {catalogo.nombre_idioma(d['idioma'])} ({d['probabilidad']:.0%}) | "
                      if d["idioma"] and d["probabilidad"] else "")
            print(f"{idioma}Duración: {marca_corta(d['duracion'])}")
            print("-" * 70)
        elif tipo == "segmento":
            dur = estado["duracion"]
            pct = min(100.0, d["fin"] / dur * 100) if dur else 0.0
            print(f"[{pct:5.1f}%] [{marca_corta(d['inicio'])} → {marca_corta(d['fin'])}] {d['texto']}", flush=True)
        elif tipo == "archivo_fin":
            vel = d["duracion"] / d["segundos"] if d["segundos"] else 0
            print("-" * 70)
            print(f"Listo en {marca_corta(d['segundos'])} ({vel:.1f}x tiempo real).")
            for s in d["salidas"]:
                print(f"  → {s}")
        elif tipo == "archivo_error":
            estado["errores"] += 1
            print(f"[ERROR] {d['mensaje']}", file=sys.stderr)

    try:
        ejecutar(trabajo, emitir)
    except KeyboardInterrupt:
        print("\nCancelado.")
        return 130
    except Exception as e:
        error(str(e))

    if len(audios) > 1:
        print(f"\nTerminado: {len(audios) - estado['errores']} ok, {estado['errores']} con error.")
    return 1 if estado["errores"] else 0


if __name__ == "__main__":
    sys.exit(main())
