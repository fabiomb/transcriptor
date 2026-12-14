"""
Descargas con progreso, reanudación y cancelación:
- modelos Whisper (CTranslate2) desde Hugging Face;
- componentes CUDA (cuBLAS 12 / cuDNN 9) desde PyPI, solo Windows;
- acelerador de Parakeet para GPU (plugin TensorRT RTX) desde PyPI, solo Windows.
Usa solo la biblioteca estándar para no depender de cambios en huggingface_hub.
"""
from __future__ import annotations

import fnmatch
import json
import re
import shutil
import ssl
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable

from . import VERSION
from .catalogo import MARCA_COMPLETO, PATRONES_WHISPER

# progreso(hecho_bytes, total_bytes, detalle)
Progreso = Callable[[int, int, str], None]
Cancelado = Callable[[], bool]

AGENTE = f"Transcriptor/{VERSION}"
HF_BASE = "https://huggingface.co"
BLOQUE = 1024 * 1024


class DescargaCancelada(Exception):
    pass


class ErrorDescarga(Exception):
    pass


def _contexto_ssl() -> ssl.SSLContext:
    ctx = ssl.create_default_context()
    try:
        import certifi  # si está disponible, sumar su almacén
        ctx.load_verify_locations(certifi.where())
    except Exception:
        pass
    return ctx


def _abrir(url: str, cabeceras: dict | None = None, timeout: float = 30):
    req = urllib.request.Request(url, headers={"User-Agent": AGENTE, **(cabeceras or {})})
    try:
        return urllib.request.urlopen(req, timeout=timeout, context=_contexto_ssl())
    except urllib.error.HTTPError as e:
        if e.code == 416:
            raise
        host = urllib.parse.urlparse(url).netloc
        raise ErrorDescarga(f"El servidor {host} respondió HTTP {e.code} ({e.reason}).") from e
    except urllib.error.URLError as e:
        host = urllib.parse.urlparse(url).netloc
        raise ErrorDescarga(f"No se pudo conectar con {host}: {e.reason}. "
                            "Revisá la conexión a internet.") from e


def obtener_json(url: str):
    with _abrir(url) as r:
        return json.loads(r.read().decode("utf-8"))


def descargar_archivo(url: str, destino: Path, tamano_esperado: int | None,
                      progreso: Callable[[int], None], cancelado: Cancelado) -> None:
    """Descarga a destino.part (reanudable) y renombra al terminar."""
    destino = Path(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)
    parcial = destino.with_name(destino.name + ".part")
    ya = parcial.stat().st_size if parcial.exists() else 0
    if tamano_esperado and ya > tamano_esperado:
        parcial.unlink()
        ya = 0

    cabeceras = {"Range": f"bytes={ya}-"} if ya else {}
    try:
        respuesta = _abrir(url, cabeceras, timeout=60)
    except urllib.error.HTTPError as e:  # 416: el parcial ya está completo
        if e.code == 416 and tamano_esperado and ya == tamano_esperado:
            parcial.replace(destino)
            return
        parcial.unlink(missing_ok=True)
        respuesta = _abrir(url, timeout=60)
        ya = 0

    with respuesta:
        if ya and getattr(respuesta, "status", 200) != 206:
            ya = 0  # el servidor ignoró el Range: empezar de cero
        modo = "ab" if ya else "wb"
        hecho = ya
        progreso(hecho)
        with open(parcial, modo) as f:
            while True:
                if cancelado():
                    raise DescargaCancelada()
                bloque = respuesta.read(BLOQUE)
                if not bloque:
                    break
                f.write(bloque)
                hecho += len(bloque)
                progreso(hecho)

    if tamano_esperado and parcial.stat().st_size != tamano_esperado:
        raise ErrorDescarga(f"Descarga incompleta de {destino.name} "
                            f"({parcial.stat().st_size} de {tamano_esperado} bytes). Probá de nuevo.")
    parcial.replace(destino)


# --------------------------------------------------------------------------- #
# Modelos (Hugging Face)
# --------------------------------------------------------------------------- #
def archivos_modelo(repo: str, patrones=PATRONES_WHISPER,
                    requeridos=("model.bin",)) -> list[tuple[str, int]]:
    url = f"{HF_BASE}/api/models/{repo}/tree/main"
    try:
        arbol = obtener_json(url)
    except ErrorDescarga as e:
        raise ErrorDescarga(f"No se pudo consultar el modelo «{repo}». {e}") from e
    archivos = []
    for item in arbol:
        if item.get("type") != "file":
            continue
        ruta = item.get("path", "")
        if any(fnmatch.fnmatch(ruta, p) for p in patrones):
            tam = (item.get("lfs") or {}).get("size") or item.get("size") or 0
            archivos.append((ruta, int(tam)))
    faltan = [r for r in requeridos if not any(a == r for a, _ in archivos)]
    if faltan:
        raise ErrorDescarga(f"«{repo}» no tiene los archivos esperados ({', '.join(faltan)}).")
    return archivos


def descargar_modelo(repo: str, destino: Path, progreso: Progreso,
                     cancelado: Cancelado = lambda: False, patrones=PATRONES_WHISPER,
                     requeridos=("model.bin",)) -> Path:
    destino = Path(destino)
    archivos = archivos_modelo(repo, patrones, requeridos)
    total = sum(t for _, t in archivos)
    acumulado = 0
    (destino / MARCA_COMPLETO).unlink(missing_ok=True)
    # model.bin al final: así un modelo Whisper solo "existe" cuando está todo.
    archivos.sort(key=lambda a: a[0] == "model.bin")
    for ruta, tam in archivos:
        final = destino / ruta
        if final.is_file() and (not tam or final.stat().st_size == tam):
            acumulado += tam
            progreso(acumulado, total, ruta)
            continue
        url = f"{HF_BASE}/{repo}/resolve/main/{urllib.parse.quote(ruta)}"
        base = acumulado
        descargar_archivo(url, final, tam or None,
                          lambda h, base=base, ruta=ruta: progreso(base + h, total, ruta),
                          cancelado)
        acumulado += tam
    faltan = [r for r in requeridos if not (destino / r).is_file()]
    if faltan:
        raise ErrorDescarga(f"La descarga terminó pero faltan archivos: {', '.join(faltan)}.")
    (destino / MARCA_COMPLETO).write_text("\n".join(r for r, _ in archivos), encoding="utf-8")
    progreso(total, total, "listo")
    return destino


def descargar_info(info, destino: Path, progreso: Progreso, cancelado: Cancelado = lambda: False) -> Path:
    """Descarga un modelo del catálogo (Whisper o Parakeet)."""
    return descargar_modelo(info.repo, destino, progreso, cancelado,
                            patrones=info.patrones, requeridos=info.requeridos)


def eliminar_carpeta(carpeta: Path) -> None:
    shutil.rmtree(carpeta, ignore_errors=True)


# --------------------------------------------------------------------------- #
# Componentes CUDA (PyPI, solo Windows x64)
# --------------------------------------------------------------------------- #
PAQUETES_GPU = [
    # (paquete, versión mayor requerida)
    ("nvidia-cublas-cu12", 12),
    ("nvidia-cudnn-cu12", 9),
]


def _version_tupla(v: str) -> tuple:
    return tuple(int(x) for x in re.findall(r"\d+", v)[:4])


def _rueda_windows(paquete: str, mayor: int) -> tuple[str, str, int]:
    datos = obtener_json(f"https://pypi.org/pypi/{paquete}/json")
    versiones = sorted(datos.get("releases", {}), key=_version_tupla, reverse=True)
    for v in versiones:
        if not v or _version_tupla(v)[:1] != (mayor,) or re.search(r"[a-z]", v.split("+")[0].lower()):
            continue
        for f in datos["releases"][v]:
            if f.get("filename", "").endswith("win_amd64.whl") and not f.get("yanked"):
                return v, f["url"], int(f.get("size") or 0)
    raise ErrorDescarga(f"No encontré una versión para Windows de {paquete} {mayor}.x en PyPI.")


def componentes_gpu_instalados(carpeta: Path) -> bool:
    from .entorno import DLL_CUBLAS, DLL_CUDNN
    carpeta = Path(carpeta)
    return (carpeta / DLL_CUBLAS).is_file() and (carpeta / DLL_CUDNN).is_file()


def tamano_componentes_gpu() -> int:
    return sum(_rueda_windows(p, m)[2] for p, m in PAQUETES_GPU)


def descargar_componentes_gpu(carpeta: Path, progreso: Progreso,
                              cancelado: Cancelado = lambda: False) -> Path:
    carpeta = Path(carpeta)
    temporal = carpeta / ".descarga"
    temporal.mkdir(parents=True, exist_ok=True)
    ruedas = [(p, *_rueda_windows(p, m)) for p, m in PAQUETES_GPU]
    total = sum(t for *_, t in ruedas)
    acumulado = 0
    versiones = {}
    for paquete, version, url, tam in ruedas:
        rueda = temporal / f"{paquete}-{version}.whl"
        base = acumulado
        descargar_archivo(url, rueda, tam or None,
                          lambda h, base=base, p=paquete: progreso(base + h, total, p),
                          cancelado)
        acumulado += tam
        progreso(acumulado, total, f"Extrayendo {paquete}…")
        with zipfile.ZipFile(rueda) as z:
            for nombre in z.namelist():
                if nombre.lower().endswith(".dll") and "/bin/" in nombre.replace("\\", "/"):
                    if cancelado():
                        raise DescargaCancelada()
                    destino = carpeta / Path(nombre).name
                    with z.open(nombre) as origen, open(destino, "wb") as salida:
                        shutil.copyfileobj(origen, salida, BLOQUE)
        rueda.unlink(missing_ok=True)
        versiones[paquete] = version
    shutil.rmtree(temporal, ignore_errors=True)
    (carpeta / "versiones.json").write_text(json.dumps(versiones, indent=2), encoding="utf-8")
    if not componentes_gpu_instalados(carpeta):
        raise ErrorDescarga("Se descargaron los paquetes pero faltan las DLL esperadas.")
    progreso(total, total, "listo")
    return carpeta


# --------------------------------------------------------------------------- #
# Acelerador de Parakeet para GPU (plugin TensorRT RTX de ONNX Runtime, PyPI)
# --------------------------------------------------------------------------- #
# Versión fija y probada: el paquete todavía está en alfa. Trae su propio runtime
# (TensorRT RTX y cudart): no necesita cuBLAS ni cuDNN.
PAQUETE_TRT_RTX = "onnxruntime-ep-nv-tensorrt-rtx-cu12"
VERSION_TRT_RTX = "0.5.1"
_CARPETA_EN_RUEDA = "onnxruntime_ep_nv_tensorrt_rtx/"


def _rueda_version(paquete: str, version: str) -> tuple[str, int, str]:
    """(url, tamaño, sha256) de la rueda win_amd64 de una versión exacta."""
    datos = obtener_json(f"https://pypi.org/pypi/{paquete}/{version}/json")
    for f in datos.get("urls", []):
        if f.get("filename", "").endswith("win_amd64.whl") and not f.get("yanked"):
            return f["url"], int(f.get("size") or 0), (f.get("digests") or {}).get("sha256", "")
    raise ErrorDescarga(f"No encontré la versión para Windows de {paquete} {version} en PyPI.")


def gpu_parakeet_instalado(carpeta: Path) -> bool:
    from .entorno import DLL_TRT_RTX
    return (Path(carpeta) / DLL_TRT_RTX).is_file()


def tamano_gpu_parakeet() -> int:
    return _rueda_version(PAQUETE_TRT_RTX, VERSION_TRT_RTX)[1]


def _sha256(ruta: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(BLOQUE), b""):
            h.update(bloque)
    return h.hexdigest()


def descargar_gpu_parakeet(carpeta: Path, progreso: Progreso,
                           cancelado: Cancelado = lambda: False) -> Path:
    """Descarga el plugin TensorRT RTX y extrae sus DLL en `carpeta`."""
    carpeta = Path(carpeta)
    temporal = carpeta / ".descarga"
    temporal.mkdir(parents=True, exist_ok=True)
    url, tam, sha = _rueda_version(PAQUETE_TRT_RTX, VERSION_TRT_RTX)
    rueda = temporal / f"{PAQUETE_TRT_RTX}-{VERSION_TRT_RTX}.whl"
    descargar_archivo(url, rueda, tam or None, lambda h: progreso(h, tam, PAQUETE_TRT_RTX), cancelado)
    if sha and _sha256(rueda) != sha:
        rueda.unlink(missing_ok=True)
        raise ErrorDescarga(f"El archivo descargado de {PAQUETE_TRT_RTX} está dañado. Probá de nuevo.")
    progreso(tam, tam, "Extrayendo el acelerador TensorRT RTX…")
    with zipfile.ZipFile(rueda) as z:
        for nombre in z.namelist():
            if not nombre.startswith(_CARPETA_EN_RUEDA) or nombre.endswith((".py", "/")):
                continue
            if cancelado():
                raise DescargaCancelada()
            destino = carpeta / Path(nombre).name
            with z.open(nombre) as origen, open(destino, "wb") as salida:
                shutil.copyfileobj(origen, salida, BLOQUE)
    rueda.unlink(missing_ok=True)
    shutil.rmtree(temporal, ignore_errors=True)
    (carpeta / "versiones.json").write_text(json.dumps({PAQUETE_TRT_RTX: VERSION_TRT_RTX}, indent=2),
                                            encoding="utf-8")
    if not gpu_parakeet_instalado(carpeta):
        raise ErrorDescarga("Se descargó el paquete pero falta la DLL del acelerador.")
    progreso(tam, tam, "listo")
    return carpeta
