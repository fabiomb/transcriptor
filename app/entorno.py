"""Preparación del entorno de ejecución: consola, PyAV, librerías CUDA y detección de GPU."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

DLL_CUBLAS = "cublas64_12.dll"
DLL_CUDNN = "cudnn64_9.dll"
_dirs_registrados: set[str] = set()


def asegurar_flujos() -> None:
    """En apps sin consola (pythonw / exe con ventana) stdout/stderr son None."""
    for nombre in ("stdout", "stderr"):
        if getattr(sys, nombre) is None:
            setattr(sys, nombre, open(os.devnull, "w", encoding="utf-8"))
        else:
            try:
                getattr(sys, nombre).reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def parchear_pyav() -> None:
    """
    PyAV 19+ eliminó el argumento `metadata_errors` de av.open(), pero
    faster-whisper (al menos hasta 1.2.1) lo sigue pasando.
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


def _carpetas_nvidia_pip() -> list[Path]:
    import site

    rutas = []
    try:
        rutas += list(site.getsitepackages())
    except Exception:
        pass
    try:
        rutas.append(site.getusersitepackages())
    except Exception:
        pass
    rutas.append(str(Path(sys.prefix) / "Lib" / "site-packages"))
    if getattr(sys, "_MEIPASS", None):
        rutas.append(sys._MEIPASS)

    encontradas = []
    for sp in rutas:
        nvidia = Path(sp) / "nvidia"
        if nvidia.is_dir():
            encontradas += [p for p in nvidia.glob("*/bin") if p.is_dir()]
    return encontradas


def registrar_dlls_cuda(carpeta_cuda: Path | None = None) -> bool:
    """
    Windows: agrega al buscador de DLL la carpeta de componentes GPU de la app
    y las de los paquetes pip nvidia-*. Debe llamarse antes de importar ctranslate2.
    Devuelve True si están cuBLAS 12 y cuDNN 9.
    """
    if os.name != "nt":
        return True

    candidatas = []
    if carpeta_cuda and Path(carpeta_cuda).is_dir():
        candidatas.append(Path(carpeta_cuda))
    candidatas += _carpetas_nvidia_pip()

    for carpeta in candidatas:
        clave = str(carpeta).lower()
        if clave in _dirs_registrados:
            continue
        _dirs_registrados.add(clave)
        os.environ["PATH"] = str(carpeta) + os.pathsep + os.environ.get("PATH", "")
        try:
            os.add_dll_directory(str(carpeta))
        except Exception:
            pass
    return librerias_cuda_presentes()


def librerias_cuda_presentes() -> bool:
    if os.name != "nt":
        return True

    def existe(nombre):
        return any(c and (Path(c) / nombre).exists()
                   for c in os.environ.get("PATH", "").split(os.pathsep))

    return existe(DLL_CUBLAS) and existe(DLL_CUDNN)


def contar_gpus() -> int:
    try:
        import ctranslate2
        return int(ctranslate2.get_cuda_device_count())
    except Exception:
        return 0


def nombre_gpu() -> str | None:
    try:
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5, creationflags=flags,
        )
        nombre = r.stdout.strip().splitlines()[0].strip() if r.returncode == 0 and r.stdout.strip() else ""
        return nombre or None
    except Exception:
        return None


def resolver_dispositivo(pedido: str, carpeta_cuda: Path | None = None) -> tuple[str, str | None]:
    """Devuelve (dispositivo, aviso)."""
    libs = registrar_dlls_cuda(carpeta_cuda)
    if pedido == "cpu":
        return "cpu", None
    gpus = contar_gpus()
    if pedido == "cuda":
        if gpus == 0:
            return "cpu", "Se pidió GPU pero no hay una GPU NVIDIA compatible; se usa CPU."
        if not libs:
            return "cpu", ("Faltan los componentes CUDA (cuBLAS/cuDNN); se usa CPU. "
                           "Podés descargarlos desde «Modelos y GPU».")
        return "cuda", None
    # auto
    if gpus > 0 and libs:
        return "cuda", None
    if gpus > 0:
        return "cpu", ("Hay una GPU NVIDIA pero faltan los componentes CUDA; se usa CPU. "
                       "Podés descargarlos desde «Modelos y GPU».")
    return "cpu", None


# --------------------------------------------------------------------------- #
# Parakeet en GPU: plugin TensorRT RTX de ONNX Runtime (NVIDIA RTX serie 30 o posterior)
# --------------------------------------------------------------------------- #
EP_TRT_RTX = "NvTensorRTRTXExecutionProvider"
DLL_TRT_RTX = "onnxruntime_providers_nv_tensorrt_rtx.dll"
# ONNX Runtime usa el nombre de registro como ep_name de los dispositivos del plugin:
# tiene que coincidir con EP_TRT_RTX o get_ep_devices() no los encuentra.
_REGISTRO_TRT_RTX = EP_TRT_RTX
_estado_trt_rtx: tuple[bool, str] | None = None


def ruta_plugin_trt_rtx(carpeta: Path | None = None) -> Path | None:
    """
    Ubicación de la DLL del plugin: la carpeta descargada desde la app o, en un
    entorno de desarrollo, el paquete pip onnxruntime-ep-nv-tensorrt-rtx(-cu12).
    """
    if carpeta and (Path(carpeta) / DLL_TRT_RTX).is_file():
        return Path(carpeta) / DLL_TRT_RTX
    try:
        import onnxruntime_ep_nv_tensorrt_rtx as paquete
        return Path(paquete.get_library_path())
    except Exception:
        pass
    return None


def registrar_trt_rtx(carpeta: Path | None = None) -> tuple[bool, str]:
    """
    Registra el plugin TensorRT RTX en ONNX Runtime y comprueba que haya una GPU
    compatible. Devuelve (ok, motivo); motivo == "" si el plugin no está instalado.
    El resultado se recuerda: ONNX Runtime no permite registrar dos veces.
    """
    global _estado_trt_rtx
    if _estado_trt_rtx is not None:
        return _estado_trt_rtx
    dll = ruta_plugin_trt_rtx(carpeta)
    if dll is None:
        return False, ""
    try:
        import onnxruntime as ort

        if not hasattr(ort, "register_execution_provider_library"):
            _estado_trt_rtx = (False, f"ONNX Runtime {ort.__version__} no admite plugins (hace falta 1.24 o más).")
            return _estado_trt_rtx
        if os.name == "nt":
            os.environ["PATH"] = str(dll.parent) + os.pathsep + os.environ.get("PATH", "")
            try:
                os.add_dll_directory(str(dll.parent))
            except Exception:
                pass
        ort.register_execution_provider_library(_REGISTRO_TRT_RTX, str(dll))
        # TensorRT RTX llena la consola de advertencias al compilar: mostrar solo errores.
        ort.set_default_logger_severity(3)
        dispositivos = [d for d in ort.get_ep_devices() if d.ep_name == EP_TRT_RTX]
        if not dispositivos:
            _estado_trt_rtx = (False, "No hay una GPU NVIDIA RTX compatible (serie 30 o posterior) "
                                      "o el driver de NVIDIA está desactualizado.")
        else:
            _estado_trt_rtx = (True, "")
    except Exception as e:
        _estado_trt_rtx = (False, f"No se pudo cargar el acelerador TensorRT RTX: {e}")
    return _estado_trt_rtx
