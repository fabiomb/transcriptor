"""El plugin TensorRT RTX debe registrarse con el mismo nombre que se busca en get_ep_devices()."""
import sys
import types

from app import entorno


def test_registro_usa_nombre_del_ep(tmp_path, monkeypatch):
    (tmp_path / entorno.DLL_TRT_RTX).write_bytes(b"")
    registrados = []
    falso = types.SimpleNamespace(
        __version__="1.32.0",
        register_execution_provider_library=lambda nombre, ruta: registrados.append(nombre),
        # Como ONNX Runtime 1.32: el ep_name de los dispositivos es el nombre de registro.
        get_ep_devices=lambda: [types.SimpleNamespace(ep_name=n) for n in registrados],
        set_default_logger_severity=lambda nivel: None,
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", falso)
    monkeypatch.setattr(entorno, "_estado_trt_rtx", None)

    assert entorno.registrar_trt_rtx(tmp_path) == (True, "")
    assert registrados == [entorno.EP_TRT_RTX]
