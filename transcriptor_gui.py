"""Transcriptor: interfaz gráfica. Punto de entrada."""
from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
import traceback
from pathlib import Path


def _argumentos(argv: list[str]):
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("archivos", nargs="*")
    # Prueba automática (CI): transcribe un audio con la GUI y escribe un informe JSON.
    p.add_argument("--autoprueba", metavar="AUDIO")
    p.add_argument("--modelo", default="parakeet-v3")
    p.add_argument("--informe", default="autoprueba.json")
    args, _ = p.parse_known_args(argv)
    return args


def _autoprueba(app, ventana, args) -> None:
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QMessageBox

    from app import catalogo

    resultado: dict = {"ok": False, "modelo": args.modelo, "dialogos": []}

    def terminar(codigo: int) -> None:
        Path(args.informe).write_text(json.dumps(resultado, ensure_ascii=False, indent=2), encoding="utf-8")
        app.exit(codigo)

    def sin_dialogo(*a, **k):  # ningún diálogo modal debe bloquear la prueba
        resultado["dialogos"].append(" | ".join(str(x) for x in a[1:3]))
        return QMessageBox.No

    for nombre in ("information", "warning", "critical", "question"):
        setattr(QMessageBox, nombre, staticmethod(sin_dialogo))

    raiz = ventana.config.carpeta_modelos_efectiva()
    if not catalogo.esta_instalado(args.modelo, raiz):
        resultado["error"] = f"El modelo {args.modelo} no está instalado en {raiz}"
        QTimer.singleShot(0, lambda: terminar(2))
        return

    ventana._seleccionar(ventana.cmb_modelo, args.modelo)
    ventana._agregar_rutas([args.autoprueba])

    def fin(ok: bool, motivo: str) -> None:
        a = ventana.archivos[0] if ventana.archivos else None
        resultado.update(
            ok=bool(ok and a and a.estado == "listo"),
            motivo=motivo,
            estado=a.estado if a else None,
            error=a.error if a else None,
            segmentos=len(a.segmentos) if a else 0,
            texto=" ".join(s.texto for s in a.segmentos) if a else "",
            salidas=a.salidas if a else [],
            motor=ventana.lbl_motor.text(),
        )
        terminar(0 if resultado["ok"] else 1)

    ventana.proceso.terminado.connect(fin)
    QTimer.singleShot(500, ventana._iniciar)
    QTimer.singleShot(15 * 60 * 1000, lambda: (resultado.update(error="tiempo agotado"), terminar(3)))


def main() -> int:
    multiprocessing.freeze_support()   # necesario en el ejecutable (proceso del motor)

    from app import NOMBRE_APP, VERSION, rutas
    from app.entorno import asegurar_flujos
    asegurar_flujos()
    args = _argumentos(sys.argv[1:])

    if sys.platform == "win32":
        try:  # ícono y agrupación propios en la barra de tareas
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(f"fabiomb.transcriptor.{VERSION}")
        except Exception:
            pass

    from PySide6.QtWidgets import QApplication, QMessageBox

    from app.config import Config
    from app.gui.estilo import HOJA_ESTILO, icono_app
    from app.gui.ventana import VentanaPrincipal

    app = QApplication(sys.argv)
    app.setApplicationName(NOMBRE_APP)
    app.setApplicationVersion(VERSION)
    app.setWindowIcon(icono_app())
    app.setStyleSheet(HOJA_ESTILO)

    def excepcion_no_controlada(tipo, valor, tb):
        detalle = "".join(traceback.format_exception(tipo, valor, tb))
        try:
            with open(rutas.archivo_log(), "a", encoding="utf-8") as f:
                f.write(f"\n--- error no controlado ---\n{detalle}\n")
        except OSError:
            pass
        if args.autoprueba:
            print(detalle, file=sys.stderr)
            app.exit(4)
            return
        QMessageBox.critical(None, NOMBRE_APP, f"Ocurrió un error inesperado:\n\n{valor}\n\n"
                                               f"Detalle en: {rutas.archivo_log()}")

    sys.excepthook = excepcion_no_controlada

    ventana = VentanaPrincipal(Config.cargar(), [] if args.autoprueba else args.archivos)
    ventana.show()
    if args.autoprueba:
        _autoprueba(app, ventana, args)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
