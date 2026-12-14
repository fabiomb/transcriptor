"""Tareas en segundo plano: transcripción (proceso aparte) y descargas (hilo)."""
from __future__ import annotations

import multiprocessing as mp
import queue
from typing import Callable

from PySide6.QtCore import QObject, QThread, QTimer, Signal

from .. import descargas, motor


class ProcesoTranscripcion(QObject):
    """Lanza motor.proceso_hijo en otro proceso y reenvía sus mensajes como señales."""

    mensaje = Signal(str, dict)          # tipo, datos
    terminado = Signal(bool, str)        # ok, motivo ("", "cancelado", mensaje de error)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._ctx = mp.get_context("spawn")
        self._proceso = None
        self._cola = None
        self._finalizado = False
        self._timer = QTimer(self)
        self._timer.setInterval(40)
        self._timer.timeout.connect(self._leer)

    @property
    def activo(self) -> bool:
        return self._proceso is not None and not self._finalizado

    def iniciar(self, trabajo: motor.Trabajo) -> None:
        self._finalizado = False
        self._cola = self._ctx.Queue()
        self._proceso = self._ctx.Process(
            target=motor.proceso_hijo, args=(trabajo.a_dict(), self._cola),
            name="transcriptor-motor", daemon=True,
        )
        self._proceso.start()
        self._timer.start()

    def cancelar(self) -> None:
        if not self.activo:
            return
        self._detener_proceso()
        self._terminar(False, "cancelado")

    def _detener_proceso(self) -> None:
        p = self._proceso
        if p is not None and p.is_alive():
            p.terminate()
            p.join(3)
            if p.is_alive():
                p.kill()
                p.join(2)

    def _leer(self) -> None:
        if self._finalizado:
            return
        for _ in range(500):
            try:
                tipo, datos = self._cola.get_nowait()
            except queue.Empty:
                break
            except (EOFError, OSError):
                break
            if tipo == "fin":
                self._terminar(True, "")
                return
            if tipo == "fatal":
                self.mensaje.emit(tipo, datos)
                self._terminar(False, datos.get("mensaje", "Error desconocido"))
                return
            self.mensaje.emit(tipo, datos)

        if self._proceso is not None and not self._proceso.is_alive() and not self._finalizado:
            # Vaciar lo que haya quedado antes de declarar el cierre inesperado.
            try:
                while True:
                    tipo, datos = self._cola.get(timeout=0.2)
                    if tipo == "fin":
                        self._terminar(True, "")
                        return
                    self.mensaje.emit(tipo, datos)
            except (queue.Empty, EOFError, OSError):
                pass
            codigo = self._proceso.exitcode
            self._terminar(False, f"El motor de transcripción se cerró inesperadamente (código {codigo}). "
                                  "Si estabas usando GPU, probá con «CPU».")

    def _terminar(self, ok: bool, motivo: str) -> None:
        self._finalizado = True
        self._timer.stop()
        if self._proceso is not None:
            self._proceso.join(1)
        if self._cola is not None:
            try:
                self._cola.close()
                self._cola.cancel_join_thread()
            except Exception:
                pass
        self._proceso = None
        self.terminado.emit(ok, motivo)


class HiloDescarga(QThread):
    """Ejecuta una descarga (modelo o componentes GPU) con progreso y cancelación."""

    progreso = Signal(object, object, str)   # hecho, total, detalle (object: admite >2 GB)
    resultado = Signal(bool, str)            # ok, mensaje

    def __init__(self, funcion: Callable, *args, parent=None):
        super().__init__(parent)
        self._funcion = funcion
        self._args = args
        self._cancelar = False

    def cancelar(self) -> None:
        self._cancelar = True

    def run(self) -> None:
        try:
            self._funcion(*self._args, progreso=self.progreso.emit,
                          cancelado=lambda: self._cancelar)
            self.resultado.emit(True, "")
        except descargas.DescargaCancelada:
            self.resultado.emit(False, "cancelado")
        except Exception as e:
            self.resultado.emit(False, str(e))
