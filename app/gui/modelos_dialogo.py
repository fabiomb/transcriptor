"""Diálogo «Modelos y GPU»: descargar/eliminar modelos, componentes CUDA y el acelerador de Parakeet."""
from __future__ import annotations

import os
import time
from pathlib import Path

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView, QDialog, QDialogButtonBox, QFileDialog, QGroupBox, QHBoxLayout,
    QHeaderView, QLabel, QMessageBox, QProgressBar, QPushButton, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

from .. import catalogo, descargas, rutas
from ..catalogo import formatear_tamano
from ..config import Config
from .estilo import COLOR_OK
from .trabajos import HiloDescarga


class DialogoModelos(QDialog):
    modelosCambiados = Signal()

    def __init__(self, config: Config, info_gpu: dict, parent=None, descargar_al_abrir: str | None = None):
        super().__init__(parent)
        self.setWindowTitle("Modelos y GPU")
        self.resize(860, 560)
        self.config = config
        self.info_gpu = info_gpu
        self._hilo: HiloDescarga | None = None
        self._descargando: str | None = None
        self._inicio = 0.0

        layout = QVBoxLayout(self)

        # --- Modelos ---------------------------------------------------
        grupo = QGroupBox("Modelos de transcripción")
        g = QVBoxLayout(grupo)
        ayuda = QLabel("<b>Parakeet v3</b> (NVIDIA, 2025) es el más nuevo: muy preciso y rápido incluso en CPU, "
                       "para 25 idiomas europeos (incluye español e inglés). "
                       "<b>Whisper</b> cubre 99 idiomas; <b>large-v3</b> es el más preciso y "
                       "<b>large-v3-turbo</b> el más rápido de los grandes.")
        ayuda.setWordWrap(True)
        g.addWidget(ayuda)

        self.tabla = QTableWidget(0, 5)
        self.tabla.setHorizontalHeaderLabels(["Modelo", "Tamaño", "Descripción", "Estado", ""])
        self.tabla.verticalHeader().setVisible(False)
        self.tabla.setSelectionMode(QAbstractItemView.NoSelection)
        self.tabla.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.tabla.setFocusPolicy(Qt.NoFocus)
        cab = self.tabla.horizontalHeader()
        cab.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        cab.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        cab.setSectionResizeMode(2, QHeaderView.Stretch)
        cab.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        cab.setSectionResizeMode(4, QHeaderView.ResizeToContents)
        g.addWidget(self.tabla, 1)

        fila = QHBoxLayout()
        self.lbl_carpeta = QLabel()
        self.lbl_carpeta.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.lbl_carpeta.setWordWrap(True)
        btn_abrir = QPushButton("Abrir carpeta")
        btn_abrir.clicked.connect(self._abrir_carpeta)
        self.btn_cambiar = QPushButton("Cambiar…")
        self.btn_cambiar.clicked.connect(self._cambiar_carpeta)
        fila.addWidget(self.lbl_carpeta, 1)
        fila.addWidget(btn_abrir)
        fila.addWidget(self.btn_cambiar)
        g.addLayout(fila)
        layout.addWidget(grupo, 1)

        # --- GPU -------------------------------------------------------
        grupo_gpu = QGroupBox("Aceleración por GPU (NVIDIA)")
        gv = QVBoxLayout(grupo_gpu)
        gg = QHBoxLayout()
        self.lbl_gpu = QLabel()
        self.lbl_gpu.setWordWrap(True)
        self.btn_gpu = QPushButton()
        self.btn_gpu.clicked.connect(self._accion_gpu)
        gg.addWidget(self.lbl_gpu, 1)
        gg.addWidget(self.btn_gpu)
        gv.addLayout(gg)
        gp = QHBoxLayout()
        self.lbl_gpu_parakeet = QLabel()
        self.lbl_gpu_parakeet.setWordWrap(True)
        self.btn_gpu_parakeet = QPushButton()
        self.btn_gpu_parakeet.clicked.connect(self._accion_gpu_parakeet)
        gp.addWidget(self.lbl_gpu_parakeet, 1)
        gp.addWidget(self.btn_gpu_parakeet)
        gv.addLayout(gp)
        layout.addWidget(grupo_gpu)

        # --- Progreso --------------------------------------------------
        self.panel_progreso = QWidget()
        pp = QVBoxLayout(self.panel_progreso)
        pp.setContentsMargins(0, 0, 0, 0)
        self.lbl_progreso = QLabel()
        fila_p = QHBoxLayout()
        self.barra = QProgressBar()
        self.barra.setRange(0, 1000)
        self.btn_cancelar = QPushButton("Cancelar descarga")
        self.btn_cancelar.clicked.connect(self._cancelar)
        fila_p.addWidget(self.barra, 1)
        fila_p.addWidget(self.btn_cancelar)
        pp.addWidget(self.lbl_progreso)
        pp.addLayout(fila_p)
        self.panel_progreso.setVisible(False)
        layout.addWidget(self.panel_progreso)

        botones = QDialogButtonBox(QDialogButtonBox.Close)
        botones.button(QDialogButtonBox.Close).setText("Cerrar")
        botones.rejected.connect(self.reject)
        layout.addWidget(botones)

        self._refrescar()
        if descargar_al_abrir:
            info = catalogo.obtener(descargar_al_abrir)
            if info and not catalogo.esta_instalado(info.clave, self._raiz()):
                self._descargar_modelo(info.clave)

    # ------------------------------------------------------------------ #
    def _raiz(self) -> Path:
        return self.config.carpeta_modelos_efectiva()

    def _refrescar(self) -> None:
        raiz = self._raiz()
        ocupado = self._hilo is not None
        claves = [m.clave for m in catalogo.CATALOGO] + catalogo.modelos_extra(raiz)
        self.tabla.setRowCount(len(claves))
        for fila, clave in enumerate(claves):
            info = catalogo.obtener(clave)
            instalado = catalogo.esta_instalado(clave, raiz)
            nombre = (info.nombre_visible if info else clave) + ("  ★" if info and info.recomendado else "")
            celdas = [
                nombre,
                info.tamano_texto if info else "—",
                info.descripcion if info else "Modelo agregado manualmente.",
                "Instalado" if instalado else ("Descargando…" if self._descargando == clave else "No descargado"),
            ]
            for col, texto in enumerate(celdas):
                item = QTableWidgetItem(texto)
                if col == 3 and instalado:
                    item.setForeground(Qt.GlobalColor.darkGreen)
                self.tabla.setItem(fila, col, item)

            if instalado:
                boton = QPushButton("Eliminar")
                boton.clicked.connect(lambda _=False, c=clave: self._eliminar_modelo(c))
            else:
                boton = QPushButton("Descargar")
                boton.clicked.connect(lambda _=False, c=clave: self._descargar_modelo(c))
                boton.setEnabled(info is not None)
            boton.setEnabled(boton.isEnabled() and not ocupado)
            self.tabla.setCellWidget(fila, 4, boton)
        self.tabla.resizeRowsToContents()

        self.lbl_carpeta.setText(f"Carpeta de modelos: <b>{raiz}</b>")
        self.btn_cambiar.setEnabled(not ocupado)
        self._refrescar_gpu()

    def _refrescar_gpu(self) -> None:
        ocupado = self._hilo is not None
        nombre = self.info_gpu.get("nombre")
        gpus = self.info_gpu.get("gpus", 0)
        carpeta = rutas.carpeta_cuda()
        if os.name != "nt":
            self.lbl_gpu.setText("En este sistema se usan las librerías CUDA instaladas en el sistema.")
            self.btn_gpu.setVisible(False)
            self.lbl_gpu_parakeet.setVisible(False)
            self.btn_gpu_parakeet.setVisible(False)
            return
        instalados = descargas.componentes_gpu_instalados(carpeta)
        pip = self.info_gpu.get("libs_pip", False)
        if not gpus:
            estado = "No se detectó una GPU NVIDIA compatible: se usará la CPU."
        else:
            estado = f"GPU detectada: <b>{nombre or 'NVIDIA'}</b>. "
            if instalados:
                estado += f"<span style='color:{COLOR_OK}'>Componentes CUDA instalados.</span>"
            elif pip:
                estado += f"<span style='color:{COLOR_OK}'>Componentes CUDA disponibles (entorno Python).</span>"
            else:
                estado += ("Para usarla con Whisper hacen falta los componentes CUDA "
                           "(cuBLAS y cuDNN de NVIDIA, unos 1,2 GB).")
        self.lbl_gpu.setText(estado)
        self.btn_gpu.setVisible(bool(gpus) or instalados)
        self.btn_gpu.setText("Eliminar componentes" if instalados else "Descargar componentes")
        self.btn_gpu.setEnabled(not ocupado)

        # Parakeet: plugin TensorRT RTX (independiente de cuBLAS/cuDNN).
        acelerador = descargas.gpu_parakeet_instalado(rutas.carpeta_gpu_parakeet())
        if acelerador:
            texto = (f"<b>Parakeet en GPU:</b> <span style='color:{COLOR_OK}'>acelerador TensorRT RTX "
                     "instalado.</span> Requiere una GPU NVIDIA RTX serie 30 o posterior.")
        else:
            texto = ("<b>Parakeet en GPU:</b> con una GPU NVIDIA RTX serie 30 o posterior, el acelerador "
                     "TensorRT RTX (unos 105 MB) lo hace varias veces más rápido. "
                     "No necesita los componentes CUDA.")
        self.lbl_gpu_parakeet.setText(texto)
        self.lbl_gpu_parakeet.setVisible(bool(gpus) or acelerador)
        self.btn_gpu_parakeet.setVisible(bool(gpus) or acelerador)
        self.btn_gpu_parakeet.setText("Eliminar acelerador" if acelerador else "Descargar acelerador")
        self.btn_gpu_parakeet.setEnabled(not ocupado)

    # ------------------------------------------------------------------ #
    def _iniciar_hilo(self, descripcion: str, funcion, *args) -> None:
        self._hilo = HiloDescarga(funcion, *args, parent=self)
        self._hilo.progreso.connect(self._on_progreso)
        self._hilo.resultado.connect(self._on_resultado)
        self._inicio = time.time()
        self.lbl_progreso.setText(descripcion)
        self.barra.setValue(0)
        self.panel_progreso.setVisible(True)
        self.btn_cancelar.setEnabled(True)
        self._hilo.start()
        self._refrescar()

    def _descargar_modelo(self, clave: str) -> None:
        info = catalogo.obtener(clave)
        if info is None or self._hilo is not None:
            return
        self._descargando = clave
        destino = catalogo.carpeta_de(clave, self._raiz())
        self._descripcion = f"Descargando {info.nombre_visible} ({info.tamano_texto})"
        self._iniciar_hilo(self._descripcion, descargas.descargar_info, info, destino)

    def _accion_gpu(self) -> None:
        carpeta = rutas.carpeta_cuda()
        if descargas.componentes_gpu_instalados(carpeta):
            if QMessageBox.question(self, "Eliminar componentes",
                                    "¿Eliminar los componentes CUDA? La transcripción usará la CPU.") \
                    == QMessageBox.Yes:
                descargas.eliminar_carpeta(carpeta)
                self._refrescar()
            return
        self._descargando = "__gpu__"
        self._descripcion = "Descargando componentes CUDA de NVIDIA (cuBLAS y cuDNN)"
        self._iniciar_hilo(self._descripcion, descargas.descargar_componentes_gpu, carpeta)

    def _accion_gpu_parakeet(self) -> None:
        carpeta = rutas.carpeta_gpu_parakeet()
        if descargas.gpu_parakeet_instalado(carpeta):
            if QMessageBox.question(self, "Eliminar acelerador",
                                    "¿Eliminar el acelerador TensorRT RTX? Parakeet usará la CPU.") \
                    == QMessageBox.Yes:
                descargas.eliminar_carpeta(carpeta)
                if descargas.gpu_parakeet_instalado(carpeta):
                    QMessageBox.warning(self, "Eliminar acelerador",
                                        "No se pudo eliminar: cerrá las transcripciones en curso y probá de nuevo.")
                self._refrescar()
            return
        self._descargando = "__gpu_parakeet__"
        self._descripcion = "Descargando el acelerador TensorRT RTX para Parakeet"
        self._iniciar_hilo(self._descripcion, descargas.descargar_gpu_parakeet, carpeta)

    def _on_progreso(self, hecho, total, detalle: str) -> None:
        hecho, total = int(hecho), int(total)
        if total > 0:
            self.barra.setValue(int(hecho * 1000 / total))
            transcurrido = max(time.time() - self._inicio, 0.001)
            velocidad = hecho / transcurrido
            texto = f"{self._descripcion}: {formatear_tamano(hecho)} de {formatear_tamano(total)}"
            if velocidad > 0 and hecho < total:
                restante = (total - hecho) / velocidad
                m, s = divmod(int(restante), 60)
                texto += f" · {formatear_tamano(velocidad)}/s · quedan {m}:{s:02d}"
            if detalle.startswith("Extrayendo"):
                texto = detalle
            self.lbl_progreso.setText(texto)

    def _on_resultado(self, ok: bool, mensaje: str) -> None:
        hilo = self._hilo
        self._hilo = None
        era = self._descargando
        self._descargando = None
        if hilo is not None:
            hilo.wait(2000)
            hilo.deleteLater()
        self.panel_progreso.setVisible(False)
        if ok:
            self.modelosCambiados.emit()
            if era == "__gpu__":
                QMessageBox.information(self, "Componentes CUDA",
                                        "Listo. La próxima transcripción con Whisper va a usar la GPU.")
            elif era == "__gpu_parakeet__":
                QMessageBox.information(self, "Acelerador TensorRT RTX",
                                        "Listo. La próxima transcripción con Parakeet va a usar la GPU.\n"
                                        "La primera vez tarda un poco más: prepara el modelo para tu GPU "
                                        "y lo guarda para las siguientes.")
        elif mensaje != "cancelado":
            QMessageBox.warning(self, "No se pudo descargar",
                                f"{mensaje}\n\nPodés volver a intentarlo: la descarga sigue donde quedó.")
        self._refrescar()

    def _cancelar(self) -> None:
        if self._hilo is not None:
            self.btn_cancelar.setEnabled(False)
            self.lbl_progreso.setText("Cancelando…")
            self._hilo.cancelar()

    def _eliminar_modelo(self, clave: str) -> None:
        carpeta = catalogo.carpeta_de(clave, self._raiz())
        if QMessageBox.question(self, "Eliminar modelo",
                                f"¿Eliminar el modelo «{clave}»?\n{carpeta}") != QMessageBox.Yes:
            return
        descargas.eliminar_carpeta(carpeta)
        self.modelosCambiados.emit()
        self._refrescar()

    def _abrir_carpeta(self) -> None:
        raiz = self._raiz()
        raiz.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(raiz)))

    def _cambiar_carpeta(self) -> None:
        nueva = QFileDialog.getExistingDirectory(self, "Carpeta de modelos", str(self._raiz()))
        if not nueva:
            return
        self.config.carpeta_modelos = "" if Path(nueva) == Path(rutas.carpeta_modelos_defecto()) else nueva
        self.config.guardar()
        self.modelosCambiados.emit()
        self._refrescar()

    def _puede_cerrar(self) -> bool:
        if self._hilo is None:
            return True
        r = QMessageBox.question(self, "Descarga en curso",
                                 "Hay una descarga en curso. ¿Cancelarla y cerrar?\n"
                                 "(Lo descargado se conserva y se retoma la próxima vez.)")
        if r != QMessageBox.Yes:
            return False
        hilo = self._hilo
        hilo.cancelar()
        hilo.wait(15000)
        return True

    def reject(self) -> None:  # Esc, botón Cerrar y la X de la ventana
        if self._puede_cerrar():
            super().reject()
