"""Widgets propios: lista de archivos con arrastrar y soltar."""
from __future__ import annotations

from PySide6.QtCore import QRect, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QAbstractItemView, QHeaderView, QTreeWidget


class ListaArchivos(QTreeWidget):
    """Lista de archivos a transcribir. Acepta arrastrar archivos y carpetas."""

    rutasSoltadas = Signal(list)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setColumnCount(2)
        self.setHeaderLabels(["Archivo", "Estado"])
        self.setRootIsDecorated(False)
        self.setUniformRowHeights(True)
        self.setAlternatingRowColors(True)
        self.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.setAcceptDrops(True)
        self.setDragDropMode(QAbstractItemView.DropOnly)
        self.setDropIndicatorShown(False)
        cab = self.header()
        cab.setStretchLastSection(False)
        cab.setSectionResizeMode(0, QHeaderView.Stretch)
        cab.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self._arrastrando = False

    # --- arrastrar y soltar --------------------------------------------
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            self._arrastrando = True
            self.viewport().update()
            e.acceptProposedAction()
        else:
            e.ignore()

    def dragMoveEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()
        else:
            e.ignore()

    def dragLeaveEvent(self, e):
        self._arrastrando = False
        self.viewport().update()
        super().dragLeaveEvent(e)

    def dropEvent(self, e):
        self._arrastrando = False
        self.viewport().update()
        rutas = [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]
        if rutas:
            e.acceptProposedAction()
            self.rutasSoltadas.emit(rutas)
        else:
            e.ignore()

    def mimeTypes(self):
        return ["text/uri-list"]

    # --- texto de ayuda cuando está vacía ---------------------------------
    def paintEvent(self, e):
        super().paintEvent(e)
        if self.topLevelItemCount() and not self._arrastrando:
            return
        p = QPainter(self.viewport())
        p.setRenderHint(QPainter.Antialiasing)
        r = self.viewport().rect().adjusted(10, 10, -10, -10)
        color = self.palette().placeholderText().color()
        if self._arrastrando:
            color = QColor("#2563eb")
            p.fillRect(r, QColor(37, 99, 235, 25))
        pen = QPen(color, 1.5, Qt.DashLine)
        p.setPen(pen)
        p.drawRoundedRect(r, 8, 8)
        if not self.topLevelItemCount() or self._arrastrando:
            f = QFont(self.font())
            f.setPointSizeF(f.pointSizeF() * 1.15)
            p.setFont(f)
            p.setPen(color)
            texto = ("Soltá los archivos acá" if self._arrastrando else
                     "Arrastrá audios, videos o carpetas acá\n\no usá «Agregar archivos…»")
            p.drawText(QRect(r), Qt.AlignCenter | Qt.TextWordWrap, texto)
        p.end()
