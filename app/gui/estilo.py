"""Ícono y estilos de la interfaz."""
from __future__ import annotations

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPixmap

COLOR_ACENTO = "#2563eb"
COLOR_OK = "#16a34a"
COLOR_ERROR = "#dc2626"
COLOR_AVISO = "#d97706"


def pixmap_icono(lado: int) -> QPixmap:
    """Ícono: cuadrado redondeado con una onda de audio."""
    pm = QPixmap(lado, lado)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    margen = lado * 0.04
    rect = QRectF(margen, margen, lado - 2 * margen, lado - 2 * margen)
    fondo = QPainterPath()
    fondo.addRoundedRect(rect, lado * 0.22, lado * 0.22)
    p.fillPath(fondo, QColor(COLOR_ACENTO))

    alturas = [0.22, 0.42, 0.62, 0.38, 0.54, 0.30, 0.18]
    n = len(alturas)
    ancho_barra = rect.width() * 0.075
    hueco = (rect.width() * 0.70 - n * ancho_barra) / (n - 1)
    x = rect.left() + rect.width() * 0.15
    cy = rect.center().y()
    p.setPen(Qt.NoPen)
    p.setBrush(QColor("white"))
    for h in alturas:
        alto = rect.height() * h
        p.drawRoundedRect(QRectF(x, cy - alto / 2, ancho_barra, alto), ancho_barra / 2, ancho_barra / 2)
        x += ancho_barra + hueco
    p.end()
    return pm


def icono_app() -> QIcon:
    icono = QIcon()
    for lado in (16, 24, 32, 48, 64, 128, 256):
        icono.addPixmap(pixmap_icono(lado))
    return icono


HOJA_ESTILO = f"""
QPushButton#principal {{
    background-color: {COLOR_ACENTO};
    color: white;
    font-weight: bold;
    padding: 6px 18px;
    border-radius: 4px;
    border: none;
}}
QPushButton#principal:hover {{ background-color: #1d4ed8; }}
QPushButton#principal:disabled {{ background-color: #94a3b8; }}
QLabel#titulo {{ font-size: 15px; font-weight: bold; }}
QLabel#tenue {{ color: palette(placeholder-text); }}
"""
