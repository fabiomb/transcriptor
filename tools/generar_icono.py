"""Genera assets/transcriptor.ico y assets/transcriptor.png a partir del ícono dibujado en la app."""
from __future__ import annotations

import io
import os
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def main() -> None:
    from PIL import Image
    from PySide6.QtCore import QBuffer, QIODevice
    from PySide6.QtGui import QGuiApplication

    from app.gui.estilo import pixmap_icono

    app = QGuiApplication([])  # necesaria para QPixmap
    app.setApplicationName("generar_icono")
    destino = RAIZ / "assets"
    destino.mkdir(exist_ok=True)

    def a_pil(lado: int) -> Image.Image:
        buf = QBuffer()
        buf.open(QIODevice.WriteOnly)
        pixmap_icono(lado).save(buf, "PNG")
        return Image.open(io.BytesIO(bytes(buf.data()))).convert("RGBA")

    grande = a_pil(256)
    grande.save(destino / "transcriptor.png")
    tamanos = [16, 20, 24, 32, 40, 48, 64, 128, 256]
    # Cada tamaño dibujado a su resolución (más nítido que reescalar).
    imagenes = {t: a_pil(t) for t in tamanos}
    imagenes[256].save(destino / "transcriptor.ico", format="ICO",
                       sizes=[(t, t) for t in tamanos],
                       append_images=[imagenes[t] for t in tamanos if t != 256])
    print(f"Ícono generado en {destino}")


if __name__ == "__main__":
    main()
