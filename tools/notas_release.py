"""Imprime las notas de una versión (sección de CHANGELOG.md) más las instrucciones de descarga."""
from __future__ import annotations

import re
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent


def seccion(version: str) -> str:
    texto = (RAIZ / "CHANGELOG.md").read_text(encoding="utf-8")
    m = re.search(rf"^## \[{re.escape(version)}\][^\n]*\n(.*?)(?=^## \[|\Z)", texto, re.S | re.M)
    return m.group(1).strip() if m else ""


def main() -> None:
    version = sys.argv[1]
    print(f"""## Descarga

| Archivo | Para quién |
|---|---|
| `Transcriptor-{version}-setup.exe` | **Recomendado.** Instalador para Windows 10/11 (no requiere administrador). |
| `Transcriptor-{version}-windows-x64-portable.zip` | Versión portable: descomprimir y abrir `Transcriptor.exe`. |

La primera vez, la app te pide descargar un modelo (**Parakeet v3**, ~670 MB, es el recomendado).

> Windows SmartScreen puede advertir que la app no es de un editor conocido (el ejecutable no está
> firmado). Para continuar: «Más información» → «Ejecutar de todas formas».

{seccion(version)}
""")


if __name__ == "__main__":
    main()
