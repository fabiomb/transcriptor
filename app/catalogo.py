"""Catálogo de modelos (Whisper y Parakeet) e idiomas."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

MOTOR_WHISPER = "whisper"
MOTOR_PARAKEET = "parakeet"
MARCA_COMPLETO = ".transcriptor-completo"

PATRONES_WHISPER = ("config.json", "preprocessor_config.json", "model.bin", "tokenizer.json", "vocabulary.*")

# Idiomas de Parakeet TDT 0.6B v3 (25 idiomas europeos).
IDIOMAS_PARAKEET = frozenset({
    "bg", "hr", "cs", "da", "nl", "en", "et", "fi", "fr", "de", "el", "hu", "it",
    "lv", "lt", "mt", "pl", "pt", "ro", "sk", "sl", "es", "sv", "ru", "uk",
})


@dataclass(frozen=True)
class ModeloInfo:
    clave: str
    repo: str
    tamano_mb: int
    descripcion: str
    recomendado: bool = False
    motor: str = MOTOR_WHISPER
    nombre: str = ""
    patrones: tuple = PATRONES_WHISPER          # archivos a descargar del repositorio
    requeridos: tuple = ("model.bin", "config.json")
    cuantizacion: str = ""                       # Parakeet: "int8" o "" (fp32)
    idiomas: frozenset | None = field(default=None)   # None = todos los de Whisper

    @property
    def tamano_texto(self) -> str:
        return ("~" if self.motor == MOTOR_PARAKEET else "") + formatear_tamano(self.tamano_mb * 1024 * 1024)

    @property
    def nombre_visible(self) -> str:
        return self.nombre or f"Whisper {self.clave}"

    def soporta_idioma(self, codigo: str) -> bool:
        return not codigo or self.idiomas is None or codigo in self.idiomas


_REPO_PARAKEET = "istupakov/parakeet-tdt-0.6b-v3-onnx"

CATALOGO: list[ModeloInfo] = [
    ModeloInfo("parakeet-v3", _REPO_PARAKEET, 670,
               "NVIDIA (2025). 25 idiomas europeos, incluidos español e inglés. "
               "Muy rápido incluso en CPU; detecta el idioma solo. Versión int8.",
               recomendado=True, motor=MOTOR_PARAKEET, nombre="Parakeet v3",
               patrones=("config.json", "vocab.txt", "encoder-model.int8.onnx*", "decoder_joint-model.int8.onnx*"),
               requeridos=("vocab.txt", "encoder-model.int8.onnx", "decoder_joint-model.int8.onnx"),
               cuantizacion="int8", idiomas=IDIOMAS_PARAKEET),
    ModeloInfo("parakeet-v3-fp32", _REPO_PARAKEET, 2450,
               "Parakeet v3 sin cuantizar: un poco más preciso que la versión int8, "
               "más pesado y más lento en CPU.",
               motor=MOTOR_PARAKEET, nombre="Parakeet v3 (precisión completa)",
               patrones=("config.json", "vocab.txt", "encoder-model.onnx*", "decoder_joint-model.onnx*"),
               requeridos=("vocab.txt", "encoder-model.onnx", "decoder_joint-model.onnx"),
               cuantizacion="", idiomas=IDIOMAS_PARAKEET),
    ModeloInfo("large-v3", "Systran/faster-whisper-large-v3", 3090,
               "OpenAI (2023). 99 idiomas. Máxima precisión de Whisper; ideal con GPU, lento en CPU.",
               recomendado=True),
    ModeloInfo("large-v3-turbo", "mobiuslabsgmbh/faster-whisper-large-v3-turbo", 1620,
               "Casi tan preciso como large-v3 y varias veces más rápido. 99 idiomas."),
    ModeloInfo("large-v2", "Systran/faster-whisper-large-v2", 3090,
               "Generación anterior; a veces rinde mejor con audio ruidoso."),
    ModeloInfo("medium", "Systran/faster-whisper-medium", 1530,
               "Buen equilibrio entre velocidad y precisión en CPU."),
    ModeloInfo("small", "Systran/faster-whisper-small", 484,
               "Rápido, precisión aceptable para audio claro."),
    ModeloInfo("base", "Systran/faster-whisper-base", 145,
               "Muy rápido; útil para pruebas."),
    ModeloInfo("tiny", "Systran/faster-whisper-tiny", 75,
               "El más liviano; precisión baja."),
]
_POR_CLAVE = {m.clave: m for m in CATALOGO}
ALIAS = {"turbo": "large-v3-turbo", "large": "large-v3", "parakeet": "parakeet-v3"}


def obtener(clave: str) -> ModeloInfo | None:
    return _POR_CLAVE.get(ALIAS.get(clave, clave))


def motor_de(clave: str) -> str:
    info = obtener(clave)
    return info.motor if info else MOTOR_WHISPER


def carpeta_de(clave: str, raiz: Path) -> Path:
    clave = ALIAS.get(clave, clave)
    return Path(raiz) / clave.replace("/", "__")


def modelo_completo(carpeta: Path, info: ModeloInfo | None = None) -> bool:
    carpeta = Path(carpeta)
    if info is not None and info.motor == MOTOR_PARAKEET:
        return (carpeta / MARCA_COMPLETO).is_file() and all((carpeta / r).is_file() for r in info.requeridos)
    return (carpeta / "model.bin").is_file() and (carpeta / "config.json").is_file()


def esta_instalado(clave: str, raiz: Path) -> bool:
    return modelo_completo(carpeta_de(clave, raiz), obtener(clave))


def modelos_extra(raiz: Path) -> list[str]:
    """Modelos Whisper completos en la carpeta que no están en el catálogo (agregados a mano)."""
    raiz = Path(raiz)
    if not raiz.is_dir():
        return []
    extra = []
    for sub in sorted(raiz.iterdir()):
        if sub.is_dir() and sub.name not in _POR_CLAVE and modelo_completo(sub):
            extra.append(sub.name)
    return extra


def formatear_tamano(n_bytes: float) -> str:
    n = float(n_bytes)
    for unidad in ("B", "KB", "MB", "GB"):
        if n < 1024 or unidad == "GB":
            if unidad in ("B", "KB", "MB"):
                return f"{n:.0f} {unidad}"
            return f"{n:.1f} {unidad}".replace(".", ",")
        n /= 1024
    return f"{n:.1f} GB"


# --------------------------------------------------------------------------- #
# Idiomas soportados por Whisper (código → nombre en español)
# --------------------------------------------------------------------------- #
IDIOMAS: dict[str, str] = {
    "af": "Afrikáans", "am": "Amárico", "ar": "Árabe", "as": "Asamés", "az": "Azerí",
    "ba": "Baskir", "be": "Bielorruso", "bg": "Búlgaro", "bn": "Bengalí", "bo": "Tibetano",
    "br": "Bretón", "bs": "Bosnio", "ca": "Catalán", "cs": "Checo", "cy": "Galés",
    "da": "Danés", "de": "Alemán", "el": "Griego", "en": "Inglés", "es": "Español",
    "et": "Estonio", "eu": "Euskera", "fa": "Persa", "fi": "Finés", "fo": "Feroés",
    "fr": "Francés", "gl": "Gallego", "gu": "Guyaratí", "ha": "Hausa", "haw": "Hawaiano",
    "he": "Hebreo", "hi": "Hindi", "hr": "Croata", "ht": "Criollo haitiano", "hu": "Húngaro",
    "hy": "Armenio", "id": "Indonesio", "is": "Islandés", "it": "Italiano", "ja": "Japonés",
    "jw": "Javanés", "ka": "Georgiano", "kk": "Kazajo", "km": "Jemer", "kn": "Canarés",
    "ko": "Coreano", "la": "Latín", "lb": "Luxemburgués", "ln": "Lingala", "lo": "Lao",
    "lt": "Lituano", "lv": "Letón", "mg": "Malgache", "mi": "Maorí", "mk": "Macedonio",
    "ml": "Malayalam", "mn": "Mongol", "mr": "Maratí", "ms": "Malayo", "mt": "Maltés",
    "my": "Birmano", "ne": "Nepalí", "nl": "Neerlandés", "nn": "Noruego (nynorsk)",
    "no": "Noruego", "oc": "Occitano", "pa": "Panyabí", "pl": "Polaco", "ps": "Pastún",
    "pt": "Portugués", "ro": "Rumano", "ru": "Ruso", "sa": "Sánscrito", "sd": "Sindi",
    "si": "Cingalés", "sk": "Eslovaco", "sl": "Esloveno", "sn": "Shona", "so": "Somalí",
    "sq": "Albanés", "sr": "Serbio", "su": "Sundanés", "sv": "Sueco", "sw": "Suajili",
    "ta": "Tamil", "te": "Telugu", "tg": "Tayiko", "th": "Tailandés", "tk": "Turcomano",
    "tl": "Tagalo", "tr": "Turco", "tt": "Tártaro", "uk": "Ucraniano", "ur": "Urdu",
    "uz": "Uzbeko", "vi": "Vietnamita", "yi": "Ídish", "yo": "Yoruba", "zh": "Chino",
    "yue": "Cantonés",
}


def nombre_idioma(codigo: str | None) -> str:
    if not codigo:
        return "—"
    return IDIOMAS.get(codigo, codigo)


def idiomas_ordenados() -> list[tuple[str, str]]:
    import unicodedata

    def clave(item):
        return unicodedata.normalize("NFD", item[1]).encode("ascii", "ignore").decode().lower()

    return sorted(IDIOMAS.items(), key=clave)
