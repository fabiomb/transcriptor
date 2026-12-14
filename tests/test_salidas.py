"""Pruebas de app/salidas.py: marcas de tiempo y formatos TXT, SRT, VTT y JSON."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.salidas import (
    InfoAudio, Segmento, guardar, marca_corta, marca_tiempo, texto_con_tiempos,
    texto_json, texto_plano, texto_srt, texto_vtt,
)


@pytest.fixture
def segmentos():
    return [
        Segmento(0.0, 1.5, "  Hola mundo.  "),
        Segmento(1.6, 3.0, "¿Cómo andás?"),
        Segmento(3.0, 3.2, "   "),                 # sin texto: se omite
        Segmento(5.5, 7.25, "Año nuevo."),         # pausa de 2.5 s: párrafo nuevo
    ]


# --------------------------------------------------------------------------- #
# Marcas de tiempo
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("segundos, esperado", [
    (0, "00:00:00,000"),
    (1.5, "00:00:01,500"),
    (61.001, "00:01:01,001"),
    (3661.5, "01:01:01,500"),
    (1.9996, "00:00:02,000"),     # redondea al milisegundo
    (-3, "00:00:00,000"),         # negativos se recortan a cero
    (36000, "10:00:00,000"),
])
def test_marca_tiempo(segundos, esperado):
    assert marca_tiempo(segundos) == esperado


def test_marca_tiempo_separador_vtt():
    assert marca_tiempo(3661.5, ".") == "01:01:01.500"


@pytest.mark.parametrize("segundos, esperado", [
    (0, "00:00"),
    (59.9, "00:59"),              # trunca, no redondea
    (65, "01:05"),
    (3725, "1:02:05"),
    (-1, "00:00"),
])
def test_marca_corta(segundos, esperado):
    assert marca_corta(segundos) == esperado


# --------------------------------------------------------------------------- #
# TXT
# --------------------------------------------------------------------------- #
def test_texto_plano_parte_parrafos_en_pausas(segmentos):
    assert texto_plano(segmentos) == "Hola mundo. ¿Cómo andás?\n\nAño nuevo.\n"


def test_texto_plano_pausa_configurable(segmentos):
    assert texto_plano(segmentos, pausa_parrafo=10) == "Hola mundo. ¿Cómo andás? Año nuevo.\n"
    assert texto_plano(segmentos, pausa_parrafo=0.1) == "Hola mundo.\n\n¿Cómo andás?\n\nAño nuevo.\n"


def test_texto_plano_pausa_exacta_corta_parrafo():
    segs = [Segmento(0, 1, "uno"), Segmento(3, 4, "dos")]
    assert texto_plano(segs, pausa_parrafo=2.0) == "uno\n\ndos\n"


def test_texto_plano_vacio():
    assert texto_plano([]) == "\n"
    assert texto_plano([Segmento(0, 1, " ")]) == "\n"


def test_texto_con_tiempos(segmentos):
    assert texto_con_tiempos(segmentos) == (
        "[00:00] Hola mundo.\n"
        "[00:01] ¿Cómo andás?\n"
        "[00:05] Año nuevo.\n"
    )


# --------------------------------------------------------------------------- #
# SRT / VTT
# --------------------------------------------------------------------------- #
def test_texto_srt(segmentos):
    assert texto_srt(segmentos) == (
        "1\n00:00:00,000 --> 00:00:01,500\nHola mundo.\n"
        "\n"
        "2\n00:00:01,600 --> 00:00:03,000\n¿Cómo andás?\n"
        "\n"
        "3\n00:00:05,500 --> 00:00:07,250\nAño nuevo.\n"
    )


def test_texto_srt_numera_sin_huecos_al_omitir_vacios(segmentos):
    numeros = [b.split("\n")[0] for b in texto_srt(segmentos).split("\n\n")]
    assert numeros == ["1", "2", "3"]


def test_texto_srt_vacio():
    assert texto_srt([]) == ""


def test_texto_vtt(segmentos):
    assert texto_vtt(segmentos) == (
        "WEBVTT\n"
        "\n"
        "00:00:00.000 --> 00:00:01.500\nHola mundo.\n"
        "\n"
        "00:00:01.600 --> 00:00:03.000\n¿Cómo andás?\n"
        "\n"
        "00:00:05.500 --> 00:00:07.250\nAño nuevo.\n"
    )


def test_texto_vtt_vacio():
    assert texto_vtt([]) == "WEBVTT\n"


# --------------------------------------------------------------------------- #
# JSON
# --------------------------------------------------------------------------- #
def test_texto_json_campos_y_redondeo():
    segs = [
        Segmento(0.12345, 1.98765, " Ñandú ", -0.123456, 0.0123456,
                 [(0.12345, 0.5, "Ñandú", 0.987654)]),
        Segmento(2.0, 3.0, "sin palabras"),
    ]
    info = InfoAudio("es", 0.987654, 12.34567)
    salida = texto_json(segs, info, Path("audio/prueba.wav"), "large-v3")

    assert salida.endswith("\n")
    assert "Ñandú" in salida                     # ensure_ascii=False
    datos = json.loads(salida)
    assert datos["archivo"] == str(Path("audio/prueba.wav"))
    assert datos["modelo"] == "large-v3"
    assert datos["idioma"] == "es"
    assert datos["probabilidad_idioma"] == 0.9877
    assert datos["duracion"] == 12.346
    assert datos["segmentos"][0] == {
        "id": 1,
        "inicio": 0.123,
        "fin": 1.988,
        "texto": "Ñandú",
        "avg_logprob": -0.1235,
        "no_speech_prob": 0.0123,
        "palabras": [{"inicio": 0.123, "fin": 0.5, "palabra": "Ñandú", "probabilidad": 0.9877}],
    }
    assert datos["segmentos"][1]["id"] == 2
    assert "palabras" not in datos["segmentos"][1]


def test_texto_json_sin_idioma():
    datos = json.loads(texto_json([], InfoAudio("", 0.0, 1.0), Path("a.wav"), "parakeet"))
    assert datos["idioma"] is None
    assert datos["probabilidad_idioma"] is None
    assert datos["segmentos"] == []


# --------------------------------------------------------------------------- #
# Segmento.desde_whisper
# --------------------------------------------------------------------------- #
def test_desde_whisper_con_palabras():
    s = SimpleNamespace(
        start=1, end=2.5, text="  Hola che ", avg_logprob=-0.3, no_speech_prob=0.01,
        words=[SimpleNamespace(start=1, end=1.4, word=" Hola", probability=0.9),
               SimpleNamespace(start=1.5, end=2.5, word=" che", probability=0.8)],
    )
    seg = Segmento.desde_whisper(s)
    assert (seg.inicio, seg.fin, seg.texto) == (1.0, 2.5, "Hola che")
    assert (seg.avg_logprob, seg.no_speech_prob) == (-0.3, 0.01)
    assert seg.palabras == [(1.0, 1.4, " Hola", 0.9), (1.5, 2.5, " che", 0.8)]


@pytest.mark.parametrize("words", [None, []])
def test_desde_whisper_sin_palabras(words):
    s = SimpleNamespace(start=0, end=1, text="x", avg_logprob=0, no_speech_prob=0, words=words)
    assert Segmento.desde_whisper(s).palabras == []


def test_desde_whisper_sin_atributo_words():
    s = SimpleNamespace(start=0, end=1, text="x", avg_logprob=0, no_speech_prob=0)
    assert Segmento.desde_whisper(s).palabras == []


# --------------------------------------------------------------------------- #
# guardar
# --------------------------------------------------------------------------- #
def test_guardar_escribe_todos_los_formatos(tmp_path, segmentos):
    audio = tmp_path / "entrada" / "charla.mp3"
    destino = tmp_path / "salida" / "anidada"      # no existe: se crea
    info = InfoAudio("es", 0.99, 7.25)

    escritos = guardar(segmentos, info, audio, destino, ["txt", "srt", "vtt", "json"], "small")

    assert escritos == [destino / f"charla.{f}" for f in ("txt", "srt", "vtt", "json")]
    assert (destino / "charla.txt").read_text(encoding="utf-8") == texto_plano(segmentos)
    assert (destino / "charla.srt").read_text(encoding="utf-8") == texto_srt(segmentos)
    assert (destino / "charla.vtt").read_text(encoding="utf-8") == texto_vtt(segmentos)
    assert json.loads((destino / "charla.json").read_text(encoding="utf-8"))["modelo"] == "small"
    assert not list(destino.glob("*.tmp"))


def test_guardar_respeta_pausa_parrafo_y_sobrescribe(tmp_path, segmentos):
    archivo = tmp_path / "charla.txt"
    archivo.write_text("viejo", encoding="utf-8")
    guardar(segmentos, InfoAudio("es", 1, 1), "charla.wav", tmp_path, ["txt"], "m", pausa_parrafo=100)
    assert archivo.read_text(encoding="utf-8") == "Hola mundo. ¿Cómo andás? Año nuevo.\n"


def test_guardar_formato_desconocido(tmp_path):
    with pytest.raises(KeyError):
        guardar([], InfoAudio("", 0, 0), "a.wav", tmp_path, ["docx"], "m")
