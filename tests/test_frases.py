"""Pruebas de la división en frases de Parakeet y del agrupado de tramos del VAD (app/motor.py)."""
import math
from types import SimpleNamespace

import pytest

from app.motor import MUESTREO, agrupar_tramos, dividir_en_frases


def resultado(tokens, timestamps, text=None, end_timestamps=None, logprobs=None):
    """Imita el resultado de onnx-asr con marcas por token."""
    if text is None:
        text = "".join(tokens or []).strip()
    return SimpleNamespace(text=text, tokens=tokens, timestamps=timestamps,
                           end_timestamps=end_timestamps, logprobs=logprobs)


def resumen(segmentos):
    return [(round(s.inicio, 3), round(s.fin, 3), s.texto) for s in segmentos]


# --------------------------------------------------------------------------- #
# Sin marcas por token
# --------------------------------------------------------------------------- #
def test_sin_tokens_devuelve_el_tramo_entero():
    segs = dividir_en_frases(10.0, 14.0, resultado(None, None, text="  Hola che.  "))
    assert resumen(segs) == [(10.0, 14.0, "Hola che.")]


def test_sin_tokens_ni_texto_no_devuelve_nada():
    assert dividir_en_frases(0, 1, resultado([], [], text="  ")) == []
    assert dividir_en_frases(0, 1, resultado(None, None, text=None)) == []


def test_marcas_inconsistentes_usan_el_texto_completo():
    res = resultado([" Hola", " che."], [0.0], text="Hola che.")
    assert resumen(dividir_en_frases(2.0, 3.0, res)) == [(2.0, 3.0, "Hola che.")]


def test_tokens_solo_espacios():
    assert dividir_en_frases(0, 1, resultado([" ", " "], [0.0, 0.5])) == []


# --------------------------------------------------------------------------- #
# Corte de frases
# --------------------------------------------------------------------------- #
def test_corta_en_final_de_frase():
    res = resultado([" Hola", " mundo.", " Cómo", " estás?"], [0.0, 0.5, 1.0, 1.5])
    segs = dividir_en_frases(10.0, 12.5, res)
    # Sin end_timestamps el fin de un token es el inicio del siguiente;
    # la última frase termina con el tramo.
    assert resumen(segs) == [(10.0, 11.0, "Hola mundo."), (11.0, 12.5, "Cómo estás?")]


def test_no_corta_frases_mas_cortas_que_min_dur():
    res = resultado([" Sí.", " Dale.", " Vamos."], [0.0, 0.3, 0.6])
    segs = dividir_en_frases(0.0, 1.5, res)
    assert resumen(segs) == [(0.0, 1.5, "Sí. Dale. Vamos.")]


def test_min_dur_configurable():
    res = resultado([" Sí.", " Dale."], [0.0, 0.3])
    segs = dividir_en_frases(0.0, 1.0, res, min_dur=0.2)
    assert resumen(segs) == [(0.0, 0.3, "Sí."), (0.3, 1.0, "Dale.")]


@pytest.mark.parametrize("final", [".", "?", "!", "…", "。", "？", "！"])
def test_todos_los_finales_de_frase(final):
    res = resultado([" uno" + final, " dos"], [0.0, 1.0])
    assert [s.texto for s in dividir_en_frases(0.0, 2.0, res)] == ["uno" + final, "dos"]


def test_no_corta_en_medio_de_una_palabra():
    # "a." está pegado a " Hol": la palabra "Hola." termina recién en el índice 1.
    res = resultado([" Hol", "a.", " Chau"], [0.0, 0.6, 1.2])
    segs = dividir_en_frases(5.0, 7.0, res)
    assert resumen(segs) == [(5.0, 6.2, "Hola."), (6.2, 7.0, "Chau")]


def test_corta_en_pausa_solo_si_supera_max_dur():
    res = resultado([" uno,", " dos,", " tres"], [0.0, 1.0, 2.5])
    segs = dividir_en_frases(0.0, 4.0, res, max_dur=2.0)
    assert resumen(segs) == [(0.0, 2.5, "uno, dos,"), (2.5, 4.0, "tres")]


@pytest.mark.parametrize("pausa", [",", ";", ":"])
def test_todas_las_pausas(pausa):
    res = resultado([" uno" + pausa, " dos"], [0.0, 3.0])
    segs = dividir_en_frases(0.0, 4.0, res, max_dur=2.0)
    assert [s.texto for s in segs] == ["uno" + pausa, "dos"]


def test_fuerza_corte_sin_puntuacion_a_max_dur_y_medio():
    res = resultado([" a", " b", " c", " d"], [0.0, 1.5, 3.0, 4.5])
    segs = dividir_en_frases(0.0, 6.0, res, max_dur=2.0)
    assert resumen(segs) == [(0.0, 3.0, "a b"), (3.0, 6.0, "c d")]


def test_texto_largo_sin_puntuacion_respeta_el_limite():
    tokens = [f" p{i}" for i in range(40)]
    ts = [i * 0.5 for i in range(40)]
    segs = dividir_en_frases(0.0, 20.0, resultado(tokens, ts))
    assert len(segs) > 1
    assert all(s.fin - s.inicio <= 8.0 * 1.5 for s in segs)
    assert " ".join(s.texto for s in segs) == " ".join(t.strip() for t in tokens)


def test_frases_contiguas_y_ordenadas():
    tokens = [" Uno.", " Dos.", " Tres.", " Cuatro."]
    segs = dividir_en_frases(3.0, 9.0, resultado(tokens, [0.0, 1.5, 3.0, 4.5]))
    assert [s.texto for s in segs] == ["Uno.", "Dos.", "Tres.", "Cuatro."]
    for a, b in zip(segs, segs[1:]):
        assert a.fin == pytest.approx(b.inicio)
    assert segs[0].inicio == 3.0 and segs[-1].fin == 9.0


# --------------------------------------------------------------------------- #
# Tiempos de fin
# --------------------------------------------------------------------------- #
def test_usa_end_timestamps_y_los_recorta_al_tramo():
    res = resultado([" Hola.", " Chau."], [0.0, 1.5], end_timestamps=[1.2, 3.0])
    segs = dividir_en_frases(0.0, 2.5, res, palabras=True)
    assert resumen(segs) == [(0.0, 1.2, "Hola."), (1.5, 2.5, "Chau.")]
    assert segs[1].palabras[0][1] == 2.5          # 3.0 recortado a fin_tramo


def test_end_timestamps_de_largo_distinto_se_ignoran():
    res = resultado([" Hola.", " Chau."], [0.0, 1.5], end_timestamps=[1.2])
    segs = dividir_en_frases(0.0, 2.5, res)
    assert resumen(segs) == [(0.0, 1.5, "Hola."), (1.5, 2.5, "Chau.")]


def test_duracion_minima_de_200_ms():
    segs = dividir_en_frases(0.0, 0.6, resultado([" Sí."], [0.5]))
    assert segs[0].inicio == 0.5
    assert segs[0].fin == pytest.approx(0.7)


# --------------------------------------------------------------------------- #
# Probabilidades y palabras
# --------------------------------------------------------------------------- #
def test_promedio_de_logprobs_y_palabras():
    res = resultado([" Hol", "a", " che."], [0.0, 0.3, 0.6], logprobs=[-0.2, -0.4, -0.6])
    (seg,) = dividir_en_frases(0.0, 1.0, res, palabras=True)
    assert seg.texto == "Hola che."
    assert seg.avg_logprob == pytest.approx(-0.4)
    assert seg.no_speech_prob == 0.0
    assert len(seg.palabras) == 2
    (a1, b1, w1, p1), (a2, b2, w2, p2) = seg.palabras
    assert (a1, b1, w1) == (0.0, 0.6, "Hola")
    assert p1 == pytest.approx(math.exp(-0.3))
    assert (a2, b2, w2) == (0.6, 1.0, "che.")
    assert p2 == pytest.approx(math.exp(-0.6))


def test_sin_logprobs_probabilidad_uno():
    res = resultado([" Hola", " che."], [0.0, 0.5])
    (seg,) = dividir_en_frases(0.0, 1.0, res, palabras=True)
    assert seg.avg_logprob == 0.0
    assert [p for *_, p in seg.palabras] == [1.0, 1.0]


def test_logprobs_de_largo_distinto_se_ignoran():
    res = resultado([" Hola", " che."], [0.0, 0.5], logprobs=[-1.0])
    (seg,) = dividir_en_frases(0.0, 1.0, res)
    assert seg.avg_logprob == 0.0


def test_sin_pedir_palabras_la_lista_queda_vacia():
    res = resultado([" Hola", " che."], [0.0, 0.5], logprobs=[-0.1, -0.2])
    (seg,) = dividir_en_frases(0.0, 1.0, res, palabras=False)
    assert seg.palabras == []


def test_palabras_con_desplazamiento_base():
    res = resultado([" Hola.", " Chau."], [0.0, 1.0])
    segs = dividir_en_frases(100.0, 102.0, res, palabras=True)
    assert segs[0].palabras == [(100.0, 101.0, "Hola.", 1.0)]
    assert segs[1].palabras == [(101.0, 102.0, "Chau.", 1.0)]


# --------------------------------------------------------------------------- #
# agrupar_tramos
# --------------------------------------------------------------------------- #
def s(segundos):
    return int(segundos * MUESTREO)


def test_agrupar_tramos_vacio():
    assert agrupar_tramos([]) == []


def test_agrupar_une_tramos_cercanos():
    tramos = [{"start": s(0), "end": s(2)}, {"start": s(3), "end": s(5)}, {"start": s(7.5), "end": s(9)}]
    assert agrupar_tramos(tramos) == [{"start": s(0), "end": s(9)}]


def test_agrupar_separa_por_silencio_largo():
    tramos = [{"start": s(0), "end": s(2)}, {"start": s(5.5), "end": s(6)}]
    assert agrupar_tramos(tramos) == [{"start": s(0), "end": s(2)}, {"start": s(5.5), "end": s(6)}]


def test_agrupar_silencio_justo_en_el_limite_se_une():
    tramos = [{"start": s(0), "end": s(2)}, {"start": s(5), "end": s(6)}]
    assert agrupar_tramos(tramos) == [{"start": s(0), "end": s(6)}]


def test_agrupar_no_supera_la_ventana_maxima():
    tramos = [{"start": s(0), "end": s(10)}, {"start": s(11), "end": s(19)}, {"start": s(19.5), "end": s(21)}]
    assert agrupar_tramos(tramos) == [{"start": s(0), "end": s(19)}, {"start": s(19.5), "end": s(21)}]


def test_agrupar_limites_configurables():
    tramos = [{"start": s(0), "end": s(1)}, {"start": s(1.5), "end": s(2)}]
    assert len(agrupar_tramos(tramos, hueco_max_s=0.4)) == 2
    assert len(agrupar_tramos(tramos, max_s=1.5)) == 2
    assert len(agrupar_tramos(tramos)) == 1


def test_agrupar_no_modifica_la_entrada():
    tramos = [{"start": s(0), "end": s(1)}, {"start": s(1.5), "end": s(2)}]
    agrupar_tramos(tramos)
    assert tramos == [{"start": s(0), "end": s(1)}, {"start": s(1.5), "end": s(2)}]
