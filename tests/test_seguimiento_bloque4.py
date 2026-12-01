"""Plan de trabajo 2, bloque 4: la misma tormenta conserva su número y no se
recupera a una velocidad que no es real (tormenta 673)."""
from __future__ import annotations

import math

import seguimiento_temporal as st


def _nucleo(x, y, pixeles, ancho, alto):
    return {"x": x, "y": y, "pixeles": pixeles, "ancho": ancho, "alto": alto}


def _track(x, y, pixeles, ancho, alto, vx=0.0, vy=0.0, perdidas=0):
    return {"x": x, "y": y, "pixeles": pixeles, "ancho": ancho, "alto": alto,
            "velocidad_x_pixeles_min": vx, "velocidad_y_pixeles_min": vy,
            "missed_frames": perdidas}


def test_dos_celdas_que_se_juntan_siguen_siendo_la_misma_tormenta():
    # Celda chica (40 px) que en la imagen siguiente es parte de una de 163 px,
    # con el centro corrido 8 px: antes la diferencia de tamaño le daba número nuevo.
    previa = _nucleo(403.6, 200.0, 40, 7, 6)
    track = _track(403.6, 200.0, 40, 7, 6)
    actual = _nucleo(400.8, 192.5, 163, 16, 14)
    comp = st.compatibilidad(previa, actual, 10.0, track)
    assert comp is not None


def test_celdas_lejanas_de_distinto_tamano_no_se_confunden():
    # Una celda chica y otra grande a 30 px, sin tocarse: no es la misma.
    previa = _nucleo(100.0, 100.0, 40, 7, 6)
    track = _track(100.0, 100.0, 40, 7, 6)
    actual = _nucleo(130.0, 100.0, 300, 20, 18)
    assert st.compatibilidad(previa, actual, 10.0, track) is None


def test_no_se_recupera_a_una_velocidad_que_no_es_real():
    # La 673 (24/11): faltó en una imagen y "reapareció" a 34 km en 20 min (102 km/h).
    previa = _nucleo(245.0, 207.0, 60, 9, 8)
    track = _track(245.0, 207.0, 60, 9, 8, perdidas=1)
    actual = _nucleo(267.0, 178.0, 60, 9, 8)
    km = math.hypot(22.0, 29.0) * st.KM_POR_PIXEL
    assert 100.0 < km / 20.0 * 60.0 < 110.0
    assert st.compatibilidad(previa, actual, 20.0, track) is None


def test_se_recupera_si_llego_a_una_velocidad_real():
    # Faltó una imagen y aparece a 15 km en 20 min (45 km/h): es la misma.
    previa = _nucleo(245.0, 207.0, 60, 9, 8)
    track = _track(245.0, 207.0, 60, 9, 8, perdidas=1)
    actual = _nucleo(245.0 + 16.0, 207.0, 60, 9, 8)
    assert st.compatibilidad(previa, actual, 20.0, track) is not None
