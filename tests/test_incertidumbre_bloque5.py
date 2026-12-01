"""Plan de trabajo 2, bloque 5: el margen de lugar depende del tamaño medido."""
from datetime import datetime, timezone

import numpy as np

import trayectorias_capas as tc


def test_tamano_tormenta():
    assert tc.tamano_tormenta(30) == "chica"
    assert tc.tamano_tormenta(120) == "mediana"
    assert tc.tamano_tormenta(900) == "grande"
    assert tc.tamano_tormenta(None) == ""


def _margen(pixeles):
    u = np.zeros((512, 512), np.float32)
    r = tc.trayectoria(u, u, 240 / 255.5, {"track_id": 1, "x": 200.0, "y": 200.0, "pixeles": pixeles},
                       datetime(2026, 12, 1, tzinfo=timezone.utc))
    return {h["minutos"]: h["incertidumbre_km"] for h in r["horizontes"]}


def test_margen_segun_tamano():
    assert _margen(120)[30] == 10.9
    assert _margen(30)[30] == 13.4
    assert _margen(900)[10] == 6.0
    assert _margen(None)[30] == tc.INCERTIDUMBRE_KM[30]
