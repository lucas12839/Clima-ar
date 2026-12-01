"""Escala de dBZ de la paleta RMA10, corregida el 01/12/2026 (plan 2, bloque 1)."""
import json
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "scripts"))
import decodificador_rma10_dbz as d  # noqa: E402

VIEJA = lambda i: -15 + (min(max(i, 64), 207) - 64) / 143 * 90  # noqa: E731


def test_puntos_de_la_leyenda_oficial():
    # Colores de la leyenda de SINARAME (config/rma10_palette.json) en la paleta real.
    assert abs(d.indice_a_dbz(51) - (-15.0)) < 0.01
    assert abs(d.indice_a_dbz(104) - 8.6) < 0.5      # primer verde
    assert abs(d.indice_a_dbz(132) - 21.1) < 0.5     # primer amarillo
    assert abs(d.indice_a_dbz(162) - 34.5) < 0.5     # rojo
    assert abs(d.DBZ_MAX - 74.55) < 0.01


def test_los_cortes_convertidos_eligen_los_mismos_pixeles():
    for viejo in (5, 15, 20, 25, 30, 35, 40, 45, 50, 53, 55, 60):
        nuevo = round(d.escala_vieja_a_dbz(viejo), 2)
        for i in range(64, 208):
            assert (VIEJA(i) >= viejo) == (d.indice_a_dbz(i) >= nuevo), (viejo, i)


def test_lluvia_igual_que_antes():
    for i in range(64, 208):
        assert abs(d.dbz_para_lluvia(d.indice_a_dbz(i)) - VIEJA(i)) < 1e-3


def test_matriz_y_transparente():
    idx = np.array([[10, 64, 132], [253, 207, 252]], dtype=np.int16)
    m = d.indices_a_dbz(idx, 253)
    assert np.isnan(m[0, 0]) and np.isnan(m[1, 0])
    assert abs(m[0, 2] - d.indice_a_dbz(132)) < 1e-4


def test_la_leyenda_ajusta_la_escala():
    from PIL import Image
    leyenda = np.array(json.loads((BASE / "config/rma10_palette.json").read_text())["colors_rgb"], float)
    png = BASE / "data/radar/actual.png"
    if not png.exists():
        return
    pal = np.array(Image.open(png).getpalette()[:252 * 3], float).reshape(-1, 3)
    errores = []
    for k, c in enumerate(leyenda):
        dist = ((pal - c) ** 2).sum(1)
        i = int(dist.argmin())
        if dist[i] < 60:
            errores.append(d.indice_a_dbz(i) - (-15 + k))
    assert len(errores) > 30 and abs(float(np.median(errores))) < 1.5
