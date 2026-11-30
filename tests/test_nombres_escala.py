"""Bloque 2 del plan (30/11/2026): nombres de la escala.

- El color del radar se nombra por la lluvia; "Tormenta" solo con rayos.
- El blanco de la paleta (68 dBZ o más) es el nivel más alto, no "sin eco".
- No quedan los nombres viejos ("muy fuerte", "extrema") en lo que ve la gente.
"""
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

os.environ.setdefault("CLIMAAR_REMOTE_DATA_ENABLED", "0")
RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts"))

import app  # noqa: E402
import procesador_radar as pr  # noqa: E402


def test_blanco_es_el_nivel_mas_alto():
    rgb = np.array([[[255, 255, 255], [255, 255, 251], [234, 1, 235], [203, 0, 27]]], dtype=np.uint8)
    niv = pr.intensidad_radar(rgb)
    assert niv[0, 0] == 6 and niv[0, 1] == 6 and niv[0, 2] == 6 and niv[0, 3] == 5
    assert pr.NIVELES[6] == "INTENSO"


def test_rayos_cerca_de_cada_celda(tmp_path, monkeypatch):
    ahora = datetime.now(timezone.utc)
    t = ahora.timestamp()
    rayos = tmp_path / "rayos.json"
    rayos.write_text(json.dumps({
        "actualizado_utc": ahora.isoformat(),
        "rayos": [[-38.70, -62.20, t - 60], [-38.71, -62.21, t - 120],
                  [-40.0, -64.0, t - 60],            # lejos
                  [-38.70, -62.20, t - 3600]],       # viejo
    }))
    monkeypatch.setattr(app, "RAYOS_MAPA_FILE", rayos)
    pos = app._rayos_posiciones(15)
    assert len(pos) == 3
    cerca = sum(1 for la, lo in pos if app._dist_km(-38.71, -62.2, la, lo) <= app.RAYOS_CELDA_KM)
    assert cerca == 2


def test_rayos_viejos_no_dicen_sin_rayos(tmp_path, monkeypatch):
    rayos = tmp_path / "rayos.json"
    rayos.write_text(json.dumps({"actualizado_utc": "2026-01-01T00:00:00Z", "rayos": []}))
    monkeypatch.setattr(app, "RAYOS_MAPA_FILE", rayos)
    assert app._rayos_posiciones(15) is None


def test_sin_nombres_viejos_en_lo_que_ve_la_gente():
    viejos = re.compile(r"muy fuerte|extrema|tormenta débil|tormenta moderada|tormentas moderadas", re.I)
    for archivo in ["frontend/app.js", "frontend/index.html", "scripts/facebook_climaar.py",
                    "scripts/clasificacion_tiempo.py"]:
        texto = (RAIZ / archivo).read_text(encoding="utf-8")
        # Solo los textos entre comillas (los comentarios pueden contar la historia).
        cadenas = re.findall(r'"([^"\n]*)"|`([^`]*)`', texto)
        for a, b in cadenas:
            assert not viejos.search(a or b or ""), (archivo, a or b)
