"""Bloque 10 del plan (30/11/2026): cartografía y el mismo mapa para radar y satélite."""
import json
import math
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("CLIMAAR_REMOTE_DATA_ENABLED", "0")
import app  # noqa: E402
import radar_visual as rv  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]


def _lat_de_fila_en_el_mapa(fila_salida: float, alto: int) -> float:
    """Latitud donde Leaflet dibuja una fila de la imagen (proyección Mercator)."""
    y = lambda la: math.log(math.tan(math.pi / 4 + math.radians(la) / 2))
    yn, ys = y(rv.LAT_NORTE), y(rv.LAT_SUR)
    v = yn - (yn - ys) * (fila_salida + 0.5) / alto
    return math.degrees(2 * math.atan(math.exp(v)) - math.pi / 2)


def test_cada_eco_cae_en_su_latitud():
    """Un eco en la fila del radar de una latitud tiene que verse en esa latitud.

    Antes la imagen se estiraba lineal sobre el mapa Mercator y en el centro
    (Bahía Blanca) quedaba 3,6 km al sur."""
    alto = 1024
    for lat in (-37.0, -38.0, -38.7176, -39.5, -40.5):
        # Fila del radar (estructura: 110,574 km por grado) escalada a 1024.
        c = (511) / 2.0
        y_px = c - (lat - app._RADAR_LAT) * app._KM_LAT / app._RADAR_RADIUS_KM * c
        fila = (y_px + 0.5) * 2 - 0.5
        campo = np.zeros((alto, 8), np.float32)
        campo[int(round(fila)), :] = 50.0
        salida = rv.filas_mercator(campo)
        perfil = salida[:, 4]
        r = float((perfil * np.arange(alto)).sum() / perfil.sum())
        error_km = abs(_lat_de_fila_en_el_mapa(r, alto) - lat) * 111.0
        assert error_km < 0.6, (lat, error_km)


def test_mismo_cuadro_que_la_estructura():
    assert abs(rv.LAT_NORTE - (app._RADAR_LAT + 240 / app._KM_LAT)) < 1e-9
    assert abs(rv.LON_ESTE - (app._RADAR_LON + 240 / app._KM_LON)) < 1e-9
    js = (RAIZ / "frontend" / "app.js").read_text(encoding="utf-8")
    assert "function limitesRadar() {\n  return cuadroRadar();" in js
    assert "dark_nolabels" in js and "dark_all" not in js


def test_pueblos_oficiales_dentro_del_mapa():
    g = json.loads((RAIZ / "frontend" / "cartografia.json").read_text(encoding="utf-8"))
    ciudades = [f for f in g["features"] if f["properties"]["capa"] == "ciudades"]
    assert len(ciudades) >= 60
    for f in ciudades:
        lon, lat = f["geometry"]["coordinates"]
        assert f["properties"]["fuente"] == "BAHRA"
        assert rv.LAT_SUR <= lat <= rv.LAT_NORTE and rv.LON_OESTE <= lon <= rv.LON_ESTE
    nombres = {f["properties"]["nombre"] for f in ciudades}
    assert {"Pigüé", "Coronel Pringles", "Monte Hermoso", "Pehuen Co", "Saldungaray"} <= nombres
    assert "La Adela" not in nombres and "Buenos Aires" not in nombres and "La Plata" not in nombres


def test_localidades_en_su_punto_oficial():
    locs = {l["id"]: l for l in json.loads((RAIZ / "config" / "localidades.json").read_text())["localidades"]}
    # BAHRA (INDEC/IGN): Sierra de la Ventana y Cerri estaban a ~0,9 km.
    assert (locs["sierra_de_la_ventana"]["lat"], locs["sierra_de_la_ventana"]["lon"]) == (-38.1312, -61.8)
    assert (locs["general_cerri"]["lat"], locs["general_cerri"]["lon"]) == (-38.7194, -62.3953)
