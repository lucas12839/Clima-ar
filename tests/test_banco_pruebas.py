"""Banco de pruebas (bloque 8, 30/11/2026): etiquetas del satélite y medidas."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "herramientas"))
import banco_pruebas as bp  # noqa: E402


def test_etiquetas_del_satelite():
    assert bp.etiqueta({"c13_min_c": 6.0, "rayos_10min": 0}) == "falso"       # noche del 26/11
    assert bp.etiqueta({"c13_min_c": -45.0, "rayos_10min": 0}) == "real"
    assert bp.etiqueta({"c13_min_c": 4.0, "rayos_10min": 3}) == "real"         # con rayos siempre real
    assert bp.etiqueta({"c13_min_c": -12.0, "rayos_10min": 0}) == "dudoso"
    assert bp.etiqueta({"c13_min_c": None, "rayos_10min": 0}) == "dudoso"


def test_medidas_de_un_caso_chico():
    la, lo = bp.pixel_a_latlon(300, 256)
    sat = {"20261126040000": [{"lat": la, "lon": lo, "dbz": 60, "etiqueta": "falso"}],
           "20261126041000": [{"lat": la, "lon": lo, "dbz": 50, "etiqueta": "real"}]}
    corrida = {"frames": 2, "errores": [], "registros": [
        {"frame": "20261126040000", "celdas": [{"lat": la, "lon": lo, "intensidad": 6}],
         "tracks": [{"id": 1, "x": 300, "y": 256, "vx": 1.0, "vy": 0.0}]},
        {"frame": "20261126041000", "celdas": [{"lat": la, "lon": lo, "intensidad": 3}],
         "tracks": [{"id": 1, "x": 310, "y": 256, "vx": 1.0, "vy": 0.0}]},
    ]}
    m = bp.medir(corrida, {"nombre": "x", "tipo": "prueba"}, sat, [])
    assert m["celdas_fuertes"] == {"falso": 1}
    assert m["frames_con_falsa_fuerte"] == 1
    assert m["reales"] == 1 and m["reales_detectadas"] == 1
    assert m["error_posicion_km"]["10"]["mediana"] == 0.0     # se movió justo lo previsto


def test_casos_definidos():
    import json
    casos = json.loads(bp.CASOS_ARCHIVO.read_text(encoding="utf-8"))["casos"]
    nombres = {c["nombre"] for c in casos}
    assert {"noche_26_11", "tormentas_20_11"} <= nombres
    for c in casos:
        assert c["desde"] < c["hasta"]
