"""Bloque 3 (30/11/2026): organización de las tormentas en 2D."""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import organizacion_tormentas as ot  # noqa: E402

BB = (-38.72, -62.27)


def punto(este_km, norte_km, area=80, rayos=3):
    lat = BB[0] + norte_km / 110.57
    lon = BB[1] + este_km / (111.32 * math.cos(math.radians(BB[0])))
    return {"lat": lat, "lon": lon, "tamano_km2": area, "rayos_cerca": rayos}


class OrganizacionTest(unittest.TestCase):
    def test_sin_celdas(self):
        r = ot.clasificar([])
        self.assertIsNone(r["resumen"])
        self.assertEqual(r["sistemas"], [])

    def test_celda_aislada(self):
        r = ot.clasificar([punto(0, 0)])
        self.assertEqual(r["por_celda"][0]["clave"], "aislada")
        self.assertEqual(r["resumen"]["etiqueta"], "Celda aislada")

    def test_sin_rayos_es_lluvia(self):
        r = ot.clasificar([punto(0, 0, rayos=0)])
        self.assertEqual(r["resumen"]["etiqueta"], "Lluvia aislada")

    def test_rayos_sin_datos_no_es_tormenta(self):
        r = ot.clasificar([punto(0, 0, rayos=None)])
        self.assertEqual(r["resumen"]["etiqueta"], "Lluvia aislada")

    def test_celdas_sueltas_en_varios_lugares_son_dispersas(self):
        r = ot.clasificar([punto(0, 0), punto(80, 0), punto(0, -90)])
        self.assertEqual({c["clave"] for c in r["por_celda"]}, {"dispersas"})
        self.assertEqual(len(r["sistemas"]), 3)

    def test_dos_lejanas_siguen_aisladas(self):
        r = ot.clasificar([punto(0, 0), punto(120, 0)])
        self.assertEqual({c["clave"] for c in r["por_celda"]}, {"aislada"})

    def test_grupo_chico_es_disperso_no_organizado(self):
        r = ot.clasificar([punto(0, 0), punto(15, 5), punto(5, 18)])
        self.assertEqual(len(r["sistemas"]), 1)
        self.assertEqual(r["sistemas"][0]["clave"], "dispersas")

    def test_linea_de_tormentas(self):
        # 7 celdas cada 18 km en línea: ~120 km de largo, angosta.
        r = ot.clasificar([punto(18 * i, 2 * (i % 2)) for i in range(7)])
        self.assertEqual(r["sistemas"][0]["clave"], "linea")
        self.assertGreaterEqual(r["sistemas"][0]["largo_km"], 100)
        self.assertEqual(r["resumen"]["etiqueta"], "Línea de tormentas")

    def test_sistema_ancho_es_organizado_no_linea(self):
        celdas = [punto(18 * i, 18 * j) for i in range(6) for j in range(3)]
        r = ot.clasificar(celdas)
        self.assertEqual(r["sistemas"][0]["clave"], "organizadas")

    def test_una_celda_grande_de_100_km_es_organizada(self):
        r = ot.clasificar([punto(0, 0, area=math.pi * 52 ** 2)])
        self.assertEqual(r["por_celda"][0]["clave"], "organizadas")

    def test_resumen_prefiere_lo_que_tiene_rayos(self):
        celdas = [punto(18 * i, 0, rayos=0) for i in range(7)] + [punto(0, -150, rayos=5)]
        r = ot.clasificar(celdas)
        self.assertEqual(r["resumen"]["etiqueta"], "Celda aislada")
        self.assertEqual(r["por_celda"][0]["etiqueta"], "Banda de lluvia")

    def test_celda_sin_posicion_se_ignora(self):
        r = ot.clasificar([{"lat": None, "lon": None}, punto(0, 0)])
        self.assertIsNone(r["por_celda"][0])
        self.assertEqual(r["por_celda"][1]["clave"], "aislada")


if __name__ == "__main__":
    unittest.main()


def test_api_organizacion_con_imagenes_previas(tmp_path, monkeypatch):
    """La lista de tormentas de la página trae la organización, con la
    continuidad armada desde el historial de cada tormenta."""
    import json
    import os

    os.environ.setdefault("CLIMAAR_REMOTE_DATA_ENABLED", "0")
    import app

    kmpx = app._km_por_pixel()
    # 7 celdas en línea, a 20 px (~19 km) una de otra, en la imagen actual y en la anterior.
    tracks, activos = [], []
    for i in range(7):
        x, y = 150 + 20 * i, 250
        tracks.append({"track_id": i + 1, "x": x, "y": y, "pixeles": 90, "presente_en_ultimo_frame": True,
                       "historial": [{"timestamp": "2026-11-28T18:00:00+00:00", "x": x, "y": y, "pixeles": 90},
                                     {"timestamp": "2026-11-28T18:10:00+00:00", "x": x, "y": y, "pixeles": 90}]})
        activos.append(i + 1)
    seg = tmp_path / "estado.json"
    seg.write_text(json.dumps({"ultimo_radar_timestamp": "2026-11-28T18:10:00+00:00",
                               "tracks_activos": activos, "tracks": tracks}))
    monkeypatch.setattr(app, "SEGUIMIENTO_FILE", seg)
    monkeypatch.setattr(app, "EVOLUCION_FILE", tmp_path / "no.json")
    monkeypatch.setattr(app, "_rayos_posiciones", lambda minutos: [])
    ts = app._tormentas_mapa()
    assert len(ts) == 7
    assert {t["organizacion"]["clave"] for t in ts} == {"linea"}
    assert ts[0]["organizacion"]["etiqueta"] == "Banda de lluvia"   # sin rayos
    assert app._resumen_organizacion(ts)["clave"] == "linea"
    previas = app._imagenes_previas(json.loads(seg.read_text()), kmpx)
    assert len(previas) == 1 and len(previas[0]) == 7
    assert 20 * 6 * kmpx > 100
