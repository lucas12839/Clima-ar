"""Bloque 1 del plan 2: control de salud por fuente (scripts/salud_cadena.py)."""
import sys
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "scripts"))

import salud_cadena as sc  # noqa: E402
from estaciones.senales_superficie import humedad_desde_rocio  # noqa: E402

T0 = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)


def fuente(sirve, dato="2026-12-01T11:58:00+00:00", tipo="estacion_bcp"):
    return {"tipo": tipo, "sirve": sirve, "dato_utc": dato, "limite_min": 15.0}


class SeguirFuentes(unittest.TestCase):
    def correr(self, secuencia, nombre="X", tipo="estacion_bcp"):
        previas, salida = None, None
        for i, sirve in enumerate(secuencia):
            salida = sc.seguir_fuentes(T0 + timedelta(minutes=10 * i), {nombre: fuente(sirve, tipo=tipo)}, previas)
            previas = salida
        return salida[nombre]

    def test_un_solo_ciclo_raro_no_es_caida(self):
        f = self.correr([True, False, True])
        self.assertTrue(f["sirve"])
        self.assertIsNone(f["caida_min"])

    def test_fecha_absurda_la_primera_vez_no_dispara(self):
        f = sc.seguir_fuentes(T0, {"X": fuente(False, dato="2015-02-25T15:17:00+00:00")}, None)["X"]
        self.assertEqual(f["caida_min"], 0.0)

    def test_cuenta_desde_la_ultima_vez_que_sirvio(self):
        f = self.correr([True] + [False] * 5)
        self.assertEqual(f["caida_min"], 50.0)
        self.assertGreater(f["caida_min"], sc.FUENTE_CAIDA_MIN)

    def test_disponibilidad_por_hora(self):
        f = self.correr([True, False, True, False])
        self.assertEqual(f["disponible_24h_pct"], 50.0)
        self.assertEqual(f["horas_medidas"], 1)

    def test_ventana_de_24_horas(self):
        previas = None
        for h in range(30):
            previas = sc.seguir_fuentes(T0 + timedelta(hours=h), {"X": fuente(h >= 24)}, previas)
        self.assertLessEqual(previas["X"]["horas_medidas"], sc.DISPONIBILIDAD_HORAS + 1)
        self.assertGreater(previas["X"]["disponible_24h_pct"], 20.0)


class Humedad(unittest.TestCase):
    def test_magnus(self):
        self.assertAlmostEqual(humedad_desde_rocio(18.2, 17.2), 93.9, delta=0.6)
        self.assertEqual(humedad_desde_rocio(20.0, 20.0), 100.0)
        self.assertIsNone(humedad_desde_rocio(None, 10.0))
        self.assertIsNone(humedad_desde_rocio(10.0, 15.0))


if __name__ == "__main__":
    unittest.main()
