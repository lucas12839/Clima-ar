"""01/12/2026 (Lucas): la lluvia de cada localidad, solo con los pluviómetros de adentro;
el viento medido, con los de adentro (las de afuera avisan); ajuste en vivo del radar con
esos pluviómetros."""
import sys
from datetime import datetime, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
for p in (BASE / "scripts" / "estaciones", BASE / "scripts", BASE):
    sys.path.insert(0, str(p))

import calidad_y_calibracion as cc  # noqa: E402
import senales_superficie as ss  # noqa: E402

BAHIA = {"id": "bahia_blanca", "estaciones_lluvia": ["BAHIA BLANCA CENTRO", "GRUMBEIN"],
         "estaciones_viento": ["BAHIA BLANCA CENTRO"]}


def est(nombre, lluvia=None, viento=None):
    return {"nombre": nombre, "lluvia_1h_mm": lluvia, "lluvia_3h_mm": lluvia, "lluvia_hoy_mm": lluvia,
            "viento_kmh": viento, "rafaga_kmh": viento, "frente_de_rafagas": False}


def test_lluvia_solo_de_adentro_y_viento_propio():
    salida = ss.solo_lo_propio([est("BAHIA BLANCA CENTRO", 3.0, 20.0), est("BAHIA BLANCA AERO", 9.0, 40.0)], BAHIA)
    r = ss.resumir(salida)
    assert r["lluvia_1h_mm"] == 3.0          # el aeropuerto no es la lluvia de Bahía
    assert r["viento_max_kmh"] == 20.0       # el viento medido es el de adentro


def test_sin_viento_propio_usa_el_mas_cercano():
    salida = ss.solo_lo_propio([est("BAHIA BLANCA CENTRO", 0.0, None), est("BAHIA BLANCA AERO", 0.0, 30.0)], BAHIA)
    assert ss.resumir(salida)["viento_max_kmh"] == 30.0


def test_sin_pluviometro_propio_no_hay_lluvia_medida():
    salida = ss.solo_lo_propio([est("BAHIA BLANCA CENTRO", 5.0, 10.0)], {"id": "ingeniero_white"})
    assert ss.resumir(salida)["lluvia_1h_mm"] is None
    assert ss.resumir(salida)["viento_max_kmh"] == 10.0


def test_anemometro_trabado_con_un_uno_suelto():
    ahora = datetime(2026, 12, 1, 6, 0, tzinfo=timezone.utc)
    serie = lambda v: [{"utc": f"2026-12-01T{2 + i // 12:02d}:{(i % 12) * 5:02d}:00+00:00", "viento": x}
                       for i, x in enumerate(v)]
    h = {"PUNTA ALTA": serie([0.0] * 30 + [1.0] + [0.0] * 10), "BAHIA BLANCA CENTRO": serie([18.0] * 41)}
    assert ss.vientos_trabados(h, ahora) == ["PUNTA ALTA"]


def fila(estacion, hora, e, r):
    return {"estacion": estacion, "hora": hora, "estacion_mm": e, "radar_mm": r, "confiable": True,
            "ventana": "alineada"}


def test_ajuste_noche_del_30_11():
    reg = [fila("BAHIA BLANCA CENTRO", "2026-12-01T02:00:00Z", 2.8, 1.7),
           fila("GRUMBEIN", "2026-12-01T02:00:00Z", 7.6, 0.7),
           fila("BAHIA BLANCA AERO", "2026-12-01T02:00:00Z", 0.0, 5.0)]   # no es de adentro
    a = cc.ajuste_localidades(reg, datetime(2026, 12, 1, 2, 30, tzinfo=timezone.utc), [BAHIA])
    assert a["bahia_blanca"]["factor"] == round(10.4 / 2.4, 2)
    assert a["bahia_blanca"]["valido_hasta_utc"] == "2026-12-01T05:00:00Z"


def test_ajuste_sin_lluvia_no_hay_factor_y_tiene_tope():
    ahora = datetime(2026, 12, 1, 2, 30, tzinfo=timezone.utc)
    seco = cc.ajuste_localidades([fila("GRUMBEIN", "2026-12-01T02:00:00Z", 0.0, 0.1)], ahora, [BAHIA])
    assert seco["bahia_blanca"]["factor"] is None
    alto = cc.ajuste_localidades([fila("GRUMBEIN", "2026-12-01T02:00:00Z", 30.0, 0.5)], ahora, [BAHIA])
    assert alto["bahia_blanca"]["factor"] == cc.AJUSTE_MAX
