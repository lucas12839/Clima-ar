"""Validación de cada estación contra el SMN o sus vecinas (01/12/2026)."""
from datetime import datetime, timedelta, timezone

from scripts.estaciones import validacion_estaciones as val

AHORA = datetime(2026, 12, 1, 22, 10, tzinfo=timezone.utc)
AERO = (-38.715, -62.163)
CENTRO = (-38.713, -62.266)
GRUN = (-38.756, -62.107)


def _horas(n):
    return [AHORA - timedelta(hours=n - i) for i in range(n)]


def _armar(factor_grun, n=12):
    historial = {"BAHIA BLANCA CENTRO": [], "GRUMBEIN": []}
    estado = {}
    for i, t in enumerate(_horas(n)):
        ref_v = 20.0 + i
        u = t.isoformat()
        historial["BAHIA BLANCA CENTRO"].append({"utc": u, "viento": ref_v * 0.95, "temp": 20.5, "presion": 1001.0 + i * 0.2})
        historial["GRUMBEIN"].append({"utc": u, "viento": ref_v * factor_grun, "temp": 19.8, "presion": None})
        ref = {"nombre": val.REFERENCIA, "lat": AERO[0], "lon": AERO[1], "utc": u, "viento_kmh": ref_v,
               "temperatura_c": 20.0, "presion_hpa": 1000.0 + i * 0.2, "humedad_pct": 50.0}
        est = [{"nombre": "BAHIA BLANCA CENTRO", "lat": CENTRO[0], "lon": CENTRO[1]},
               {"nombre": "GRUMBEIN", "lat": GRUN[0], "lon": GRUN[1]}]
        val.agregar_pares_smn(estado, ref, est, historial, t)
    return estado


def test_anemometro_que_mide_de_menos_no_representa():
    # Grünbein midió 0,58 del viento del aeropuerto del 01/12; Centro 0,94.
    estado = _armar(0.58)
    centro = val.contra_smn(estado["pares_smn"]["BAHIA BLANCA CENTRO"])
    grun = val.contra_smn(estado["pares_smn"]["GRUMBEIN"])
    assert centro["viento_kmh"]["estado"] == "validada"
    assert centro["temperatura_c"]["estado"] == "validada"
    assert centro["presion_hpa"]["estado"] == "validada"      # mismo cambio por hora, otro valor
    assert grun["viento_kmh"]["estado"] == "no_representativa"
    assert grun["temperatura_c"]["estado"] == "validada"


def test_pocas_horas_queda_sin_validar():
    estado = _armar(1.0, n=5)
    assert val.contra_smn(estado["pares_smn"]["GRUMBEIN"])["viento_kmh"]["estado"] == "sin_validar"


def test_no_repite_el_mismo_parte_y_guarda_48_h():
    estado = _armar(1.0)
    n = len(estado["pares_smn"]["GRUMBEIN"])
    ref = {"nombre": val.REFERENCIA, "lat": AERO[0], "lon": AERO[1], "utc": _horas(12)[-1].isoformat(),
           "viento_kmh": 30.0}
    val.agregar_pares_smn(estado, ref, [{"nombre": "GRUMBEIN", "lat": GRUN[0], "lon": GRUN[1]}], {}, AHORA)
    assert len(estado["pares_smn"]["GRUMBEIN"]) == n
    val.agregar_pares_smn(estado, None, [], {}, AHORA + timedelta(hours=60))
    assert "GRUMBEIN" not in estado["pares_smn"]


def test_lejos_del_smn_se_compara_con_las_vecinas():
    hist, coords = {}, {"VILLA VENTANA": (-38.087, -61.95), "SIERRAS GRANDES": (-38.156, -61.912),
                        "ARROYO PANTANOSO": (-37.965, -61.882)}
    for i in range(60):
        u = (AHORA - timedelta(minutes=6 * (60 - i))).isoformat()
        hist.setdefault("VILLA VENTANA", []).append({"utc": u, "viento": 40.0, "temp": 18.0})
        hist.setdefault("SIERRAS GRANDES", []).append({"utc": u, "viento": 20.0, "temp": 17.5})
        hist.setdefault("ARROYO PANTANOSO", []).append({"utc": u, "viento": 20.0, "temp": 18.2})
    r = val.contra_vecinas("VILLA VENTANA", hist["VILLA VENTANA"], hist, coords)
    assert r["viento_kmh"]["estado"] == "validada"            # 2,0 veces: el terreno de las sierras
    hist["VILLA VENTANA"] = [dict(x, viento=2.0) for x in hist["VILLA VENTANA"]]
    r = val.contra_vecinas("VILLA VENTANA", hist["VILLA VENTANA"], hist, coords)
    assert r["viento_kmh"]["estado"] == "no_representativa"


def test_controlar_descarta_el_viento_que_no_representa(tmp_path, monkeypatch):
    from scripts.estaciones import senales_superficie as ss
    estado = _armar(0.58)
    monkeypatch.setattr(val, "ESTADO", tmp_path / "v.json")
    (tmp_path / "v.json").write_text(__import__("json").dumps(estado))
    es = [{"nombre": "GRUMBEIN", "lat": GRUN[0], "lon": GRUN[1], "red": "bcp", "utc": AHORA.isoformat(),
           "viento_kmh": 15.0, "rafaga_kmh": 25.0, "temperatura_c": 20.0, "direccion_grados": 180.0},
          {"nombre": val.REFERENCIA, "lat": AERO[0], "lon": AERO[1], "red": "smn", "utc": AHORA.isoformat(),
           "viento_kmh": 30.0, "temperatura_c": 20.0}]
    anot = ss.controlar(es, {}, AHORA)
    assert es[0]["viento_kmh"] is None and es[0]["rafaga_kmh"] is None
    assert es[0]["validacion"]["viento_kmh"] == "no_representativa"
    assert any("no representa" in a["motivo"] for a in anot)



def test_rafaga_de_mas_contra_el_viento_medio_oficial():
    from scripts.estaciones import senales_superficie as ss
    es = [{"nombre": "BAHIA BLANCA CENTRO", "lat": CENTRO[0], "lon": CENTRO[1], "red": "bcp", "utc": AHORA.isoformat(),
           "viento_kmh": 42.0, "rafaga_kmh": 92.0},
          {"nombre": val.REFERENCIA, "lat": AERO[0], "lon": AERO[1], "red": "smn", "utc": AHORA.isoformat(),
           "viento_kmh": 42.5}]
    anot = ss.controlar(es, {}, AHORA)
    assert es[0]["rafaga_kmh"] is None and any("sin confirmar" in a["motivo"] for a in anot)
    es[0].update(rafaga_kmh=69.0, descartes={})
    ss.controlar(es, {}, AHORA)
    assert es[0]["rafaga_kmh"] == 69.0          # 1,6 veces: normal


def test_rafaga_oficial_del_metar(tmp_path, monkeypatch):
    import json
    from scripts.estaciones import senales_superficie as ss
    f = tmp_path / "sazb.json"
    f.write_text(json.dumps({"obsTime_utc": AHORA.isoformat(), "rafaga_kt": 38}))
    monkeypatch.setattr(ss, "SAZB", f)
    r = ss.rafaga_oficial(AHORA)
    assert r["valor"] == 70                                     # 38 nudos
    es = [{"nombre": "BAHIA BLANCA CENTRO", "lat": CENTRO[0], "lon": CENTRO[1], "red": "bcp", "utc": AHORA.isoformat(),
           "viento_kmh": 42.0, "rafaga_kmh": 88.0},
          {"nombre": val.REFERENCIA, "lat": AERO[0], "lon": AERO[1], "red": "smn", "utc": AHORA.isoformat(),
           "viento_kmh": 42.5}]
    ss.controlar(es, {}, AHORA)
    assert es[0]["rafaga_kmh"] == 88.0          # con 70 oficiales, 88 (1,26 veces) es posible
    assert es[1]["rafaga_kmh"] == 70            # el aeropuerto ya tiene su ráfaga
    assert ss.rafaga_oficial(AHORA + timedelta(hours=2)) is None   # parte viejo


def test_rafaga_sin_confirmar_se_muestra_como_tal():
    """01/12/2026 (22:52): Centro midió 85 km/h con 46 de viento medio en el aeropuerto.
    No se usa para el nivel, pero arriba se muestra "sin confirmar" (no "sin medición")."""
    from scripts.estaciones import senales_superficie as ss
    es = [{"nombre": "BAHIA BLANCA CENTRO", "lat": CENTRO[0], "lon": CENTRO[1], "red": "bcp", "utc": AHORA.isoformat(),
           "viento_kmh": 47.0, "rafaga_kmh": 85.0},
          {"nombre": val.REFERENCIA, "lat": AERO[0], "lon": AERO[1], "red": "smn", "utc": AHORA.isoformat(),
           "viento_kmh": 46.4}]
    ss.controlar(es, {}, AHORA)
    assert es[0]["rafaga_kmh"] is None and es[0]["rafaga_sin_confirmar_kmh"] == 85.0
    v = ss.tiempo_ahora(es)["bahia_blanca"]["viento"]
    assert v["rafaga"] is None and v["rafaga_sin_confirmar"] == 85.0
    assert v["rafaga_estacion"] == "BAHIA BLANCA CENTRO"


def test_viento_oficial_raro_no_valida_la_rafaga(tmp_path, monkeypatch):
    """02/12/2026, 08 UTC: el sinóptico del aeropuerto dio 68 km/h y el METAR del mismo
    aeropuerto 17 nudos (31 km/h). Con 68 de referencia, los 63 de Centro pasaban el control."""
    import json
    from scripts.estaciones import senales_superficie as ss
    f = tmp_path / "sazb.json"
    f.write_text(json.dumps({"obsTime_utc": AHORA.isoformat(), "viento_kt": 17, "rafaga_kt": None}))
    monkeypatch.setattr(ss, "SAZB", f)

    def caso(sinoptico):
        return [{"nombre": "BAHIA BLANCA CENTRO", "lat": CENTRO[0], "lon": CENTRO[1], "red": "bcp",
                 "utc": AHORA.isoformat(), "viento_kmh": 29.0, "rafaga_kmh": 63.0},
                {"nombre": val.REFERENCIA, "lat": AERO[0], "lon": AERO[1], "red": "smn", "utc": AHORA.isoformat(),
                 "viento_kmh": sinoptico}]
    es = caso(68.4)
    anot = ss.controlar(es, {}, AHORA)
    assert es[1]["viento_kmh"] == 31.5 and es[1]["viento_sinoptico_descartado_kmh"] == 68.4
    assert any("no coinciden" in a["motivo"] for a in anot)
    assert es[0]["rafaga_kmh"] is None and es[0]["rafaga_sin_confirmar_kmh"] == 63.0   # 2 veces 31,5
    # Si coinciden (lo normal), el sinóptico queda como está.
    es = caso(36.0)
    ss.controlar(es, {}, AHORA)
    assert es[1]["viento_kmh"] == 36.0 and "viento_sinoptico_descartado_kmh" not in es[1]
    assert es[0]["rafaga_kmh"] == 63.0                                                 # 1,75 veces
