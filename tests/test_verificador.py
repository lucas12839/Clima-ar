"""Verificador único (plan 2, bloque 11): registra lo dicho y lo controla con lo que pasó."""
from datetime import datetime, timedelta, timezone

import verificador as vf

T0 = datetime(2026, 12, 1, 18, 0, tzinfo=timezone.utc)
LOCS = ["bahia_blanca", "punta_alta"]


def entradas(ahora, *, r10=None, aviso=None, nucleos=None, rayos=0, est=None, ambiente=None,
             fenomenos=None, formacion=None):
    """Un ciclo: el radar llega con 20 min de atraso."""
    radar_utc = vf.iso(ahora - timedelta(minutes=20))
    r10 = r10 or {}
    locs = {}
    for loc in LOCS:
        locs[loc] = {"aviso_llegada": (aviso or {}).get(loc), "fenomenos": (fenomenos or {}).get(loc) or {}}
    seg = []
    form_locs = {}
    if formacion:
        seg = [{"id": "F1", "latitud": formacion[0], "longitud": formacion[1]}]
        form_locs = {"bahia_blanca": {"grado": formacion[2], "nube_mas_cercana_km": 12.0, "seguimientos": ["F1"]}}
    return {
        "capas": {"observado_radar": {"radar_utc": radar_utc,
                                      "hasta_10km": {loc: r10.get(loc, 0.0) for loc in LOCS}}},
        "radar": {"actualizado": radar_utc, "nowcast": {"nucleos_georreferenciados": [
            {"dbz": d, "georreferencia": {"latitud": la, "longitud": lo}} for la, lo, d in (nucleos or [])]}},
        "sup": {"generado_utc": vf.iso(ahora), "localidades": est or {loc: {"lluvia_1h_mm": 0.0, "rafaga_max_kmh": 20.0}
                                                                      for loc in LOCS}},
        "rayos": {"actualizado_utc": vf.iso(ahora),
                  "rayos": [[-38.7, -62.2, ahora.timestamp() - 60, rayos]] if rayos else []},
        "final": {"actualizado_utc": vf.iso(ahora),
                  "tipo_tiempo": {"localidades": locs, "ambiente": ambiente or {"nivel": "poco_favorable"}}},
        "pred": {}, "form": {"generado_utc": vf.iso(ahora), "seguimiento": seg, "localidades": form_locs},
        "alarma": {},
    }


def correr(ciclos):
    estado, res = {}, None
    hechos, omis = [], []
    for i, kw in enumerate(ciclos):
        estado, res, h, o = vf.ciclo(T0 + timedelta(minutes=10 * i), entradas(T0 + timedelta(minutes=10 * i), **kw), estado)
        hechos += h
        omis += o
    return estado, res, hechos, omis


def test_sin_actividad_no_registra_nada():
    estado, res, hechos, omis = correr([{}] * 12)
    assert not estado["abiertos"] and not estado["cerrados"] and not hechos and not omis
    assert all(v["estado"] in ("sin medir", "sin forma de medir") for v in res["herramientas"].values())


def test_aviso_cumplido_cuenta_una_vez_con_anticipacion():
    av = {"bahia_blanca": {"tipo": "tormenta", "minutos_desde_ahora": 30.0}}
    # 3 ciclos con aviso (es UN aviso), después llega la tormenta (radar de T0+30 visto en T0+50).
    ciclos = [{"aviso": av}] * 3 + [{}, {}, {"r10": {"bahia_blanca": 40.0}}] + [{}] * 8
    estado, res, hechos, _ = correr(ciclos)
    llegada = [h for h in hechos if h["h"] == "llegada_tormenta"]
    assert len(llegada) == 1
    assert llegada[0]["resultado"] == "cumplido"
    # Visto en T0 (página), llegó a la hora de radar T0+30: 30 min de anticipación real.
    assert llegada[0]["anticipacion_min"] == 30.0
    r = res["herramientas"]["llegada_tormenta"]
    assert r["casos"] == 1 and r["cumplidos"] == 1 and r["estado"] == "sin medir"


def test_aviso_no_cumplido_y_llegada_sin_aviso():
    av = {"punta_alta": {"tipo": "tormenta", "minutos_desde_ahora": 20.0}}
    ciclos = [{"aviso": av}] + [{}] * 8 + [{"r10": {"bahia_blanca": 30.0}}] + [{}] * 3
    estado, res, hechos, omis = correr(ciclos)
    assert [h["resultado"] for h in hechos if h["h"] == "llegada_tormenta"] == ["no_cumplido"]
    sin_aviso = [o for o in omis if o["loc"] == "bahia_blanca" and o["h"] == "llegada_tormenta"]
    assert sin_aviso and not sin_aviso[0]["avisada"]
    assert res["herramientas"]["llegada_tormenta"]["pasaron_avisadas_pct"] == 0.0


def test_hueco_de_radar_no_es_falsa_alarma():
    av = {"bahia_blanca": {"tipo": "lluvia", "minutos_desde_ahora": 10.0}}
    estado = {}
    ahora = T0
    estado, *_ = vf.ciclo(ahora, entradas(ahora, aviso=av), estado)
    # El radar se corta 3 h: se resuelve como "sin datos", nunca como "no se cumplió".
    hechos = []
    for i in range(1, 25):
        ahora = T0 + timedelta(minutes=10 * i)
        e = entradas(ahora)
        e["capas"] = {}
        estado, res, h, _ = vf.ciclo(ahora, e, estado)
        hechos += h
    assert [h["resultado"] for h in hechos] == ["sin_datos"]
    assert res["herramientas"]["llegada_lluvia"]["casos"] == 0


def test_misma_imagen_de_radar_no_se_duplica():
    estado = {}
    for _ in range(3):
        estado, *_ = vf.ciclo(T0, entradas(T0, r10={"bahia_blanca": 20.0}), estado)
    assert sum(1 for o in estado["obs"] if o.get("radar_utc")) == 1


def test_ambiente_severas_se_controla_con_nucleo_y_rayos():
    amb = {"nivel": "favorable_severas"}
    ciclos = [{"ambiente": amb}] + [{}] * 10 + [{"nucleos": [(-38.5, -62.0, 58.0)], "rayos": 30}] + [{}] * 30
    estado, res, hechos, omis = correr(ciclos)
    amb_h = [h for h in hechos if h["h"] == "ambiente_severas"]
    assert [h["resultado"] for h in amb_h] == ["cumplido"]
    sev = [o for o in omis if o["h"] == "ambiente_severas"]
    assert sev and sev[0]["avisada"]


def test_ambiente_sin_severa_es_no_cumplido():
    amb = {"nivel": "favorable_severas"}
    estado, res, hechos, _ = correr([{"ambiente": amb}] + [{"rayos": 2}] * 40)
    assert [h["resultado"] for h in hechos if h["h"] == "ambiente_severas"] == ["no_cumplido"]


def test_viento_sin_estacion_se_controla_con_la_estacion():
    fen = {"bahia_blanca": {"viento": {"grado": 2, "fuente": "modelo", "cuando": "ahora"}}}
    est_baja = {"bahia_blanca": {"rafaga_max_kmh": 35.0}}
    estado, res, hechos, _ = correr([{"fenomenos": fen, "est": est_baja}] + [{"est": est_baja}] * 8)
    v = [h for h in hechos if h["h"] == "viento"]
    assert [h["resultado"] for h in v] == ["no_cumplido"] and v[0]["medido_grado"] == 1


def test_viento_medido_por_estacion_no_se_verifica():
    fen = {"bahia_blanca": {"viento": {"grado": 2, "fuente": "estaciones", "cuando": "ahora"}}}
    estado, *_ = correr([{"fenomenos": fen}] * 3)
    assert not estado["abiertos"]


def test_granizo_queda_sin_forma_de_medir():
    fen = {"bahia_blanca": {"granizo": {"grado": 1, "fuente": "radar", "cuando": "ahora"}}}
    estado, res, hechos, _ = correr([{"fenomenos": fen}] + [{}] * 8)
    assert [h["resultado"] for h in hechos if h["h"] == "granizo"] == ["sin_forma_de_medir"]
    assert res["herramientas"]["granizo"]["estado"] == "sin forma de medir"


def test_formacion_cumplida_con_nucleo_cerca_de_la_nube():
    ciclos = [{"formacion": (-38.6, -61.9, 3)}] + [{}] * 3 + [{"nucleos": [(-38.62, -61.95, 30.0)]}] + [{}] * 8
    estado, res, hechos, _ = correr(ciclos)
    assert [h["resultado"] for h in hechos if h["h"] == "formacion_se_forma"] == ["cumplido"]


def test_estado_posible_y_medido():
    estado = {"acumulado": {"llegada_tormenta": {"cumplido": 18, "no_cumplido": 12},
                            "llegada_lluvia": {"cumplido": 25, "no_cumplido": 5}}}
    res = vf.resumen(estado, T0)["herramientas"]
    assert res["llegada_tormenta"]["estado"] == "posible" and res["llegada_tormenta"]["de_cada_10"] == 6
    assert res["llegada_lluvia"]["estado"] == "medido"


def test_formacion_donde_ya_habia_tormenta_no_cuenta():
    ciclos = [{"formacion": (-38.6, -61.9, 2), "nucleos": [(-38.61, -61.91, 35.0)]}] + [{}] * 8
    estado, res, hechos, _ = correr(ciclos)
    assert [h["resultado"] for h in hechos if h["h"] == "formacion_posible"] == ["ya_estaba"]
    assert res["herramientas"]["formacion_posible"]["casos"] == 0
