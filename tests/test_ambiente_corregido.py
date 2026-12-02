"""Ambiente corregido con estaciones (plan 2, bloque 8, 02/12/2026)."""
from datetime import datetime, timedelta, timezone

import ambiente_corregido as ac

AHORA = datetime(2026, 12, 2, 18, 0, tzinfo=timezone.utc)
LOCS = [{"id": "bahia_blanca", "lat": -38.7176, "lon": -62.2654}]
MODELO = {"puntos": [{"punto": "BB", "latitud": -38.71, "longitud": -62.26, "datos": [
    {"tiempo_utc": "2026-12-02T18:00", "temperature_2m": 28.0, "dew_point_2m": 12.0,
     "surface_pressure": 1010.0, "temperature_500hPa": -12.0, "cape": 900.0, "lifted_index_gfs": -1.0}]}]}


def _est(**k):
    base = {"nombre": "BAHIA BLANCA CENTRO", "lat": -38.7128, "lon": -62.2658, "red": "bcp",
            "utc": (AHORA - timedelta(minutes=5)).isoformat(), "calidad": "confiable",
            "temperatura_c": 30.0, "humedad_pct": None}
    base.update(k)
    return base


def test_burbuja_igual_que_metpy():
    # Valores de referencia de MetPy 1.6 (parcel_profile), calculados el 02/12/2026.
    assert abs(ac.temperatura_burbuja(30, 20, 1000) - (-3.81)) < 0.2
    assert abs(ac.temperatura_burbuja(13.1, 10.1, 1016.6) - (-24.89)) < 0.2
    assert abs(ac.temperatura_burbuja(25, 5, 960) - (-17.14)) < 0.2


def test_rocio_desde_humedad():
    assert abs(ac.rocio_desde_humedad(20.0, 100.0) - 20.0) < 0.05
    assert abs(ac.rocio_desde_humedad(30.0, 50.0) - 18.4) < 0.2
    assert ac.rocio_desde_humedad(20.0, None) is None


def test_corrige_con_la_estacion_y_dice_que_corrigio():
    r = ac.corregir(-38.72, -62.27, AHORA, MODELO, [_est()], None, LOCS)
    assert r["corregido"] == "temperatura"          # sin humedad medida: rocío del modelo
    assert r["ie"] < r["modelo"]["ie"]               # 2 °C más caliente medido: más inestable
    r2 = ac.corregir(-38.72, -62.27, AHORA, MODELO, [_est(humedad_pct=60.0)], None, LOCS)
    assert r2["corregido"] == "temperatura_y_humedad"
    assert r2["ie"] < r["ie"]                        # rocío medido ~21 °C, más húmedo que el modelo


def test_estacion_vieja_lejana_o_dudosa_no_se_usa():
    vieja = _est(utc=(AHORA - timedelta(minutes=40)).isoformat())
    lejos = _est(lat=-37.5, lon=-62.1)
    dudosa = _est(calidad="dudosa")
    for e in (vieja, lejos, dudosa):
        r = ac.corregir(-38.72, -62.27, AHORA, MODELO, [e], None, LOCS)
        assert r["fuente"] == "modelo" and r["ie"] == r["modelo"]["ie"]


def test_sin_modelo_o_modelo_de_otra_hora():
    assert ac.corregir(-38.72, -62.27, AHORA, None, [_est()], None, LOCS)["estado"] == "sin_modelo"
    r = ac.corregir(-38.72, -62.27, AHORA + timedelta(hours=3), MODELO, [_est()], None, LOCS)
    assert r["estado"] == "sin_modelo"


def test_control_con_el_satelite():
    def sat(ie, edad_min=30):
        hora = (AHORA - timedelta(minutes=edad_min)).isoformat()
        return {"disponible": True, "localidades": {"bahia_blanca": {"ultimo_despejado": {
            "inestabilidad": {"hora_utc": hora, "valores": {"indice_elevacion_c": ie}}}}}}
    r = ac.corregir(-38.72, -62.27, AHORA, MODELO, [_est()], sat(r_ie := 8.0), LOCS)
    assert r["satelite"]["ie"] == r_ie and r["control_satelite"] == "no_es_seguro"
    r = ac.corregir(-38.72, -62.27, AHORA, MODELO, [_est()], sat(r["ie"] + 1.0), LOCS)
    assert r["control_satelite"] == "coincide"
    r = ac.corregir(-38.72, -62.27, AHORA, MODELO, [_est()], sat(8.0, edad_min=240), LOCS)
    assert r["satelite"] is None and r["control_satelite"] == "sin_satelite"
    assert ac.comparar(-3.0, 3.0) == "no_es_seguro" and ac.comparar(-1.0, 1.0) == "coincide"


def test_pagina_dice_no_es_seguro_si_las_fuentes_se_contradicen():
    import ambiente_severo as asv
    amb = {"nivel": "favorable_tormentas", "etiqueta": "Ambiente favorable a tormentas"}
    sat_estable = {"disponible": True, "localidades": {"bahia_blanca": {"ultimo_despejado": {
        "inestabilidad": {"hora_utc": AHORA.isoformat(), "valores": {"indice_elevacion_c": 9.0}}}}}}
    corr = ac.corregir(-38.72, -62.27, AHORA, MODELO, [_est()], sat_estable, LOCS)
    r = asv.confirmar(amb, rayos_10min=5, corregido=corr)
    assert r["confirmado"] and r["no_es_seguro"] == ["el satélite mide otro ambiente"]
    assert r["etiqueta_pagina"].endswith("(no es seguro: el satélite mide otro ambiente)")
    assert r["ambiente_corregido"]["control_satelite"] == "no coincide: no es seguro"
    # Estación fría: con lo medido el aire está estable aunque el modelo diga favorable.
    corr = ac.corregir(-38.72, -62.27, AHORA, MODELO, [_est(temperatura_c=10.0, humedad_pct=40.0)], None, LOCS)
    r = asv.confirmar(amb, rayos_10min=5, corregido=corr)
    assert "con lo que miden las estaciones el aire está estable" in r["no_es_seguro"]
    # Todo coincide: la etiqueta queda igual.
    corr = ac.corregir(-38.72, -62.27, AHORA, MODELO, [_est()], None, LOCS)
    r = asv.confirmar(amb, rayos_10min=5, corregido=corr)
    assert r["no_es_seguro"] == [] and r["etiqueta_pagina"] == "Ambiente favorable a tormentas"
    assert asv.confirmar(amb, rayos_10min=5)["ambiente_corregido"] is None


def test_verificador_reinicia_la_cuenta_cuando_cambia_la_regla():
    import verificador as v
    estado = {"acumulado": {"formacion_se_forma": {"no_cumplido": 1}, "llegada_lluvia": {"cumplido": 3}},
              "abiertos": {"a": {"h": "formacion_se_forma"}, "b": {"h": "llegada_lluvia"}},
              "cerrados": [{"h": "formacion_posible"}, {"h": "llegada_lluvia"}]}
    assert {"formacion_se_forma", "formacion_posible"} <= set(v.reiniciar_reglas_nuevas(estado))
    assert "formacion_se_forma" not in estado["acumulado"] and estado["acumulado"]["llegada_lluvia"]
    assert list(estado["abiertos"]) == ["b"] and estado["cerrados"] == [{"h": "llegada_lluvia"}]
    estado["acumulado"]["formacion_se_forma"] = {"cumplido": 1}
    assert v.reiniciar_reglas_nuevas(estado) == []          # una sola vez
    assert estado["acumulado"]["formacion_se_forma"] == {"cumplido": 1}
