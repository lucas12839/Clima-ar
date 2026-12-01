"""Bloque 9: predicción siempre a la vista ("¿se acerca algo?")."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import numpy as np

import scripts.prediccion_localidad as pl

RADAR = datetime(2026, 11, 30, 18, 0, tzinfo=timezone.utc)


def campo_con_eco(x, y, dbz, r=5, shape=(200, 200)):
    c = np.zeros(shape, dtype=np.float32)
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    c[(xx - x) ** 2 + (yy - y) ** 2 <= r ** 2] = dbz
    return c


def hacia_el_este(shape=(200, 200), vel=1.0):
    return np.full(shape, vel, dtype=np.float32), np.zeros(shape, dtype=np.float32)


def predecir(campo, edad=10.0, rayos=None, satelite=None, alarma=False, ajuste=None, mov=True):
    u, v = hacia_el_este() if mov else (None, None)
    puntos = pl.trazar(campo, u, v, 150, 100, 5)
    return pl.predecir("Bahía Blanca", puntos, edad, 1.0, rayos or [], satelite, alarma, ajuste or {},
                       mov, RADAR + timedelta(minutes=edad), RADAR)


def test_lluvia_desde_el_oeste_con_hora():
    p = predecir(campo_con_eco(90, 100, 25))
    assert p["estado"] == "lluvia"
    assert p["desde"] == "el oeste"
    assert p["minutos"] == 40.0          # 50 min de camino - 10 de atraso del radar
    assert p["texto"] == "Lluvia acercándose desde el oeste, llegaría en ~40 min"


def test_tormenta_confirmada_por_rayos():
    p = predecir(campo_con_eco(90, 100, 45), rayos=[(102.0, 100.0)])
    assert p["estado"] == "tormenta" and p["confirmada"] is True
    assert p["fuentes"] == ["radar", "rayos"]
    assert p["texto"] == "Tormenta llega en ~40 min, desde el oeste"


def test_tormenta_confirmada_por_satelite_o_estaciones():
    sat = np.full((200, 200), 5.0)
    sat[90:110, 90:115] = -50.0
    assert predecir(campo_con_eco(90, 100, 45), satelite=sat)["fuentes"] == ["radar", "satélite"]
    assert predecir(campo_con_eco(90, 100, 45), alarma=True)["fuentes"] == ["radar", "estaciones"]


def test_tormenta_sin_segunda_fuente_no_da_hora():
    p = predecir(campo_con_eco(90, 100, 45))
    assert p["estado"] == "tormenta_sin_confirmar" and p["confirmada"] is False
    assert "min" not in p["texto"]


def test_radar_viejo_no_confirma():
    p = predecir(campo_con_eco(60, 100, 45), edad=40.0, rayos=[(80.0, 100.0)])
    assert p["estado"] == "tormenta_sin_confirmar"


def test_tormenta_sin_anticipacion_cuenta_como_llegando():
    p = predecir(campo_con_eco(140, 100, 45), edad=10.0, rayos=[(150.0, 100.0)])
    # A 0-5 min de camino con 10 de atraso ya estaría encima.
    assert p["estado"] == "encima_tormenta"
    p = predecir(campo_con_eco(125, 100, 45), edad=10.0, rayos=[(150.0, 100.0)])
    assert p["estado"] == "tormenta_llegando"
    assert pl.tipo_verificable(p) == "tormenta"


def test_nada_y_sin_radar():
    assert predecir(np.zeros((200, 200), np.float32))["texto"] == "Nada se acerca en las próximas 2 horas"
    assert predecir(campo_con_eco(90, 100, 45), edad=90.0)["estado"] == "sin_radar"
    # Sin movimiento medido y ecos lejos: no inventa que no llega nada.
    assert predecir(campo_con_eco(90, 100, 25), mov=False)["estado"] == "sin_movimiento"


def test_eco_que_se_aleja_no_llega():
    p = predecir(campo_con_eco(180, 100, 45))   # está al este y se mueve al este
    assert p["estado"] == "nada"


def test_ajuste_corre_la_hora():
    aj = {"lluvia": {"corrimiento_min": 5.0, "margen_min": 20}}
    p = predecir(campo_con_eco(90, 100, 25), ajuste=aj)
    assert p["minutos"] == 45.0 and p["margen_min"] == 20


def test_registrar_no_duplica_refrescos():
    pred = {"bahia_blanca": {"estado": "nada", "radar_utc": pl.iso(RADAR)}}
    pend = pl.registrar([], pred, RADAR)
    pend = pl.registrar(pend, pred, RADAR + timedelta(minutes=2))
    assert len(pend) == 1
    assert pl.registrar([], {"x": {"estado": "encima_lluvia", "radar_utc": pl.iso(RADAR)}}, RADAR) == []


def _obs(minutos_con_eco, dbz=40.0):
    return {pl.iso(RADAR + timedelta(minutes=m)): {"bahia_blanca": dbz if m in minutos_con_eco else 0.0}
            for m in range(10, 130, 10)}


def test_verificar_aciertos_falsas_alarmas_y_sin_aviso():
    fin = RADAR + timedelta(minutes=130)
    pend = [{"loc": "bahia_blanca", "tipo": "tormenta", "radar_utc": pl.iso(RADAR),
             "emitido_utc": pl.iso(RADAR + timedelta(minutes=15)),
             "llegada_radar_utc": pl.iso(RADAR + timedelta(minutes=40))}]
    quedan, acum, hechas = pl.verificar(list(pend), _obs({50, 60}), {}, fin)
    assert quedan == [] and acum["tormenta"]["aciertos"] == 1
    assert hechas[0]["error_min"] == 10.0
    assert acum["tormenta"]["anticipacion_min"] == [35.0]
    _, acum, _ = pl.verificar(list(pend), _obs(set()), {}, fin)
    assert acum["tormenta"]["falsas_alarmas"] == 1
    nada = [{"loc": "bahia_blanca", "tipo": "nada", "radar_utc": pl.iso(RADAR)}]
    _, acum, _ = pl.verificar(nada, _obs({70}, dbz=25.0), {}, fin)
    assert acum["nada"]["sin_aviso"] == 1
    # La ventana todavía no se cerró: queda pendiente.
    quedan, _, _ = pl.verificar(list(pend), _obs({50}), {}, RADAR + timedelta(minutes=60))
    assert len(quedan) == 1


def test_ajustar_con_casos():
    acum = {"tormenta": {**pl._vacio(), "aciertos": 27, "falsas_alarmas": 3,
                         "errores_min": [10, 12, 8, 10, 30, 10, 9, 11, 10] * 3 + [10, 10, 10]}}
    aj = pl.ajustar(acum)["tormenta"]
    assert aj["corrimiento_min"] == 10.0
    assert aj["margen_min"] == 10          # 80 % de los errores dentro de 2 min -> mínimo 10
    assert aj["confianza_pct"] == 90
    # Auditoría 01/12/2026: el aviso que llegó tarde es un fallo (no suma como acierto).
    acum["tormenta"]["tarde"] = 6
    assert pl.ajustar(acum)["tormenta"]["confianza_pct"] == 70
    # Menos de 30 casos: sin corrimiento, sin margen y sin acierto (no están medidos).
    aj = pl.ajustar({"lluvia": {**pl._vacio(), "aciertos": 9, "falsas_alarmas": 1,
                                "errores_min": [40] * 10}})["lluvia"]
    assert aj["corrimiento_min"] == 0.0 and aj["margen_min"] is None
    assert aj["confianza_pct"] is None
    # El corrimiento tiene tope.
    aj = pl.ajustar({"lluvia": {**pl._vacio(), "errores_min": [60] * 30}})["lluvia"]
    assert aj["corrimiento_min"] == pl.CORRIMIENTO_MAX_MIN


def test_api_recalcula_minutos_y_vence(tmp_path, monkeypatch):
    import app

    ahora = datetime.now(timezone.utc)
    datos = {"generado_utc": pl.iso(ahora - timedelta(minutes=5)), "localidades": {
        "bahia_blanca": {"estado": "tormenta", "texto": "Tormenta llega en ~40 min, desde el oeste",
                         "llegada_utc": pl.iso(ahora + timedelta(minutes=30)), "margen_min": 15,
                         "confirmada": True, "fuentes": ["radar", "rayos"]},
        "medanos": {"estado": "nada", "texto": "Nada se acerca en las próximas 2 horas"}}}
    f = tmp_path / "prediccion_localidad.json"
    f.write_text(json.dumps(datos), encoding="utf-8")
    monkeypatch.setattr(app, "PREDICCION_LOCALIDAD_FILE", f)
    p = app._prediccion_por_localidad()
    assert p["bahia_blanca"]["texto"] == "Tormenta llega en ~30 min, desde el oeste"
    assert 29 <= p["bahia_blanca"]["minutos"] <= 30
    assert p["medanos"]["minutos"] is None
    datos["generado_utc"] = pl.iso(ahora - timedelta(minutes=40))
    f.write_text(json.dumps(datos), encoding="utf-8")
    assert app._prediccion_por_localidad() == {}
    locs = app._localidades_resumen()
    assert all(l["prediccion"]["estado"] == "sin_datos" for l in locs)


def test_encima_con_radar_atrasado_lo_dice():
    p = predecir(campo_con_eco(150, 100, 45), edad=10.0)
    assert p["texto"] == "Tormenta sobre Bahía Blanca en este momento"
    p = predecir(campo_con_eco(150, 100, 45), edad=58.0)
    assert p["texto"] == "Tormenta sobre Bahía Blanca según el radar de hace 58 min"

