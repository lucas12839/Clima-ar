"""Advertencia por calor con los umbrales del SMN para Bahía Blanca (02/12/2026)."""
import csv
import json
from datetime import date, datetime, timedelta, timezone

import calor
import facebook_climaar as fb
import verificador as v

ZONA = timezone(timedelta(hours=-3))


def _csv(tmp_path, dias):
    """dias: {fecha: (tmax, tmin)} -> partes horarios del aeropuerto (como historial_meteorologico.csv)."""
    p = tmp_path / "hist.csv"
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["timestamp_utc", "sazb_temperatura_c"])
        for fecha, (tmax, tmin) in sorted(dias.items()):
            d = date.fromisoformat(fecha)
            for h in range(24):
                hora = datetime(d.year, d.month, d.day, h, tzinfo=ZONA)
                # mínima a las 6, máxima a las 16, el resto en el medio
                t = tmin if h == 6 else tmax if h == 16 else (tmin + tmax) / 2
                w.writerow([hora.astimezone(timezone.utc).isoformat(), t])
    return p


def _pron(desde, valores):
    d0 = date.fromisoformat(desde)
    return [{"fecha": (d0 + timedelta(days=i)).isoformat(), "tmax": a, "tmin": b} for i, (a, b) in enumerate(valores)]


def test_caso_real_27_al_29_11_calor_en_maximas_no_ola(tmp_path):
    # Aeropuerto: 37/17, 37/16, 38/18 -> máximas sobre 34,2 pero mínimas bajo 19.
    p = _csv(tmp_path, {"2026-11-26": (30, 6), "2026-11-27": (37, 17), "2026-11-28": (37, 16),
                        "2026-11-29": (38, 18), "2026-11-30": (30, 20)})
    med = calor.dias_medidos(calor.leer_medido(p), date(2026, 12, 1))
    r = calor.evaluar(med, [], date(2026, 11, 29))
    assert r["estado"] == "calor_en_maximas" and r["dias_pronosticados"] == []
    # El 30 ya no hace calor: la racha terminó y no se sigue mostrando.
    assert calor.evaluar(med, _pron("2026-11-30", [(30, 20), (26, 17)]), date(2026, 11, 30))["estado"] == "sin_calor"


def test_con_pronostico_es_posible_y_con_minimas_es_ola(tmp_path):
    p = _csv(tmp_path, {"2026-12-09": (36, 21)})
    med = calor.dias_medidos(calor.leer_medido(p), date(2026, 12, 10))
    r = calor.evaluar(med, _pron("2026-12-10", [(36, 22), (37, 23), (30, 18)]), date(2026, 12, 10))
    assert r["estado"] == "posible_ola_de_calor"
    assert r["dias_pronosticados"] == ["2026-12-10", "2026-12-11"]
    t = calor.texto(r)
    assert "Posible ola de calor" in t and "34.2 °C de máxima" in t and "19 °C de mínima" in t
    assert "pronosticados" in t
    # Un solo día caluroso no es advertencia.
    assert calor.evaluar({}, _pron("2026-12-10", [(38, 22), (30, 18), (29, 17)]), date(2026, 12, 10))["estado"] == "sin_calor"


def test_dia_sin_datos_suficientes_no_cuenta(tmp_path):
    p = tmp_path / "h.csv"
    p.write_text("timestamp_utc,sazb_temperatura_c\n2026-12-09T18:00:00+00:00,38\n", encoding="utf-8")
    med = calor.dias_medidos(calor.leer_medido(p), date(2026, 12, 10))
    assert med[date(2026, 12, 9)]["tmax"] is None    # 1 hora sola: sin dato


def test_pronostico_se_pide_una_vez_por_hora_y_si_falla_se_sigue(tmp_path):
    p = _csv(tmp_path, {"2026-12-09": (25, 12)})
    pedidos = []
    ahora = datetime(2026, 12, 10, 15, tzinfo=timezone.utc)

    def pedir():
        pedidos.append(1)
        return _pron("2026-12-10", [(26, 14), (27, 15), (28, 16), (29, 17)])
    s1 = calor.calcular(ahora, None, pedir, p)
    s2 = calor.calcular(ahora + timedelta(minutes=20), s1, pedir, p)
    assert len(pedidos) == 1 and s2["pronostico"]["dias"] == s1["pronostico"]["dias"]

    def falla():
        raise OSError("sin red")
    s3 = calor.calcular(ahora + timedelta(minutes=90), s2, falla, p)
    assert s3["pronostico"]["motivo"].startswith("pronóstico no disponible") and s3["pronostico"]["dias"]
    assert s3["estado"] == "sin_calor" and json.dumps(s3)


def test_verificador_registra_y_controla_con_el_aeropuerto(tmp_path, monkeypatch):
    ahora = datetime(2026, 12, 10, 15, tzinfo=timezone.utc)
    cal = {"generado_utc": ahora.isoformat(), "estado": "posible_ola_de_calor",
           "dias": [{"fecha": "2026-12-09"}], "dias_pronosticados": ["2026-12-10", "2026-12-11"]}
    d = v.dichos(ahora, {}, {}, {}, {}, cal)
    assert len(d) == 1 and d[0]["h"] == "calor" and d[0]["clave"] == "2026-12-09"
    assert d[0]["hasta"].startswith("2026-12-12T00:30")      # 11/12 a las 21:30 de Argentina
    estado = {}
    v.registrar(estado, d, ahora, None)
    # Un corte del ciclo de 2 h no parte la advertencia en dos.
    v.registrar(estado, [], ahora + timedelta(hours=2), None)
    v.registrar(estado, v.dichos(ahora + timedelta(hours=2), {}, {}, {}, {}, {**cal, "generado_utc": (ahora + timedelta(hours=2)).isoformat()}),
                ahora + timedelta(hours=2), None)
    assert len(estado["abiertos"]) == 1 and not estado.get("cerrados")
    p = _csv(tmp_path, {"2026-12-09": (36, 21), "2026-12-10": (35, 20), "2026-12-11": (33, 20)})
    ep = list(estado["abiertos"].values())[0]
    r = v.resolver_calor(ep, p)
    assert r["resultado"] == "no_cumplido" and [x["cumple"] for x in r["dias"]] == [True, False]
    p2 = _csv(tmp_path, {"2026-12-10": (35, 20), "2026-12-11": (36, 21)})
    assert v.resolver_calor(ep, p2)["resultado"] == "cumplido"
    assert v.resolver_calor({"dice": {"dias_pronosticados": ["2026-12-20"], "con_minima": True}}, p2)["resultado"] == "sin_datos"


def test_lo_medido_no_se_registra_como_pronostico():
    ahora = datetime(2026, 11, 29, 20, tzinfo=timezone.utc)
    cal = {"generado_utc": ahora.isoformat(), "estado": "calor_en_maximas", "dias_pronosticados": []}
    assert v.dichos(ahora, {}, {}, {}, {}, cal) == []


def test_facebook_nombres_como_la_pagina_y_calor():
    assert fb._que(2, "tormenta", "aislada") == "Tormenta aislada en la zona"
    assert fb._que(2, "tormenta", "dispersas") == "Tormentas dispersas en la zona"
    assert fb._que(2, "tormenta") == "Tormentas en la zona"
    assert fb._que(3, "tormenta", "aislada") == "Tormenta fuerte en la zona"
    assert fb._que(4, "tormenta") == "Posible tormenta severa en la zona"
    r = {"calor": {"texto": "Posible ola de calor: máximas de 36 a 37 °C", "medicion": {"estado": "sin medir"}}}
    assert fb._calor(r)[0].startswith("🌡️ ADVERTENCIA · Posible ola de calor") and "sin medir" in fb._calor(r)[0]
    assert fb._calor({}) == []


def test_pagina_muestra_solo_calor_fresco(monkeypatch):
    import app
    ahora = datetime.now(timezone.utc)
    datos = {"generado_utc": ahora.isoformat(), "estado": "posible_ola_de_calor", "nombre": "Posible ola de calor",
             "texto": "Posible ola de calor: ...", "dias": []}
    monkeypatch.setattr(app, "read_json", lambda p: datos)
    monkeypatch.setattr(app, "_aciertos_por_herramienta", lambda: {"calor": {"estado": "sin medir", "casos": 2}})
    r = app._calor()
    assert r["texto"] and r["medicion"]["estado"] == "sin medir" and "bahia_blanca" in r["localidades"]
    datos["estado"] = "ola_de_calor"
    assert app._calor()["medicion"] is None              # medido: no lleva acierto
    datos["generado_utc"] = (ahora - timedelta(hours=4)).isoformat()
    assert app._calor() is None                           # viejo: no se muestra
    datos.update(generado_utc=ahora.isoformat(), estado="sin_calor")
    assert app._calor() is None


def test_rayos_severa_se_controla_con_rayos_que_siguen_y_guarda_que_vino_despues():
    from datetime import datetime, timedelta, timezone
    t0 = datetime(2026, 12, 5, 18, tzinfo=timezone.utc)
    ep = {"h": "rayos_severa", "loc": "bahia_blanca", "desde": t0.isoformat(),
          "hasta": (t0 + timedelta(minutes=60)).isoformat(), "dice": {"grado": 4}}
    obs = [{"t": (t0 + timedelta(minutes=m)).isoformat(), "rayos_30": {"bahia_blanca": n},
            "est": {"bahia_blanca": {"raf": 40.0, "mm1h": 2.0}}} for m, n in ((5, 120), (20, 35), (40, 4))]
    r = v.resolver_estacion(ep, obs)
    assert r["resultado"] == "cumplido" and r["despues"] == "solo_rayos" and r["rayos_30km_10min_max"] == 35
    obs[1]["est"]["bahia_blanca"]["raf"] = 75.0
    obs[1]["rayos_30"]["bahia_blanca"] = 3
    r = v.resolver_estacion(ep, obs)
    assert r["resultado"] == "no_cumplido" and r["despues"] == "rafaga"
    estado = {}
    v.acumular(estado, [{"h": "rayos_severa", "resultado": "cumplido", "despues": "solo_rayos", "hasta": t0.isoformat()},
                        {"h": "rayos_severa", "resultado": "cumplido", "despues": "rafaga", "hasta": t0.isoformat()}],
               [], t0)
    res = v.resumen(estado, t0)["herramientas"]["rayos_severa"]
    assert res["despues"] == {"solo_rayos": 1, "rafaga": 1} and res["casos"] == 2
