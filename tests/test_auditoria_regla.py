"""Auditoría de la regla fundamental (01/12/2026): lo que no estaba medido o se contradecía."""
import json
import os
from datetime import timedelta

os.environ.setdefault("CLIMAAR_REMOTE_DATA_ENABLED", "0")
import app  # noqa: E402
import verificador as vf  # noqa: E402
from test_verificador import T0, correr, entradas  # noqa: E402


def _final(tmp_path, monkeypatch, fen_loc):
    f = tmp_path / "final.json"
    f.write_text(json.dumps({"tipo_tiempo": {"localidades": {"sierra_de_la_ventana": {"fenomenos": fen_loc}}}}))
    monkeypatch.setattr(app, "DECISION_FILE", f)


def test_sin_pluviometro_la_llovizna_del_modelo_no_se_muestra_si_el_radar_no_ve_nada(tmp_path, monkeypatch):
    # Sierra de la Ventana 01/12 16:15: el modelo decía llovizna (código 55) y el radar nada.
    _final(tmp_path, monkeypatch, {"lluvia": {"grado": 0}, "electrica": {"grado": 0}})
    assert app._cielo_controlado(55, "sierra_de_la_ventana", None, False, radar_al_dia=True) is None
    # Sin radar al día no se puede contradecir al modelo: queda lo del modelo.
    assert app._cielo_controlado(55, "sierra_de_la_ventana", None, False, radar_al_dia=False) == 55
    # Con lluvia en el radar, sí se muestra lluvia.
    _final(tmp_path, monkeypatch, {"lluvia": {"grado": 2}, "electrica": {"grado": 0}})
    assert app._cielo_controlado(55, "sierra_de_la_ventana", None, False, radar_al_dia=True) == 55


def test_aviso_de_llegada_tarde_no_es_acierto():
    av = {"bahia_blanca": {"tipo": "tormenta", "minutos_desde_ahora": 10.0}}
    # La tormenta ya estaba en la imagen de radar del aviso (llegó antes de que se viera).
    ciclos = [{"aviso": av, "r10": {"bahia_blanca": 40.0}}] + [{}] * 8
    _, res, hechos, _ = correr(ciclos)
    lleg = [h for h in hechos if h["h"] == "llegada_tormenta"]
    assert [h["resultado"] for h in lleg] == ["tarde"]
    r = res["herramientas"]["llegada_tormenta"]
    assert r["casos"] == 1 and r["cumplidos"] == 0 and r["cumplidos_tarde"] == 1


def _con_sobre(e, minutos=15.0):
    e["final"]["tipo_tiempo"]["localidades"]["bahia_blanca"]["sobre_la_localidad"] = {
        "que": "tormenta eléctrica", "probabilidad": 0.8, "minutos": minutos}
    return e


def test_tormenta_sobre_la_localidad_se_registra_y_se_controla_con_rayos():
    estado, hechos = {}, []
    for i in range(8):
        ahora = T0 + timedelta(minutes=10 * i)
        e = entradas(ahora, rayos=3 if i == 2 else 0)   # rayos sobre Bahía 20 min después
        if i == 0:
            e = _con_sobre(e)
        estado, res, h, _ = vf.ciclo(ahora, e, estado)
        hechos += h
    sobre = [h for h in hechos if h["h"] == "sobre_localidad"]
    assert [h["resultado"] for h in sobre] == ["cumplido"]
    assert res["herramientas"]["sobre_localidad"]["estado"] == "sin medir"


def test_tormenta_sobre_la_localidad_sin_rayos_no_se_cumple():
    estado, hechos = {}, []
    for i in range(8):
        ahora = T0 + timedelta(minutes=10 * i)
        e = entradas(ahora)
        if i == 0:
            e = _con_sobre(e)
        estado, res, h, _ = vf.ciclo(ahora, e, estado)
        hechos += h
    assert [h["resultado"] for h in hechos if h["h"] == "sobre_localidad"] == ["no_cumplido"]


def test_frase_posible_tormenta_tambien_se_registra():
    e = entradas(T0)
    e["pred"] = {"generado_utc": vf.iso(T0), "localidades": {"bahia_blanca": {
        "estado": "tormenta_sin_confirmar", "llegada_utc": vf.iso(T0 + timedelta(minutes=40))}}}
    dichos = vf.dichos(T0, e["final"], e["pred"], e["form"], e["alarma"])
    assert any(d["h"] == "frase_posible_tormenta" for d in dichos)


def test_frase_muestra_el_acierto_del_verificador(tmp_path, monkeypatch):
    pred = tmp_path / "pred.json"
    pred.write_text(json.dumps({"generado_utc": vf.iso(vf.datetime.now(vf.timezone.utc)), "localidades": {
        "bahia_blanca": {"estado": "tormenta", "texto": "Tormenta llega en ~40 min", "confianza_pct": 70}}}))
    monkeypatch.setattr(app, "PREDICCION_LOCALIDAD_FILE", pred)
    monkeypatch.setattr(app, "_aciertos_por_herramienta", lambda: {"frase_tormenta": {"estado": "sin medir"}})
    assert app._prediccion_por_localidad()["bahia_blanca"]["confianza_pct"] is None
    monkeypatch.setattr(app, "_aciertos_por_herramienta",
                        lambda: {"frase_tormenta": {"estado": "posible", "acierto_pct": 41.0}})
    assert app._prediccion_por_localidad()["bahia_blanca"]["confianza_pct"] == 41.0


def test_tormenta_que_llega_necesita_rayos_en_camino():
    # 01/12/2026 18:03: "Tormenta llegando ahora a Bahía Blanca" sin un rayo en la región.
    import sys
    sys.path.insert(0, str(app.BASE_DIR / "scripts"))
    import motor_decision_climaar as md
    ahora = vf.datetime.now(vf.timezone.utc)
    t = ahora.timestamp() - 300
    rayos = {"actualizado_utc": vf.iso(ahora), "rayos": [[-38.4, -62.2, t, 1]]}   # a ~35 km de Bahía
    assert md.rayos_en_camino(rayos, -38.7176, -62.2654, 10.0, 0.0) == 0         # llega ya: alcance 20 km
    assert md.rayos_en_camino(rayos, -38.7176, -62.2654, 10.0, 30.0) == 1        # llega en 30 min: 50 km
    viejo = {"actualizado_utc": vf.iso(ahora - timedelta(minutes=45)), "rayos": rayos["rayos"]}
    assert md.rayos_en_camino(viejo, -38.7176, -62.2654, 10.0, 30.0) is None      # rayos sin dato al día


def test_viento_un_solo_dato_arriba_y_en_la_tarjeta():
    # 01/12/2026 19:12: arriba 15 km/h (modelo) y en la tarjeta 38 / 82 km/h (estaciones, de otra hora).
    item = {"tiempo_actual": {"viento_vel": 43.0, "rafagas": 69.0,
                              "fuentes": {"viento": "Bahía Blanca Centro (hace 11 min)",
                                          "rafagas": "Bahía Blanca Centro (hace 11 min)"}},
            "fenomenos": {"viento": {"fuente": "estaciones", "cuando": "ahora", "grado": 3, "categoria": "fuerte",
                                     "viento_kmh": 38, "rafaga_kmh": 82}}}
    app._viento_mismo_dato(item)
    v = item["fenomenos"]["viento"]
    assert (v["viento_kmh"], v["rafaga_kmh"], v["grado"]) == (43.0, 69.0, 2)
    # Sin lectura reciente: la tarjeta no muestra un número viejo.
    item["tiempo_actual"] = {"viento_vel": None, "fuentes": {}, "viento_sin_medicion": "sin medición reciente de las estaciones"}
    app._viento_mismo_dato(item)
    assert item["fenomenos"]["viento"]["rafaga_kmh"] is None


def test_bcp_vale_25_minutos():
    from scripts.estaciones import frescura
    ahora = vf.datetime.now(vf.timezone.utc)
    assert frescura.es_fresca(ahora - timedelta(minutes=17), "bcp", ahora)
    assert not frescura.es_fresca(ahora - timedelta(minutes=26), "bcp", ahora)


def test_viento_severo_de_una_sola_estacion_es_posible():
    import indices_fenomenos as fen
    sola = fen.viento_por_estaciones({"rafaga_max_kmh": 92.0, "viento_max_kmh": 42.0, "otras_con_viento_fuerte": 0})
    assert sola["grado"] == 4 and sola["confirmado"] is False and sola["categoria"] == "posible severo"
    dos = fen.viento_por_estaciones({"rafaga_max_kmh": 92.0, "viento_max_kmh": 42.0, "otras_con_viento_fuerte": 1})
    assert dos["confirmado"] is True and dos["categoria"] == "severo"
    # Fuerte (no severo) no necesita segunda fuente.
    assert fen.viento_por_estaciones({"rafaga_max_kmh": 75.0, "otras_con_viento_fuerte": 0})["confirmado"] is True


def test_viento_severo_de_una_estacion_lo_confirma_el_radar_o_los_rayos():
    import indices_fenomenos as fen
    sin = fen.evaluar(radar={"dbz_ciudad": 5.0}, superficie={"rafaga_max_kmh": 92.0, "viento_max_kmh": 42.0})
    assert sin["fenomenos"]["viento"]["categoria"] == "posible severo"
    con = fen.evaluar(radar={"dbz_ciudad": 36.0}, superficie={"rafaga_max_kmh": 92.0, "viento_max_kmh": 42.0})
    assert con["fenomenos"]["viento"]["categoria"] == "severo"
