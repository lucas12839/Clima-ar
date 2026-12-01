"""Plan de trabajo 2, bloque 6: un solo aviso de llegada con su acierto medido en vivo."""
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

import motor_decision_climaar as md  # noqa: E402
import nowcast_capas as ncap  # noqa: E402

T0 = datetime(2026, 12, 1, 18, 0, tzinfo=timezone.utc)
BASE = "tormenta|probable|hasta_10km"


def test_clase_y_dbz_al_llegar():
    pron = {"10min": {"dbz": 30.0}, "20min": {"dbz": 41.0}, "30min": {"dbz": 36.0}, "60min": {"dbz": 20.0}}
    assert ncap.dbz_al_llegar(pron, 15) == 41.0
    assert ncap.dbz_al_llegar(pron, 25) == 36.0
    assert ncap.dbz_al_llegar(pron, None) is None
    assert ncap.clase_tormenta(41.0) == "fuerte"
    assert ncap.clase_tormenta(36.0) == "moderada"
    assert ncap.clase_tormenta(28.0) == "debil"


def test_verificacion_cuenta_por_fuerza_y_error_de_hora():
    verif = {"llegadas_pendientes": [{
        "emitido_utc": ncap.iso(T0), "radar_utc": ncap.iso(T0 - timedelta(minutes=20)),
        "desde_utc": ncap.iso(T0), "hasta_utc": ncap.iso(T0 + timedelta(minutes=60)),
        "pronostico": {"bahia_blanca": {"tormenta": {"probable": {"hasta_10km": 20}},
                                        "lluvia": {"probable": {"hasta_10km": 10}}},
                       "punta_alta": {"tormenta": {"probable": {"hasta_10km": 30}},
                                      "lluvia": {"probable": {"hasta_10km": None}}}},
        "clase": {"bahia_blanca": "fuerte", "punta_alta": "debil"}}]}
    for n in range(0, 80, 10):
        dbz = 45.0 if 30 <= n <= 40 else 0.0
        ncap.verificar_llegadas(verif, T0 + timedelta(minutes=n),
                                {"hasta_10km": {"bahia_blanca": dbz, "punta_alta": 0.0}})
    acc = verif["llegadas_acumulado"]
    assert acc[BASE] == [1, 1, 0, 0]
    assert acc[BASE + "|fuerte"] == [1, 0, 0, 0]       # Bahía: llegó
    assert acc[BASE + "|debil"] == [0, 1, 0, 0]        # Punta Alta: falsa alarma
    # Bahía: avisada para los 20 min, llegó a los 30.
    assert verif["llegadas_error_min"]["tormenta"] == [10.0]
    assert ncap.resumen_hora_llegadas(verif)["tormenta"]["error_mediano_min"] == 10.0


def _acierto(avisos_clase):
    return {BASE: {"avisos": 579, "falsas_alarmas_pct": 37.5},
            BASE + "|fuerte": {"avisos": avisos_clase, "falsas_alarmas_pct": 20.0},
            "lluvia|probable|hasta_10km": {"avisos": 1102, "falsas_alarmas_pct": 29.3}}


def test_aviso_usa_el_acierto_de_su_fuerza_solo_con_casos_suficientes():
    a = md.aviso_llegada("tormenta", 25.0, 44.0, _acierto(10), {})
    assert a["clase"] == "fuerte" and a["acierto"]["medido_con"] == "todas"
    assert a["acierto"]["de_cada_10"] == 6 and a["acierto"]["avisos"] == 579
    assert a["margen_min"] is None                     # error de hora todavía sin casos
    a = md.aviso_llegada("tormenta", 25.0, 44.0, _acierto(40), {"tormenta": {"casos": 40, "margen_80_min": 15.0}})
    assert a["acierto"]["medido_con"] == "fuerte" and a["acierto"]["de_cada_10"] == 8
    assert a["margen_min"] == 15.0
    l = md.aviso_llegada("lluvia", 10.0, None, _acierto(0), {})
    assert l["clase"] is None and l["acierto"]["de_cada_10"] == 7


def test_aviso_en_llegadas_5b(monkeypatch):
    monkeypatch.setattr(md, "rayos_en_camino", lambda *a, **k: 3)   # tormenta con rayos en camino
    capas = {"disponible": True, "radar_timestamp": "2026-12-01T18:00:00+00:00",
             "llegada_proxima_hora": {"usado": True},
             "validacion_automatica": {"llegadas_proxima_hora": _acierto(0)},
             "localidades": {
                 "bahia_blanca": {"llegada_proxima_hora": {"tormenta": {"probable": {"hasta_10km": 20}},
                                                           "lluvia": {"probable": {"hasta_10km": 10}}},
                                  "pronostico_desde_ahora": {"20min": {"dbz": 42.0}, "30min": {"dbz": 30.0}}},
                 "punta_alta": {"llegada_proxima_hora": {"tormenta": {"probable": {"hasta_10km": None}},
                                                         "lluvia": {"probable": {"hasta_10km": 30}}}},
                 "medanos": {"llegada_proxima_hora": {"tormenta": {"probable": {"hasta_10km": None}},
                                                      "lluvia": {"probable": {"hasta_10km": None}}}}}}
    o = md.llegadas_5b({"radar_timestamp": "2026-12-01T18:00:00+00:00", "localidades": {}}, capas)
    loc = o["localidades"]
    assert loc["bahia_blanca"]["llegada"]["aviso"]["tipo"] == "tormenta"
    assert loc["bahia_blanca"]["llegada"]["aviso"]["clase"] == "fuerte"
    assert loc["punta_alta"]["llegada"]["aviso"]["tipo"] == "lluvia"
    assert loc["medanos"]["llegada"]["aviso"] is None
    # Sin rayos en camino el eco fuerte es lluvia (regla del 30/11/2026), con la llegada más cercana.
    monkeypatch.setattr(md, "rayos_en_camino", lambda *a, **k: 0)
    av = md.llegadas_5b({"radar_timestamp": "2026-12-01T18:00:00+00:00", "localidades": {}}, capas)
    av = av["localidades"]["bahia_blanca"]["llegada"]
    assert av["aviso"]["tipo"] == "lluvia" and av["aviso"]["minutos_desde_ahora"] == 10
    assert av["eta_desde_ahora_min"] is None
