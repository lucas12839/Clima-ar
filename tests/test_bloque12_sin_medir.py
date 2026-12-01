"""Plan 2, bloque 12: las herramientas sin medir pasan por el verificador y lo dicen."""
import ambiente_severo as amb
import app

CASO_1_12 = {  # 1/12/2026 15:30: decía "favorable a tormentas severas" sin nada en el radar
    "cape": 1580.0, "wind_speed_850hPa": 30.0, "wind_direction_850hPa": 300.0,
    "wind_speed_500hPa": 70.0, "wind_direction_500hPa": 290.0,
    "temperature_850hPa": 18.0, "temperature_500hPa": -9.2,
    "relative_humidity_700hPa": 19.0, "relative_humidity_500hPa": 30.0,
}


def test_energia_y_aire_seco_solos_no_son_severas():
    ev = amb.evaluar(CASO_1_12)
    assert ev["nivel"] == "favorable_tormentas"
    assert ev["favorable_rafagas_descendentes"] and not ev["favorable_severas"]


def test_ambiente_severo_con_cizalladura_sigue():
    ev = amb.evaluar(dict(CASO_1_12, wind_speed_500hPa=110.0))
    assert ev["nivel"] == "favorable_severas"


def test_modelo_solo_no_es_favorable_en_la_pagina():
    ev = amb.confirmar(amb.evaluar(CASO_1_12), rayos_10min=0, nucleo_max_dbz=None, formacion_grado_max=0)
    assert not ev["confirmado"] and "nada se está formando" in ev["etiqueta_pagina"]
    ev = amb.confirmar(amb.evaluar(CASO_1_12), rayos_10min=12)
    assert ev["confirmado"] and ev["etiqueta_pagina"] == "Ambiente favorable a tormentas"


def test_poco_favorable_no_cambia():
    ev = amb.confirmar({"nivel": "poco_favorable", "etiqueta": "Ambiente poco favorable a tormentas"}, rayos_10min=5)
    assert not ev["confirmado"] and ev["etiqueta_pagina"] == "Ambiente poco favorable a tormentas"


def test_nivel_sin_estacion_dice_sin_medir():
    f = app._con_medicion("viento", {"grado": 2, "fuente": "modelo"}, {})
    assert f["medicion"]["estado"] == "sin medir"
    f = app._con_medicion("viento", {"grado": 2, "fuente": "estaciones"}, {})
    assert "medicion" not in f
    f = app._con_medicion("granizo", {"grado": 1, "fuente": "radar"},
                          {"granizo": {"estado": "sin forma de medir"}})
    assert f["medicion"]["estado"] == "sin forma de medir"
    f = app._con_medicion("electrica", {"grado": 4, "fuente": "goes19"},
                          {"rayos_severa": {"estado": "posible", "casos": 40, "de_cada_10": 5}})
    assert f["medicion"] == {"estado": "posible", "casos": 40, "de_cada_10": 5}


def test_aviso_usa_el_verificador_con_30_casos():
    av = {"tipo": "tormenta", "acierto": {"avisos": 579, "de_cada_10": 6, "medido_con": "todas"}}
    # Sin 30 casos del verificador queda el conteo del 5b, marcado como provisorio.
    prov = app._aviso_con_acierto(av, {"llegada_tormenta": {"estado": "sin medir", "casos": 3}})
    assert prov["acierto"]["de_cada_10"] == 6 and prov["acierto"]["medido_con"] == "seguimiento_5b"
    assert av["acierto"]["medido_con"] == "todas"     # el original no se toca
    nuevo = app._aviso_con_acierto(av, {"llegada_tormenta": {"estado": "medido", "casos": 35, "acierto_pct": 71.4,
                                                              "de_cada_10": 7, "anticipacion_mediana_min": 18.0}})
    assert nuevo["acierto"]["medido_con"] == "verificador" and nuevo["acierto"]["avisos"] == 35
