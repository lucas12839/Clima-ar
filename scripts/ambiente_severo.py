#!/usr/bin/env python3
"""Potencial del ambiente para tormentas severas (modelo europeo ECMWF).

No dice que haya tormenta: dice qué puede dar una tormenta si se forma o si
llega. Se calcula con el viento y la temperatura en altura:

- cizalladura 850-500 hPa (cambio del viento entre ~1,5 y ~5,5 km): con
  mucha cizalladura las tormentas se organizan (líneas, supercélulas) y duran;
- gradiente térmico 850-500 hPa: cuánto se enfría el aire con la altura;
- aire seco en niveles medios (700/500 hPa): cuando la lluvia cae en aire
  seco lo enfría y genera ráfagas descendentes fuertes, aunque llueva poco;
- CAPE: energía disponible para la tormenta.

Comprobado con el ambiente de los temporales (data/eventos_severos):
16/12/2023 (viento destructivo) CAPE 750-1100 J/kg y cizalladura 62-67 km/h
-> favorable a tormentas severas; 7/3/2025 (inundación) CAPE < 650 J/kg ->
no favorable a viento/granizo (fue lluvia persistente).
"""
from __future__ import annotations

import math
from typing import Any

CAPE_MODERADO = 500.0
CAPE_ALTO = 1000.0
CAPE_MUY_ALTO = 2000.0
CIZALLADURA_ORGANIZADA_KMH = 55.0    # ~15 m/s
CIZALLADURA_FUERTE_KMH = 75.0        # ~20 m/s
GRADIENTE_PRONUNCIADO = 6.5          # °C/km
HUMEDAD_SECA_MEDIA = 45.0            # % en 700 o 500 hPa
ESPESOR_850_500_KM = 4.0             # aproximado para el gradiente


def numero(valor: Any) -> float | None:
    try:
        v = float(valor)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def componentes(velocidad: float, direccion_desde: float) -> tuple[float, float]:
    r = math.radians(direccion_desde)
    return -velocidad * math.sin(r), -velocidad * math.cos(r)


def cizalladura_kmh(amb: dict[str, Any]) -> float | None:
    v8, d8 = numero(amb.get("wind_speed_850hPa")), numero(amb.get("wind_direction_850hPa"))
    v5, d5 = numero(amb.get("wind_speed_500hPa")), numero(amb.get("wind_direction_500hPa"))
    if None in (v8, d8, v5, d5):
        return None
    u8, w8 = componentes(v8, d8)
    u5, w5 = componentes(v5, d5)
    return math.hypot(u5 - u8, w5 - w8)


def evaluar(amb: dict[str, Any] | None) -> dict[str, Any]:
    amb = amb or {}
    cape = numero(amb.get("cape"))
    shear = cizalladura_kmh(amb)
    t8, t5 = numero(amb.get("temperature_850hPa")), numero(amb.get("temperature_500hPa"))
    gradiente = (t8 - t5) / ESPESOR_850_500_KM if t8 is not None and t5 is not None else None
    hum = [h for h in (numero(amb.get("relative_humidity_700hPa")), numero(amb.get("relative_humidity_500hPa")))
           if h is not None]
    seco = min(hum) if hum else None

    razones = []
    severo = False
    rafagas = False
    if cape is not None and shear is not None:
        if cape >= CAPE_ALTO and shear >= CIZALLADURA_ORGANIZADA_KMH:
            severo = True
            razones.append(f"energía alta (CAPE {cape:.0f} J/kg) y cizalladura {shear:.0f} km/h: "
                           "las tormentas pueden organizarse y ser severas")
        elif cape >= CAPE_MODERADO and shear >= CIZALLADURA_FUERTE_KMH:
            severo = True
            razones.append(f"cizalladura muy fuerte ({shear:.0f} km/h) con CAPE {cape:.0f} J/kg: "
                           "líneas de tormenta con viento")
    elif cape is not None and cape >= CAPE_MUY_ALTO:
        severo = True
        razones.append(f"energía muy alta (CAPE {cape:.0f} J/kg)")
    if (cape is not None and cape >= CAPE_MODERADO and seco is not None and seco <= HUMEDAD_SECA_MEDIA
            and (gradiente is None or gradiente >= GRADIENTE_PRONUNCIADO)):
        rafagas = True
        razones.append(f"aire seco en altura ({seco:.0f} % de humedad): favorece ráfagas descendentes")
    # Plan 2, bloque 12 (01/12/2026): energía y aire seco solos no son "tormentas severas".
    # El aire seco favorece ráfagas SI se forma una tormenta; sin cizalladura las tormentas no
    # se organizan. Caso 1/12: CAPE 1580, 19 % de humedad y 44 km/h de cizalladura decía
    # "favorable a tormentas severas" sin nada en el radar. Queda "favorable a tormentas" y
    # la marca de ráfagas sigue (la usa el índice de viento con una tormenta de 45 dBZ).
    if severo:
        nivel = "favorable_severas"
        etiqueta = "Ambiente favorable a tormentas severas"
    elif cape is not None and cape >= CAPE_MODERADO:
        nivel = "favorable_tormentas"
        etiqueta = "Ambiente favorable a tormentas"
    elif cape is None and shear is None:
        nivel = "sin_datos"
        etiqueta = "Sin datos del ambiente"
    else:
        nivel = "poco_favorable"
        etiqueta = "Ambiente poco favorable a tormentas"
    return {
        "nivel": nivel,
        "etiqueta": etiqueta,
        "favorable_severas": severo,
        "favorable_rafagas_descendentes": rafagas,
        "cape": cape,
        "cizalladura_850_500_kmh": round(shear, 1) if shear is not None else None,
        "gradiente_850_500_c_km": round(gradiente, 2) if gradiente is not None else None,
        "humedad_media_minima_pct": seco,
        "razones": razones,
    }


# Algo que el radar o el satélite ven: recién ahí el ambiente del modelo pesa (regla 3 del plan 2).
ECO_TORMENTA_DBZ = 26.19   # corte de tormenta de la detección (escala corregida)


def resumen_corregido(corr: dict[str, Any] | None) -> dict[str, Any] | None:
    """Lo que la página necesita del ambiente corregido (ambiente_corregido.corregir), con la
    hora y la fuente de cada dato (regla 4 del plan 2)."""
    if not isinstance(corr, dict) or corr.get("estado") == "sin_modelo":
        return None
    est = corr.get("estaciones") or {}
    sat = corr.get("satelite") or {}
    mod = corr.get("modelo") or {}
    return {
        "indice_elevacion_c": corr.get("ie"),
        "indice_elevacion_modelo_c": mod.get("ie"),
        "indice_elevacion_satelite_c": sat.get("ie"),
        "corregido_clave": corr.get("corregido"),
        "corregido": {"temperatura": "temperatura medida (humedad del modelo)",
                      "temperatura_y_humedad": "temperatura y humedad medidas"}.get(
                          corr.get("corregido"), "sin estación cerca (solo modelo)"),
        "estacion_temperatura": (est.get("temperatura") or {}).get("estacion"),
        "estacion_temperatura_utc": (est.get("temperatura") or {}).get("utc"),
        "estacion_humedad": (est.get("humedad") or {}).get("estacion"),
        "estacion_humedad_utc": (est.get("humedad") or {}).get("utc"),
        "modelo_hora_utc": mod.get("hora_utc"),
        "satelite_hora_utc": sat.get("hora_utc"),
        "control_satelite_clave": corr.get("control_satelite"),
        "control_satelite": {"coincide": "coincide", "no_es_seguro": "no coincide: no es seguro"}.get(
            corr.get("control_satelite"), "sin dato del satélite"),
    }


def confirmar(amb: dict[str, Any] | None, *, rayos_10min: int | None = None,
              nucleo_max_dbz: float | None = None, formacion_grado_max: int | None = None,
              corregido: dict[str, Any] | None = None) -> dict[str, Any]:
    """Plan 2, bloque 12, regla "más de una fuente": el ambiente del modelo dice qué puede dar
    una tormenta, no que haya una. Se informa como favorable solo si además el satélite o el
    radar ven algo: rayos en los 240 km, un eco de tormenta o una nube creciendo (aviso de
    formación). Si no, la página dice que hay energía según el modelo pero nada se forma."""
    amb = dict(amb or {})
    vistos = []
    if rayos_10min:
        vistos.append(f"{rayos_10min} rayos en 10 min (satélite)")
    if nucleo_max_dbz is not None and nucleo_max_dbz >= ECO_TORMENTA_DBZ:
        vistos.append(f"eco de {nucleo_max_dbz:.0f} dBZ en el radar")
    if formacion_grado_max:
        vistos.append("nubes creciendo (satélite)")
    favorable = amb.get("nivel") in ("favorable_tormentas", "favorable_severas")
    amb["confirmado_por"] = vistos
    amb["confirmado"] = bool(favorable and vistos)
    if favorable and not vistos:
        amb["etiqueta_pagina"] = "Hay energía para tormentas según el modelo, pero nada se está formando"
    else:
        amb["etiqueta_pagina"] = amb.get("etiqueta")
    # Plan 2, bloque 8 (02/12/2026): el perfil del modelo con la superficie medida por la
    # estación (índice de elevación) y el control con el satélite. Si el satélite mide otro
    # ambiente (uno inestable y el otro estable, o 4 °C de diferencia), o si con lo medido en
    # superficie el aire queda estable (índice >= +2) cuando el modelo dice favorable, las
    # fuentes se contradicen: no se informa como cierto (regla 4).
    res = resumen_corregido(corregido)
    amb["ambiente_corregido"] = res
    dudas = []
    if res:
        if res.get("control_satelite_clave") == "no_es_seguro":
            dudas.append("el satélite mide otro ambiente")
        ie = res.get("indice_elevacion_c")
        if (favorable and ie is not None and ie >= 2.0
                and res.get("corregido_clave") in ("temperatura", "temperatura_y_humedad")):
            dudas.append("con lo que miden las estaciones el aire está estable")
    amb["no_es_seguro"] = dudas
    if dudas and amb.get("etiqueta_pagina"):
        amb["etiqueta_pagina"] = f"{amb['etiqueta_pagina']} (no es seguro: {' y '.join(dudas)})"
    return amb
