#!/usr/bin/env python3
"""Ambiente para tormentas corregido con lo medido (plan 2, bloque 8, 02/12/2026).

Cómo lo hacen los servicios grandes (análisis de mesoescala del SPC de EE. UU.):
toman el perfil del modelo en altura y le cambian la parte de abajo por lo que
miden las estaciones, porque el aire que sube en una tormenta sale de la
superficie y es ahí donde el modelo más se equivoca (temperatura y humedad de
la tarde). Después controlan con el satélite.

Criterio (regla 1 del plan 2):

- Índice de elevación (IE): se levanta una burbuja de aire de superficie hasta
  500 hPa (seca hasta su nivel de condensación, fórmula de Bolton 1980; húmeda
  por encima, integración pseudoadiabática paso a paso) y se compara con la
  temperatura del aire de 500 hPa. Negativo = la burbuja queda más caliente que
  el aire de alrededor y sigue subiendo (inestable). Es el mismo índice que
  mide GOES-19 (producto DSI) y que trae el GFS, así se pueden comparar.
- Se usa el IE y no la energía (CAPE) porque el modelo que lee ClimaAR solo trae
  temperaturas hasta 500 hPa: una CAPE calculada con eso quedaría cortada a la
  mitad y sería un número inventado.
- Superficie MEDIDA: temperatura de la estación confiable más cercana (40 km o
  menos, con su edad calculada al usarla, scripts/estaciones/frescura.py) y, si
  esa zona tiene humedad medida, su punto de rocío. Si no hay humedad medida, el
  punto de rocío es el del modelo y se dice ("corregida solo la temperatura").
  Presión: la de la estación si la mide; si no, la de superficie del modelo.
- Altura: temperatura de 500 hPa del modelo europeo (ECMWF) en el punto y la
  hora más cercanos. Eso no lo mide nadie en la región (no hay radiosondeo).
- Control con el satélite (regla 3, más de una fuente): IE que mide GOES-19
  donde está despejado (data/ia/ambiente_satelite.json, hasta 3 h de edad). Si
  uno dice inestable (IE <= -2) y el otro estable (IE >= +2), o difieren en
  más de 4 °C, el ambiente queda "no es seguro".

Techo conocido (regla de Lucas, 02/12): humedad medida solo en Bahía Blanca y
Cerri (estación Noroeste y aeropuerto); en el resto de la región se corrige
solo la temperatura. Sin radiosondeo en altura. El satélite mide el ambiente
solo con cielo despejado (con nubes usa la última medición, hasta 3 h).

No cambia nada de lo que se ve por sí solo: lo usa aviso_formacion.py (cuando
la medición lo justifica) y se guarda en cada registro de formación para medir.
"""
from __future__ import annotations

import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "scripts"))

from estaciones import frescura  # noqa: E402

VERSION = "1.0"
RD = 287.04          # J/(kg K)
CP = 1005.7
LV = 2.501e6
EPS = 0.622
KAPPA = RD / CP

ESTACION_MAX_KM = 40.0
SATELITE_MAX_KM = 60.0
SATELITE_MAX_EDAD_MIN = 180.0
IE_INESTABLE = -2.0
IE_ESTABLE = 2.0
DIFERENCIA_MAX_C = 4.0
# Una estación con la presión muy lejos de lo esperable no se usa (error de lectura).
PRESION_MIN_HPA, PRESION_MAX_HPA = 850.0, 1050.0


def numero(v: Any) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def dist_km(la1: float, lo1: float, la2: float, lo2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(la1), math.radians(la2)
    dp, dl = p2 - p1, math.radians(lo2 - lo1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


# ----------------------------------------------------------------------
# Física de la burbuja
# ----------------------------------------------------------------------

def presion_vapor_hpa(t_c: float) -> float:
    return 6.112 * math.exp(17.67 * t_c / (t_c + 243.5))


def rocio_desde_humedad(t_c: float, hr: float) -> float | None:
    if hr is None or not (1.0 <= hr <= 100.0):
        return None
    e = presion_vapor_hpa(t_c) * hr / 100.0
    x = math.log(e / 6.112)
    return 243.5 * x / (17.67 - x)


def _rs(t_k: float, p_hpa: float) -> float:
    es = presion_vapor_hpa(t_k - 273.15)
    return EPS * es / max(p_hpa - es, 1e-3)


def nivel_condensacion(t_c: float, td_c: float, p_hpa: float) -> tuple[float, float]:
    """(presión hPa, temperatura K) del nivel de condensación por ascenso seco (Bolton 1980)."""
    td_c = min(td_c, t_c)
    t, td = t_c + 273.15, td_c + 273.15
    t_l = 1.0 / (1.0 / (td - 56.0) + math.log(t / td) / 800.0) + 56.0
    theta = t * (1000.0 / p_hpa) ** KAPPA
    return 1000.0 * (t_l / theta) ** (1.0 / KAPPA), t_l


def temperatura_burbuja(t_c: float, td_c: float, p_hpa: float, p_final: float = 500.0) -> float | None:
    """Temperatura (°C) de la burbuja de superficie al llegar a p_final."""
    if None in (t_c, td_c, p_hpa) or p_hpa <= p_final:
        return None
    p_l, t_l = nivel_condensacion(t_c, td_c, p_hpa)
    if p_l <= p_final:   # condensa más arriba de 500 hPa: todo el ascenso es seco
        return (t_c + 273.15) * (p_final / p_hpa) ** KAPPA - 273.15
    t, p = t_l, p_l
    paso = 2.0
    while p > p_final:
        dp = -min(paso, p - p_final)
        # pseudoadiabática: dT/dp = (Rd T + Lv rs) / (p (cp + Lv² rs eps / (Rd T²)))
        def deriv(tk: float, ph: float) -> float:
            rs = _rs(tk, ph)
            return (RD * tk + LV * rs) / (ph * (CP + LV * LV * rs * EPS / (RD * tk * tk)))
        k1 = deriv(t, p)
        k2 = deriv(t + k1 * dp / 2, p + dp / 2)
        k3 = deriv(t + k2 * dp / 2, p + dp / 2)
        k4 = deriv(t + k3 * dp, p + dp)
        t += dp * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
        p += dp
    return t - 273.15


def indice_elevacion(t_c: float | None, td_c: float | None, p_hpa: float | None, t500_c: float | None) -> float | None:
    if None in (t_c, td_c, p_hpa, t500_c):
        return None
    tp = temperatura_burbuja(t_c, td_c, p_hpa)
    return None if tp is None else round(t500_c - tp, 1)


# ----------------------------------------------------------------------
# Perfil completo (02/12/2026): energía (CAPE), inhibición (CIN), hasta dónde
# sube la burbuja (nivel de equilibrio) y viento de 0 a 6 km
# ----------------------------------------------------------------------

NIVELES_HPA = (1000, 925, 850, 700, 600, 500, 400, 300, 250, 200)


def _mezcla(td_c: float, p_hpa: float) -> float:
    e = presion_vapor_hpa(td_c)
    return EPS * e / max(p_hpa - e, 1e-3)


def perfil_de_registro(r: dict) -> list[tuple[float, float, float | None, float | None]]:
    """[(p hPa, T °C, humedad %, altura m)] de los niveles que trae el registro del modelo."""
    salida = []
    for p in NIVELES_HPA:
        t = numero(r.get(f"temperature_{p}hPa"))
        if t is None:
            continue
        salida.append((float(p), t, numero(r.get(f"relative_humidity_{p}hPa")),
                       numero(r.get(f"geopotential_height_{p}hPa"))))
    return salida


def _interp_lnp(p: float, perfil: list, k: int) -> float | None:
    """Valor k del perfil (ordenado de abajo hacia arriba) interpolado en ln p."""
    for (p1, *a), (p2, *b) in zip(perfil, perfil[1:]):
        if p1 >= p >= p2:
            v1, v2 = a[k - 1], b[k - 1]
            if v1 is None or v2 is None:
                return v1 if v2 is None else v2
            f = (math.log(p1) - math.log(p)) / (math.log(p1) - math.log(p2))
            return v1 + f * (v2 - v1)
    return None


def burbuja_completa(t_c: float, td_c: float, p_hpa: float, perfil: list,
                     z_sup_m: float | None = None) -> dict[str, Any] | None:
    """CAPE, CIN y nivel de equilibrio de la burbuja de superficie (con temperatura virtual).

    perfil: [(p, T, humedad, altura)] del modelo; se usan los niveles por encima de la
    superficie. Necesita llegar por lo menos a 300 hPa: con menos, la energía quedaría
    cortada (es lo que pasaba con el perfil hasta 500 hPa)."""
    if None in (t_c, td_c, p_hpa):
        return None
    td_c = min(td_c, t_c)
    arriba = [x for x in perfil if x[0] < p_hpa - 5]
    if not arriba or min(x[0] for x in arriba) > 300:
        return None
    hr_sup = 100.0 * presion_vapor_hpa(td_c) / presion_vapor_hpa(t_c)
    col = [(p_hpa, t_c, hr_sup, z_sup_m)] + sorted(arriba, key=lambda x: -x[0])
    p_tope = col[-1][0]
    r_sup = _mezcla(td_c, p_hpa)
    p_l, t_l = nivel_condensacion(t_c, td_c, p_hpa)
    t = t_c + 273.15
    p = p_hpa
    paso = 5.0
    cape = cin = 0.0
    p_lfc = p_el = None
    flot_prev = None

    def deriv(tk: float, ph: float) -> float:
        rs = _rs(tk, ph)
        return (RD * tk + LV * rs) / (ph * (CP + LV * LV * rs * EPS / (RD * tk * tk)))

    while p - paso >= p_tope:
        p2 = p - paso
        if p2 >= p_l:            # seco
            t2 = (t_c + 273.15) * (p2 / p_hpa) ** KAPPA
            r_p = r_sup
        else:
            t0, pp = (t_l, p_l) if p > p_l else (t, p)
            dp = p2 - pp
            k1 = deriv(t0, pp)
            k2 = deriv(t0 + k1 * dp / 2, pp + dp / 2)
            k3 = deriv(t0 + k2 * dp / 2, pp + dp / 2)
            k4 = deriv(t0 + k3 * dp, pp + dp)
            t2 = t0 + dp * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
            r_p = _rs(t2, p2)
        te = _interp_lnp(p2, col, 1)
        he = _interp_lnp(p2, col, 2)
        if te is None:
            break
        r_e = (he / 100.0) * _rs(te + 273.15, p2) if he is not None else 0.0
        tvp = t2 * (1 + 0.61 * r_p)
        tve = (te + 273.15) * (1 + 0.61 * r_e)
        flot = (tvp - tve)
        dlnp = math.log(p) - math.log(p2)
        if flot > 0:
            if p_lfc is None:
                p_lfc = p2
            cape += RD * flot * dlnp
            p_el = p2
        elif p_lfc is None:
            cin += RD * flot * dlnp
        flot_prev = flot
        t, p = t2, p2
    z_el = _interp_lnp(p_el, col, 3) if p_el is not None else None
    if p_el is not None and p_el <= p_tope + paso and flot_prev is not None and flot_prev > 0:
        z_el = None      # la burbuja sigue subiendo por encima del último nivel: techo desconocido
    return {"cape": round(cape), "cin": round(cin), "p_lfc_hpa": p_lfc, "p_el_hpa": p_el,
            "z_el_km": round(z_el / 1000.0, 1) if z_el is not None else None}


def viento_uv(vel: float | None, dir_grados: float | None) -> tuple[float, float] | None:
    if vel is None or dir_grados is None:
        return None
    a = math.radians(dir_grados)
    return -vel * math.sin(a), -vel * math.cos(a)


def cizalladura_0_6(r: dict) -> float | None:
    """Diferencia de viento (km/h) entre 10 m y 6 km sobre el suelo (interpolado por altura)."""
    sup = viento_uv(numero(r.get("wind_speed_10m")), numero(r.get("wind_direction_10m")))
    if sup is None:
        return None
    niveles = []
    for p in NIVELES_HPA:
        z = numero(r.get(f"geopotential_height_{p}hPa"))
        uv = viento_uv(numero(r.get(f"wind_speed_{p}hPa")), numero(r.get(f"wind_direction_{p}hPa")))
        if z is not None and uv is not None:
            niveles.append((z, uv))
    z_sup = numero(r.get("elevacion_m")) or 0.0
    meta = z_sup + 6000.0
    niveles.sort()
    for (z1, a), (z2, b) in zip(niveles, niveles[1:]):
        if z1 <= meta <= z2:
            f = (meta - z1) / (z2 - z1)
            u, v = a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])
            return round(math.hypot(u - sup[0], v - sup[1]))
    return None


# ----------------------------------------------------------------------
# Fuentes
# ----------------------------------------------------------------------

def registro_modelo(meteo_futuro: dict | None, lat: float, lon: float, hora: datetime) -> dict | None:
    """Registro del ECMWF más cercano (punto y hora, hasta 1,5 h)."""
    mejor = None
    for punto in (meteo_futuro or {}).get("puntos") or []:
        plat, plon = numero(punto.get("latitud")), numero(punto.get("longitud"))
        if plat is None or plon is None:
            continue
        d = dist_km(lat, lon, plat, plon)
        for r in punto.get("datos") or []:
            t = frescura.parse_utc(str(r.get("tiempo_utc") or "") + ("" if "+" in str(r.get("tiempo_utc") or "") else "+00:00"))
            if t is None:
                continue
            h = abs((t - hora).total_seconds()) / 3600.0
            if h > 1.5:
                continue
            clave = (round(d / 10.0), h)
            if mejor is None or clave < mejor[0]:
                mejor = (clave, r, punto.get("punto"), d)
    if mejor is None:
        return None
    return {"registro": mejor[1], "punto": mejor[2], "distancia_km": round(mejor[3], 1)}


def estacion_cercana(estaciones: list[dict] | None, lat: float, lon: float, ahora: datetime,
                     campo: str) -> dict | None:
    """Estación confiable más cercana (40 km) con el campo medido y fresco al usarlo."""
    mejor = None
    for e in estaciones or []:
        v = numero(e.get(campo))
        la, lo = numero(e.get("lat")), numero(e.get("lon"))
        if v is None or la is None or lo is None:
            continue
        if e.get("calidad") not in (None, "confiable"):
            continue
        if ((e.get("descartes") or {}).get(campo)) or (e.get("validacion") or {}).get(campo) == "descartada":
            continue
        if not frescura.es_fresca(e.get("utc"), e.get("red"), ahora):
            continue
        d = dist_km(lat, lon, la, lo)
        if d > ESTACION_MAX_KM:
            continue
        if mejor is None or d < mejor["km"]:
            mejor = {"valor": v, "estacion": e.get("nombre"), "km": round(d, 1), "utc": e.get("utc"),
                     "red": e.get("red"), "edad_min": round(frescura.edad_min(e.get("utc"), ahora) or 0.0, 1)}
    return mejor


def satelite_cercano(amb_sat: dict | None, lat: float, lon: float, ahora: datetime,
                     localidades: list[dict]) -> dict | None:
    """IE medido por GOES-19 en la localidad más cercana (60 km), con su edad."""
    if not amb_sat or not amb_sat.get("disponible"):
        return None
    mejor = None
    for loc in localidades:
        d = dist_km(lat, lon, loc["lat"], loc["lon"])
        if d > SATELITE_MAX_KM:
            continue
        datos = (amb_sat.get("localidades") or {}).get(loc["id"]) or {}
        ult = ((datos.get("ultimo_despejado") or {}).get("inestabilidad") or {})
        ie = numero((ult.get("valores") or {}).get("indice_elevacion_c"))
        edad = frescura.edad_min(ult.get("hora_utc"), ahora)
        if ie is None or edad is None or edad > SATELITE_MAX_EDAD_MIN or edad < -5:
            continue
        if mejor is None or d < mejor["km"]:
            mejor = {"ie": ie, "localidad": loc["id"], "km": round(d, 1), "hora_utc": ult.get("hora_utc"),
                     "edad_min": round(edad, 1)}
    return mejor


def corregir(lat: float, lon: float, ahora: datetime, meteo_futuro: dict | None,
             estaciones: list[dict] | None, amb_sat: dict | None, localidades: list[dict],
             hora_modelo: datetime | None = None) -> dict[str, Any]:
    """Ambiente del lugar: IE del modelo, IE corregido con estaciones y control del satélite.
    `ahora` es la hora con la que se calcula la edad de cada medición; `hora_modelo`, la hora
    del pronóstico que se busca (la de la imagen; si no se da, `ahora`)."""
    sal: dict[str, Any] = {"version": VERSION}
    mod = registro_modelo(meteo_futuro, lat, lon, hora_modelo or ahora)
    if mod is None:
        sal["estado"] = "sin_modelo"
        return sal
    r = mod["registro"]
    t2, td2 = numero(r.get("temperature_2m")), numero(r.get("dew_point_2m"))
    ps, t500 = numero(r.get("surface_pressure")), numero(r.get("temperature_500hPa"))
    sal["modelo"] = {"punto": mod["punto"], "km": mod["distancia_km"], "hora_utc": r.get("tiempo_utc"),
                     "t_c": t2, "td_c": td2, "p_hpa": ps, "t500_c": t500,
                     "ie": indice_elevacion(t2, td2, ps, t500),
                     "ie_gfs": numero(r.get("lifted_index_gfs")), "cape": numero(r.get("cape"))}
    est_t = estacion_cercana(estaciones, lat, lon, ahora, "temperatura_c")
    est_h = estacion_cercana(estaciones, lat, lon, ahora, "humedad_pct")
    est_p = estacion_cercana(estaciones, lat, lon, ahora, "presion_hpa")
    if est_t is None:
        sal["estado"] = "sin_estacion"
        sal["ie"] = sal["modelo"]["ie"]
        sal["fuente"] = "modelo"
    else:
        t = est_t["valor"]
        td = rocio_desde_humedad(t, est_h["valor"]) if est_h else None
        if td is None:
            # Sin humedad medida: se conserva el punto de rocío del modelo (la humedad
            # absoluta cambia menos que la temperatura en la tarde) y se dice.
            td = min(td2, t) if td2 is not None else None
            corregido = "temperatura"
        else:
            corregido = "temperatura_y_humedad"
        p = est_p["valor"] if est_p and PRESION_MIN_HPA <= est_p["valor"] <= PRESION_MAX_HPA else ps
        sal["estaciones"] = {"temperatura": est_t, "humedad": est_h,
                             "presion": est_p if p != ps else None, "td_c": round(td, 1) if td is not None else None,
                             "p_hpa": p}
        sal["corregido"] = corregido
        sal["ie"] = indice_elevacion(t, td, p, t500)
        sal["fuente"] = "estaciones+modelo"
        sal["estado"] = "ok" if sal["ie"] is not None else "incompleto"
    sat = satelite_cercano(amb_sat, lat, lon, ahora, localidades)
    sal["satelite"] = sat
    sal["control_satelite"] = comparar(sal.get("ie"), sat["ie"] if sat else None)
    return sal


def comparar(ie: float | None, ie_sat: float | None) -> str:
    """'coincide', 'no_es_seguro' o 'sin_satelite'."""
    if ie is None or ie_sat is None:
        return "sin_satelite"
    opuestos = (ie <= IE_INESTABLE and ie_sat >= IE_ESTABLE) or (ie >= IE_ESTABLE and ie_sat <= IE_INESTABLE)
    if opuestos or abs(ie - ie_sat) > DIFERENCIA_MAX_C:
        return "no_es_seguro"
    return "coincide"


def ahora_utc() -> datetime:
    return datetime.now(timezone.utc)
