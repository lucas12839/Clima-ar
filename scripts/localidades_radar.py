#!/usr/bin/env python3
"""Radar por localidad: Bahía Blanca y las localidades cercanas por separado.

Una tormenta puede pasar al costado de Bahía Blanca y golpear Punta Alta o
Ingeniero White (13/11/2026: en Bahía llovió poco y en Punta Alta más de
70 mm). Por eso cada localidad de config/localidades.json tiene su propia
observación, su propio pronóstico de llegada y su propio acumulado.

- Observación: lluvia MEDIA sobre el área (no el píxel más intenso: el 13/11
  el píxel más intenso daba 175 mm en Bahía Blanca y el promedio del área 7 mm,
  que es lo que se vio), intensidad típica (percentil 75) y núcleo más
  intenso (para granizo).
- Llegada: el campo advectado por el flujo óptico cada 5 min hasta 60 min.
- Acumulados: historial de 8 h por localidad (data/radar/historial_localidades.json).
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

import nowcast_flujo_optico as nf
from scripts.rma10_features import latlon_to_pixel
from decodificador_rma10_dbz import dbz_para_lluvia, escala_vieja_a_dbz  # escala corregida 01/12/2026

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "localidades.json"
HISTORIAL = ROOT / "data" / "radar" / "historial_localidades.json"
HISTORIAL_PUNTOS = ROOT / "data" / "radar" / "historial_puntos_control.json"
CATALOGO_ESTACIONES = ROOT / "data" / "ia" / "estaciones" / "catalogo_estaciones.json"
CALIBRACION_INICIAL = ROOT / "config" / "calibracion_lluvia.json"
CALIBRACION_AUTO = ROOT / "data" / "ia" / "calibracion" / "factor_lluvia.json"
CALIBRACION_SMN = ROOT / "data" / "ia" / "calibracion" / "factor_lluvia_smn.json"
RADIO_PUNTO_KM = 3.0
RADAR_CENTRO = (-38.7342, -62.1654)
ALCANCE_KM = 240.0
HISTORIAL_HORAS = 8
RADIO_MIN_KM = 3.0          # el radar tiene ~0,94 km/píxel: menos no es representativo
MIN_PIXELES = 3
LLUVIA_INTENSA_DBZ = 29.73
DBZ_TOPE_LLUVIA = 38.93       # tope de la fórmula de lluvia: 55 dBZ de la escala vieja (igual que indices_fenomenos)
ECO_LLEGADA_DBZ = nf.UMBRAL_TORMENTA_DBZ
ECO_FUERTE_DBZ = nf.UMBRAL_FUERTE_DBZ
ENTORNO_KM = 20.0


def cargar_localidades(path: Path = CONFIG) -> list[dict[str, Any]]:
    try:
        return list(json.loads(path.read_text(encoding="utf-8")).get("localidades") or [])
    except Exception:
        return []


def _zonas(shape, localidades):
    h, w = shape
    km_px = nf.km_por_pixel(w)
    zonas = {}
    for loc in localidades:
        cx, cy = latlon_to_pixel(loc["lat"], loc["lon"], w, h)
        radio = max(float(loc.get("radio_km", 5.0)), RADIO_MIN_KM)
        zonas[loc["id"]] = (nf.disco((h, w), cx, cy, radio / km_px), cx, cy)
    return zonas


def factor_lluvia() -> dict[str, Any]:
    """Corrección del radar crudo (lluvia real = factor x radar).

    Usa la calibración automática con estaciones confiables si existe y es
    válida; si no, el valor inicial de config/calibracion_lluvia.json."""
    try:
        base = json.loads(CALIBRACION_INICIAL.read_text(encoding="utf-8"))
    except Exception:
        base = {"factor": 1.0, "minimo": 0.25, "maximo": 2.0}
    salida = {"factor": float(base.get("factor", 1.0)), "fuente": "inicial"}
    # Orden (23/11/2026): estaciones en vivo (hora por hora, más preciso) ->
    # lluvia oficial del SMN cada 6 h (calibracion_smn.py) -> inicial.
    for path, fuente in ((CALIBRACION_AUTO, "estaciones"), (CALIBRACION_SMN, "smn")):
        try:
            auto = json.loads(path.read_text(encoding="utf-8"))
            if auto.get("valido") and auto.get("factor") is not None:
                salida = {"factor": float(auto["factor"]), "fuente": fuente}
                break
        except Exception:
            continue
    salida["factor"] = min(max(salida["factor"], float(base.get("minimo", 0.25))), float(base.get("maximo", 2.0)))
    return salida


_FACTOR: dict[str, Any] | None = None


def _factor_actual() -> float:
    global _FACTOR
    if _FACTOR is None:
        _FACTOR = factor_lluvia()
    return _FACTOR["factor"]


def mm_h(dbz: np.ndarray, corregir: bool = True, factor: float | None = None) -> np.ndarray:
    """Marshall-Palmer vectorizado con tope de granizo y corrección del radar crudo.
    factor: el de los pluviómetros de la localidad (ajuste en vivo); si no hay, el general."""
    d = np.nan_to_num(np.asarray(dbz, dtype=np.float64), nan=0.0)
    d = np.minimum(d, DBZ_TOPE_LLUVIA)
    r = (10 ** (dbz_para_lluvia(d) / 10.0) / 200.0) ** (1 / 1.6)
    if corregir:
        r = r * (factor if factor is not None else _factor_actual())
    return np.where(d >= 12.03, r, 0.0)   # 15 en la escala vieja (01/12/2026)


# Ajuste en vivo con los pluviómetros de adentro de cada localidad (01/12/2026): lo
# calcula estaciones/calidad_y_calibracion.py con las últimas horas de lluvia (estación
# contra radar en el mismo punto y la misma hora). La noche del 30/11 al 01/12 el radar
# calculó 1,6 mm donde Bahía Noroeste midió 14,2: un solo factor para toda la región
# (0,4) no sirve cerca del radar. Vence solo (valido_hasta_utc): la edad se mira al usarlo.
AJUSTE_LOCALIDADES = ROOT / "data" / "ia" / "calibracion" / "ajuste_localidades.json"
_AJUSTE: dict[str, Any] | None = None


def factor_localidad(loc_id: str, ahora: datetime | None = None) -> float | None:
    global _AJUSTE
    if _AJUSTE is None:
        try:
            _AJUSTE = json.loads(AJUSTE_LOCALIDADES.read_text(encoding="utf-8")).get("localidades") or {}
        except Exception:
            _AJUSTE = {}
    item = _AJUSTE.get(loc_id) or {}
    hasta = _parse(item.get("valido_hasta_utc"))
    ahora = ahora or datetime.now(timezone.utc)
    if item.get("factor") is None or hasta is None or ahora > hasta:
        return None
    return float(item["factor"])


def _pico(valores: np.ndarray) -> float:
    valores = np.nan_to_num(valores, nan=0.0)
    if valores.size < MIN_PIXELES:
        return 0.0
    return float(np.partition(valores, -MIN_PIXELES)[-MIN_PIXELES])


def observar(campo: np.ndarray, localidades: list[dict]) -> dict[str, dict[str, Any]]:
    salida = {}
    for loc_id, (zona, _, _) in _zonas(campo.shape, localidades).items():
        vals = np.nan_to_num(campo[zona], nan=0.0)
        f_loc = factor_localidad(loc_id)
        salida[loc_id] = {
            "dbz_pico": round(_pico(vals), 1),
            "dbz_p75": round(float(np.percentile(vals, 75)) if vals.size else 0.0, 1),
            "mm_h_medio": round(float(mm_h(vals, factor=f_loc).mean()) if vals.size else 0.0, 2),
            "mm_h_sin_corregir": round(float(mm_h(vals, corregir=False).mean()) if vals.size else 0.0, 2),
            "cobertura_eco_pct": round(float((vals >= nf.UMBRAL_ECO_DBZ).mean() * 100.0) if vals.size else 0.0, 1),
        }
        if f_loc is not None:
            salida[loc_id]["factor_pluviometros"] = round(f_loc, 2)
    return salida


def llegadas(actual: np.ndarray, flujo: dict[str, Any], localidades: list[dict],
             campos: dict[int, np.ndarray] | None = None, max_min: int = 60) -> dict[str, dict[str, Any]]:
    """Primera llegada de eco >=35 dBZ (y >=45) a cada localidad en <= 60 min."""
    h, w = actual.shape
    km_px = nf.km_por_pixel(w)
    zonas = _zonas(actual.shape, localidades)
    campos = dict(campos or {})
    res = {k: {"eta_min": None, "dbz_al_llegar": None, "eta_fuerte_min": None, "dbz_max_60min": 0.0}
           for k in zonas}
    for t in range(0, max_min + 1, nf.PASO_ETA_MIN):
        if t == 0:
            campo = actual
        else:
            if t not in campos:
                campos[t] = nf.advectar(actual, flujo["u"], flujo["v"], float(t))
            campo = campos[t]
        for loc_id, (zona, _, _) in zonas.items():
            m = _pico(campo[zona])
            r = res[loc_id]
            r["dbz_max_60min"] = max(r["dbz_max_60min"], round(m, 1))
            if t == 0:
                r["ya_sobre_la_localidad"] = m >= ECO_LLEGADA_DBZ
                continue
            if r["eta_min"] is None and not r["ya_sobre_la_localidad"] and m >= ECO_LLEGADA_DBZ:
                r["eta_min"] = t
                r["dbz_al_llegar"] = round(m, 1)
            if r["eta_fuerte_min"] is None and m >= ECO_FUERTE_DBZ:
                r["eta_fuerte_min"] = t
    # Velocidad de los ecos >=35 dBZ a <= 20 km de cada localidad (movimiento
    # local, no el promedio de todo el radar: una línea rápida lejos no es
    # viento acá).
    for loc_id, (zona, cx, cy) in zonas.items():
        entorno = nf.disco((h, w), cx, cy, ENTORNO_KM / km_px) & (np.nan_to_num(actual) >= ECO_LLEGADA_DBZ)
        if entorno.sum() >= MIN_PIXELES:
            u = float(flujo["u"][entorno].mean())
            v = float(flujo["v"][entorno].mean())
            res[loc_id]["velocidad_local_kmh"] = round(math.hypot(u, v) * km_px * 60.0, 1)
            res[loc_id]["dbz_entorno_20km"] = round(_pico(actual[entorno]), 1)
    # Velocidad del eco que llega, medida donde está ahora (aguas arriba).
    for loc_id, (zona, cx, cy) in zonas.items():
        eta = res[loc_id]["eta_min"]
        if eta is None:
            continue
        x, y = cx, cy
        for _ in range(max(1, eta // 2)):
            ix = int(np.clip(round(x), 0, w - 1))
            iy = int(np.clip(round(y), 0, h - 1))
            x -= float(flujo["u"][iy, ix]) * 2.0
            y -= float(flujo["v"][iy, ix]) * 2.0
        ix = int(np.clip(round(x), 0, w - 1))
        iy = int(np.clip(round(y), 0, h - 1))
        u = float(flujo["u"][iy, ix])
        v = float(flujo["v"][iy, ix])
        res[loc_id]["velocidad_eco_kmh"] = round(math.hypot(u, v) * km_px * 60.0, 1)
        res[loc_id]["distancia_eco_km"] = round(math.hypot(x - cx, y - cy) * km_px, 1)
    return res


def _parse(texto):
    try:
        return datetime.fromisoformat(str(texto).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None


def acumulados(dt: datetime, obs: dict[str, dict], path: Path = HISTORIAL) -> dict[str, dict[str, float]]:
    """Guarda la lluvia media por localidad y devuelve acumulados y rachas."""
    try:
        datos = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    except Exception:
        datos = []
    # 01/12/2026: el dBZ (posición 1) de los registros de antes de corregir la
    # escala (sin "e": 2) se pasa a la corregida al leerlos.
    def _escala(reg):
        if reg.get("e") == 2:
            return reg["loc"]
        return {k: ([v[0], round(escala_vieja_a_dbz(v[1]), 1) if v[1] else v[1], *v[2:]]
                    if isinstance(v, list) and len(v) > 1 else v) for k, v in reg["loc"].items()}

    registros = {r["utc"]: _escala(r) for r in datos if isinstance(r, dict) and "utc" in r and "loc" in r}
    registros[nf.iso(dt)] = {k: [v["mm_h_medio"], v["dbz_p75"], v.get("mm_h_sin_corregir", v["mm_h_medio"])]
                             for k, v in obs.items()}
    limite = dt - timedelta(hours=HISTORIAL_HORAS)
    ordenados = sorted((t, v) for t, v in ((_parse(k), v) for k, v in registros.items()) if t is not None)
    ordenados = [(t, v) for t, v in ordenados if limite <= t <= dt]
    try:
        nf.escribir_json_atomico_lista(path, [{"utc": nf.iso(t), "loc": v, "e": 2} for t, v in ordenados])
    except Exception as exc:
        print(f"AVISO: no se pudo guardar el historial por localidad: {exc}")

    salida = {}
    for loc_id in obs:
        serie = [(t, v[loc_id]) for t, v in ordenados if loc_id in v]

        def suma(horas, indice=0):
            total, anterior = 0.0, None
            for t, valores in serie:
                r = valores[indice] if len(valores) > indice else valores[0]
                minutos = 10.0 if anterior is None else min((t - anterior).total_seconds() / 60.0, 20.0)
                anterior = t
                if dt - timedelta(hours=horas) < t <= dt:
                    total += r * minutos / 60.0
            return round(total, 1)

        racha, fin, previo = 0.0, None, None
        for t, valores in reversed(serie):
            p75 = valores[1]
            if previo is not None and (previo - t).total_seconds() / 60.0 > 40.0:
                break
            if p75 < LLUVIA_INTENSA_DBZ:
                break
            fin = fin or t
            racha = (fin - t).total_seconds() / 60.0 + 10.0
            previo = t
        salida[loc_id] = {"lluvia_1h_mm": suma(1), "lluvia_3h_mm": suma(3), "lluvia_6h_mm": suma(6),
                          "lluvia_1h_sin_corregir_mm": suma(1, 2),
                          "minutos_lluvia_intensa": round(racha, 1)}
    return salida


def analizar(dt: datetime, campo: np.ndarray, flujo: dict[str, Any] | None,
             edad_min: float = 0.0, campos: dict[int, np.ndarray] | None = None,
             localidades: list[dict] | None = None,
             historial: Path = HISTORIAL) -> dict[str, dict[str, Any]]:
    """Todo lo del radar para cada localidad (con o sin movimiento calculable)."""
    localidades = localidades if localidades is not None else cargar_localidades()
    if not localidades:
        return {}
    obs = observar(campo, localidades)
    acum = acumulados(dt, obs, historial)
    lleg = llegadas(campo, flujo, localidades, campos) if flujo and flujo.get("valido") else {}
    salida = {}
    for loc in localidades:
        k = loc["id"]
        item = {"nombre": loc["nombre"], "lat": loc["lat"], "lon": loc["lon"], **obs[k], **acum[k]}
        if k in lleg:
            l = dict(lleg[k])
            if l.get("eta_min") is not None:
                l["eta_desde_ahora_min"] = round(max(l["eta_min"] - edad_min, 0.0), 1)
            item["llegada"] = l
        salida[k] = item
    return salida


def _dist_km(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 2 * 6371.0 * math.asin(math.sqrt(min(1.0, a)))


def cargar_puntos_control(path: Path = CATALOGO_ESTACIONES) -> list[dict[str, Any]]:
    """Cada estación dentro del alcance del radar es un punto de control: se
    compara lo que el radar ve justo encima con lo que mide la estación."""
    try:
        cat = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    puntos = []
    try:
        cwop = json.loads((ROOT / "config" / "estaciones_cwop.json").read_text(encoding="utf-8"))
        for e in cwop.get("estaciones") or []:
            cat.setdefault("stations", []).append({"network": "cwop", "name": e["nombre"],
                                                   "latitude": e["lat"], "longitude": e["lon"]})
    except Exception:
        pass
    for s in cat.get("stations") or []:
        if s.get("active") is False:
            continue
        lat, lon = s.get("latitude"), s.get("longitude")
        if lat is None or lon is None:
            continue
        d = _dist_km(RADAR_CENTRO[0], RADAR_CENTRO[1], float(lat), float(lon))
        if d > ALCANCE_KM:
            continue
        puntos.append({"id": f"{s.get('network')}:{s.get('name')}", "nombre": s.get("name"),
                       "lat": float(lat), "lon": float(lon), "radio_km": RADIO_PUNTO_KM,
                       "distancia_radar_km": round(d, 1)})
    return puntos


def analizar_puntos_control(dt: datetime, campo: np.ndarray,
                            historial: Path = HISTORIAL_PUNTOS) -> dict[str, dict[str, Any]]:
    puntos = cargar_puntos_control()
    if not puntos:
        return {}
    obs = observar(campo, puntos)
    acum = acumulados(dt, obs, historial)
    return {p["id"]: {"nombre": p["nombre"], "lat": p["lat"], "lon": p["lon"],
                      "distancia_radar_km": p["distancia_radar_km"], **obs[p["id"]], **acum[p["id"]]}
            for p in puntos}
