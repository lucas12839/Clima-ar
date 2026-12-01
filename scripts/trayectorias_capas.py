#!/usr/bin/env python3
"""Trayectoria de cada tormenta con el movimiento del nowcast en capas (5b).

Reemplaza a la trayectoria del predictor viejo (prediccion_evolucion.py) para
lo que se ve. Cada tormenta del seguimiento se mueve siguiendo el campo de
movimiento del 5b (flujo óptico con 3 imágenes y control de velocidades
imposibles) en su propio lugar: no todas a la misma velocidad.

Escribe data/radar/trayectorias_capas.json para la imagen de radar del ciclo.
Lo usa conectar_evolucion_trayectoria.py (proyecciones 5/10/20/30 de la
tormenta principal). Si falta, ese paso sigue con el predictor viejo.
Nunca corta el ciclo.
"""
from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import nowcast_capas as capas  # noqa: E402
import nowcast_capas_nucleo as nc  # noqa: E402
import nowcast_flujo_optico as nf  # noqa: E402

VERSION = "trayectorias-capas-1.0"
SALIDA = ROOT / "data" / "radar" / "trayectorias_capas.json"
ESTADO = ROOT / "data" / "radar" / "seguimiento" / "estado.json"
# Control en vivo del error de esta trayectoria (23/11/2026). Antes el control de
# salud medía el predictor viejo, que ya no es el que se ve.
VERIFICACION = ROOT / "data" / "ia" / "verificacion_trayectorias.json"
KM_POR_PX = 240.0 / 255.5
HORIZONTES_VERIFICADOS = (10, 20, 30)
MAX_REGISTROS = 600
HORIZONTES_MIN = (5, 10, 20, 30, 60)
PASO_MIN = 2.5
# Incertidumbre del lugar (km) según el plazo y el tamaño de la tormenta:
# mediana del error medida con herramientas/medir_error_movimiento.py (9 días
# de noviembre, 6.142 a 8.525 casos por plazo, 01/12/2026; plan 2, bloque 5).
# La edad de la tormenta casi no cambia el error, el tamaño sí: las medianas
# (60 a 250 píxeles) se mueven más parejo; en las grandes el centro salta
# cuando cambian de forma. 5 y 60 min no se midieron: mitad de 10 y doble de 30.
INCERTIDUMBRE_KM = {5: 2.4, 10: 4.7, 20: 8.9, 30: 12.2, 60: 24.4}
INCERTIDUMBRE_KM_POR_TAMANO = {
    "chica": {5: 2.6, 10: 5.1, 20: 10.1, 30: 13.4, 60: 26.8},
    "mediana": {5: 1.9, 10: 3.7, 20: 7.2, 30: 10.9, 60: 21.8},
    "grande": {5: 3.0, 10: 6.0, 20: 9.8, 30: 13.0, 60: 26.0},
}


def tamano_tormenta(pixeles: Any) -> str:
    """Mismo corte que la medición: chica < 60 píxeles (~50 km²), grande > 250."""
    try:
        px = float(pixeles)
    except (TypeError, ValueError):
        return ""
    return "chica" if px < 60 else "mediana" if px <= 250 else "grande"


def parse_utc(texto: Any) -> datetime | None:
    if not texto:
        return None
    try:
        v = datetime.fromisoformat(str(texto).strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return (v if v.tzinfo else v.replace(tzinfo=timezone.utc)).astimezone(timezone.utc)


def iso(v: datetime) -> str:
    return v.isoformat().replace("+00:00", "Z")


def muestrear(campo: np.ndarray, x: float, y: float) -> float:
    """Valor bilineal del campo en (x, y) (bordes replicados)."""
    h, w = campo.shape
    x = min(max(x, 0.0), w - 1.001)
    y = min(max(y, 0.0), h - 1.001)
    x0, y0 = int(x), int(y)
    fx, fy = x - x0, y - y0
    a = campo[y0, x0] * (1 - fx) + campo[y0, x0 + 1] * fx
    b = campo[y0 + 1, x0] * (1 - fx) + campo[y0 + 1, x0 + 1] * fx
    return float(a * (1 - fy) + b * fy)


def velocidad_celda(u: np.ndarray, v: np.ndarray, x: float, y: float, radio_px: float) -> tuple[float, float]:
    """Movimiento medio de la celda (disco de su tamaño), en px/min."""
    disco = nf.disco(u.shape, x, y, max(2.0, radio_px))
    if not disco.any():
        return muestrear(u, x, y), muestrear(v, x, y)
    return float(np.mean(u[disco])), float(np.mean(v[disco]))


def avanzar(u: np.ndarray, v: np.ndarray, x: float, y: float, radio_px: float,
            minutos: float, paso: float = PASO_MIN) -> tuple[float, float]:
    """Sigue el campo de movimiento hacia adelante (punto medio, pasos de 2,5 min)."""
    t = 0.0
    while t < minutos - 1e-9:
        dt = min(paso, minutos - t)
        ux, vy = velocidad_celda(u, v, x, y, radio_px)
        xm, ym = x + ux * dt / 2.0, y + vy * dt / 2.0
        ux, vy = velocidad_celda(u, v, xm, ym, radio_px)
        x, y = x + ux * dt, y + vy * dt
        t += dt
    return x, y


def avanzar_tramos(prep: dict | None, u: np.ndarray, v: np.ndarray, x: float, y: float, radio_px: float,
                   desde: float, hasta: float) -> tuple[float, float]:
    """Avanza de `desde` a `hasta` (min desde la imagen). Con satélite (etapa A): hasta la
    hora del barrido nuevo con el movimiento corregido por los topes y después con el
    movimiento controlado por el satélite."""
    if prep is None:
        return avanzar(u, v, x, y, radio_px, hasta - desde)
    corte = prep["tramo"]
    if desde < corte:
        t1 = min(hasta, corte)
        x, y = avanzar(prep["ua"], prep["va"], x, y, radio_px, t1 - desde)
        desde = t1
    if hasta > desde:
        x, y = avanzar(prep["ub"], prep["vb"], x, y, radio_px, hasta - desde)
    return x, y


def trayectoria(u: np.ndarray, v: np.ndarray, km_px: float, track: dict, radar_dt: datetime,
                prep: dict | None = None) -> dict[str, Any]:
    x0, y0 = float(track["x"]), float(track["y"])
    radio_px = math.sqrt(max(float(track.get("pixeles") or 1.0), 1.0) / math.pi)
    ux, vy = velocidad_celda(u, v, x0, y0, radio_px)
    vel_kmh = math.hypot(ux, vy) * km_px * 60.0
    rumbo = (math.degrees(math.atan2(ux, -vy)) + 360.0) % 360.0
    horizontes = []
    incertidumbre = INCERTIDUMBRE_KM_POR_TAMANO.get(tamano_tormenta(track.get("pixeles")), INCERTIDUMBRE_KM)
    x, y, t_prev = x0, y0, 0.0
    for h in HORIZONTES_MIN:
        x, y = avanzar_tramos(prep, u, v, x, y, radio_px, t_prev, h)
        t_prev = h
        horizontes.append({
            "minutos": h,
            "timestamp_utc": iso(radar_dt + timedelta(minutes=h)),
            "x": round(x, 2), "y": round(y, 2),
            "incertidumbre_km": incertidumbre.get(h),
            "incertidumbre_pixeles": round(incertidumbre.get(h, 0.0) / km_px, 2),
        })
    return {
        "track_id": track.get("track_id"),
        "x": round(x0, 2), "y": round(y0, 2),
        "velocidad_kmh": round(vel_kmh, 1),
        "rumbo_hacia_grados": round(rumbo, 1),
        "velocidad_pixeles_min": round(math.hypot(ux, vy), 4),
        "horizontes": horizontes,
    }


def calcular(radar_dt: datetime, tracks: list[dict], ahora: datetime | None = None,
             satelite: dict | None = None, parametros_satelite: dict | None = None) -> dict[str, Any]:
    """`satelite` = {"radar", "nuevo", "previo" (grillas °C), "tramo", "entre" (min)} para la
    corrección de la etapa A (scripts/corrector_satelite.py). Sin eso, como antes."""
    ahora = ahora or datetime.now(timezone.utc)
    base = {"version": VERSION, "radar_timestamp": iso(radar_dt), "generado_utc": iso(ahora),
            "fuente": "movimiento del nowcast en capas (5b)", "horizontes_minutos": list(HORIZONTES_MIN)}
    actual = nf.cargar_dbz(nf.ACTUAL) if nf.ACTUAL.exists() else None
    if actual is None:
        return {**base, "disponible": False, "motivo": "SIN_RADAR_ACTUAL", "tracks": {}}
    cfg = {**capas.CONFIG_DEFECTO, **capas.leer_json(capas.CONFIG)}
    clutter = nc.cargar_clutter_total(actual.shape)
    campo = nc.campo_limpio(actual, clutter)
    flujo = capas.movimiento(radar_dt, campo, actual, clutter, cfg)
    if flujo is None:
        return {**base, "disponible": False, "motivo": "SIN_MOVIMIENTO_VALIDO", "tracks": {}}
    prep = None
    sat_cfg = cfg.get("satelite_etapa_a") or {}
    params = parametros_satelite if parametros_satelite is not None else \
        (sat_cfg.get("parametros") if sat_cfg.get("trayectorias") else None)
    info_sat: dict[str, Any] = {"usado": False}
    if satelite is not None and params is not None:
        try:
            import corrector_satelite as cs
            prep = cs.preparar(campo, flujo["u"], flujo["v"], satelite.get("radar"), satelite.get("nuevo"),
                               satelite.get("previo"), satelite.get("tramo"), satelite.get("entre"),
                               flujo["km_px"], params, None, info_sat)
            info_sat["usado"] = bool(info_sat.get("posicion") or info_sat.get("movimiento"))
            if not info_sat["usado"]:
                prep = None
        except Exception as exc:  # falla segura: sin satélite
            prep = None
            info_sat = {"usado": False, "motivo": f"{type(exc).__name__}: {exc}"[:150]}
    salida = {
        **base, "disponible": True, "motivo": None, "satelite": info_sat,
        "movimiento": {k: flujo[k] for k in ("velocidad_kmh", "direccion_hacia_grados", "coherencia",
                                              "intervalo_min")},
        "tracks": {},
    }
    for t in tracks:
        if t.get("x") is None or t.get("y") is None:
            continue
        salida["tracks"][str(t.get("track_id"))] = trayectoria(flujo["u"], flujo["v"], flujo["km_px"],
                                                              t, radar_dt, prep)
    return salida


def tracks_actuales(estado: dict, radar_ts: str) -> list[dict]:
    """Tormentas presentes en la imagen del ciclo (el seguimiento ya la procesó)."""
    if parse_utc(estado.get("ultimo_radar_timestamp")) != parse_utc(radar_ts):
        raise RuntimeError("el seguimiento no corresponde a la imagen de radar del ciclo")
    return [t for t in estado.get("tracks") or []
            if isinstance(t, dict) and t.get("activo") and t.get("presente_en_ultimo_frame")]


def verificar(verif: dict, radar_dt: datetime, tracks: list[dict], salida: dict) -> dict:
    """Compara lo pronosticado para esta imagen con dónde quedó cada tormenta.

    Solo la misma tormenta (mismo número: los números nunca se reusan) y solo
    imágenes nuevas (un refresco de la misma imagen no suma nada).
    """
    pendientes = [p for p in verif.get("pendientes") or [] if isinstance(p, dict)]
    registros = [r for r in verif.get("registros") or [] if isinstance(r, dict)]
    if verif.get("ultima_imagen") == iso(radar_dt):
        return verif
    posiciones = {str(t.get("track_id")): (float(t["x"]), float(t["y"])) for t in tracks
                  if isinstance(t.get("x"), (int, float)) and isinstance(t.get("y"), (int, float))}
    quedan = []
    for p in pendientes:
        objetivo = parse_utc(p.get("objetivo_utc"))
        if objetivo is None or objetivo < radar_dt - timedelta(minutes=5):
            continue  # la imagen de ese momento nunca llegó: se descarta
        if objetivo > radar_dt + timedelta(minutes=5):
            quedan.append(p)
            continue
        real = posiciones.get(str(p.get("track_id")))
        if real is None:
            continue  # la tormenta se deshizo: no hay con qué comparar
        km = math.hypot(real[0] - p["x"], real[1] - p["y"]) * KM_POR_PX
        registros.append({"track_id": str(p["track_id"]), "horizonte_minutos": p["minutos"],
                          "objetivo_utc": p["objetivo_utc"], "error_km": round(km, 2)})
    if salida.get("disponible"):
        for tid, t in (salida.get("tracks") or {}).items():
            for h in t.get("horizontes") or []:
                if h.get("minutos") in HORIZONTES_VERIFICADOS:
                    quedan.append({"track_id": str(tid), "minutos": h["minutos"], "objetivo_utc": h["timestamp_utc"],
                                   "x": h["x"], "y": h["y"]})
    registros = registros[-MAX_REGISTROS:]
    resumen = {}
    for m in HORIZONTES_VERIFICADOS:
        errores = sorted(r["error_km"] for r in registros if r.get("horizonte_minutos") == m)
        if errores:
            resumen[str(m)] = {"mediana_km": round(float(np.median(errores)), 1), "muestras": len(errores)}
    return {"version": VERSION, "ultima_imagen": iso(radar_dt), "resumen": resumen,
            "pendientes": quedan[-300:], "registros": registros}


def main() -> int:
    tracks: list[dict] | None = None  # sin seguimiento válido no se verifica nada
    radar_dt = None
    try:
        radar_ts = nf.TIMESTAMP_FILE.read_text(encoding="utf-8").strip()
        radar_dt = parse_utc(radar_ts)
        if radar_dt is None:
            raise RuntimeError("sin imagen de radar")
        estado = json.loads(ESTADO.read_text(encoding="utf-8"))
        tracks = tracks_actuales(estado, radar_ts)
        salida = calcular(radar_dt, tracks)
    except Exception as exc:  # nunca corta el ciclo: sigue el predictor viejo
        salida = {"version": VERSION, "disponible": False, "motivo": f"{type(exc).__name__}: {exc}"[:200],
                  "generado_utc": iso(datetime.now(timezone.utc)), "tracks": {}}
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    tmp = SALIDA.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(salida, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    tmp.replace(SALIDA)
    if radar_dt is not None and tracks is not None:
        try:  # el control nunca corta el ciclo
            try:
                previo = json.loads(VERIFICACION.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                previo = {}
            verif = verificar(previo, radar_dt, tracks, salida)
            if verif is not previo:
                tmp = VERIFICACION.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(verif, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
                tmp.replace(VERIFICACION)
        except Exception as exc:
            print(f"AVISO: control de trayectorias no disponible: {exc}")
    print(f"Trayectorias 5b: disponible={salida.get('disponible')} tormentas={len(salida.get('tracks') or {})} "
          f"{salida.get('motivo') or ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
