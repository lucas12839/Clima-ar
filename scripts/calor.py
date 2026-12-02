#!/usr/bin/env python3
"""Advertencia por calor en Bahía Blanca (plan 2, 02/12/2026).

Criterio (regla 1 del plan 2), el mismo del Servicio Meteorológico Nacional:

- Ola de calor: la temperatura máxima Y la mínima igualan o superan, por lo menos
  3 días seguidos, el percentil 90 de la localidad (lo que solo pasa 1 de cada
  10 días del semestre cálido, octubre a marzo). Para Bahía Blanca el SMN fijó
  (1961-2010): máxima 34,2 °C y mínima 19,0 °C.
- Calor extremo en las máximas: solo la máxima supera los 34,2 °C 3 días seguidos
  (el SMN lo llama "ola de calor en temperatura máxima"). Es lo que pasó del
  27 al 29/11/2026 (37, 37 y 38 °C con mínimas de 16 a 18 °C).
- Un día suelto de calor no se advierte: pasa 1 de cada 10 días de verano.

Fuentes (regla 3 y 4):
- Medido: parte del aeropuerto (SMN, Bahía Blanca Aero), el oficial, guardado en
  cada ciclo en data/ia/historial_meteorologico.csv. Máxima del día: de 09 a 21 h;
  mínima: de 21 h del día anterior a 09 h (la costumbre del SMN: la mínima es la de
  la madrugada). Un día cuenta si tiene datos en al menos 8 horas distintas de cada
  tramo; si no, "sin dato" y no suma ni resta.
- Pronóstico: modelo europeo (Open-Meteo, máxima y mínima de cada día), pedido una
  vez por hora. Un día pronosticado nunca vale como medido: una ola que necesita
  días pronosticados es "posible".

Qué se informa:
- "ola_de_calor" / "calor_en_maximas": 3 días MEDIDOS seguidos que terminan hoy o
  ayer (en curso).
- "posible_ola_de_calor" / "posible_calor_en_maximas": 3 días seguidos con al menos
  uno pronosticado (entre hoy y los próximos 3 días).
- Cada advertencia queda registrada en el verificador (scripts/verificador.py), que
  controla con el aeropuerto si los días pronosticados llegaron al umbral.

Techo: el modelo se equivoca ~2 °C en la temperatura (medido contra el aeropuerto,
plan 2); con umbrales fijos, un error de 1 °C cambia el aviso. Por eso el aviso con
pronóstico dice "posible" y su acierto se mide.

Escribe data/ia/calor.json (lo escribe solo este programa). Nunca corta el ciclo.
"""
from __future__ import annotations

import csv
import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

BASE = Path(__file__).resolve().parents[1]
HISTORIAL = BASE / "data" / "ia" / "historial_meteorologico.csv"
SALIDA = BASE / "data" / "ia" / "calor.json"

VERSION = "1.0"
UMBRAL_TMAX = 34.2      # SMN, percentil 90 octubre-marzo 1961-2010, Bahía Blanca
UMBRAL_TMIN = 19.0
DIAS_SEGUIDOS = 3
HORAS_MINIMAS = 8       # horas distintas con dato en cada tramo para dar el día por medido
PRONOSTICO_CADA_MIN = 60.0
DIAS_PRONOSTICO = 3     # además de hoy
ZONA = timezone(timedelta(hours=-3))
LAT, LON = -38.7176, -62.2654
NOMBRES = {
    "ola_de_calor": "Ola de calor",
    "posible_ola_de_calor": "Posible ola de calor",
    "calor_en_maximas": "Calor extremo en las máximas",
    "posible_calor_en_maximas": "Posible calor extremo en las máximas",
    "sin_calor": "Sin calor extremo",
}


def _num(v: Any) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if x == x else None


def leer_medido(path: Path = HISTORIAL) -> list[tuple[datetime, float]]:
    """(hora local, temperatura) del parte del aeropuerto, sin repetir el mismo parte."""
    salida = []
    try:
        with path.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                t = _num(r.get("sazb_temperatura_c"))
                try:
                    h = datetime.fromisoformat(r["timestamp_utc"]).astimezone(ZONA)
                except (KeyError, TypeError, ValueError):
                    continue
                if t is not None and -30.0 < t < 50.0:
                    salida.append((h, t))
    except OSError:
        return []
    return salida


def dias_medidos(serie: list[tuple[datetime, float]], hoy: date) -> dict[date, dict[str, Any]]:
    """Máxima (09-21 h) y mínima (21 h del día anterior a 09 h) de cada día."""
    dias: dict[date, dict[str, Any]] = {}
    for h, t in serie:
        if 9 <= h.hour < 21:
            d = dias.setdefault(h.date(), {"max": [], "min": []})
            d["max"].append((h.hour, t))
        else:
            dia = h.date() + timedelta(days=1) if h.hour >= 21 else h.date()
            d = dias.setdefault(dia, {"max": [], "min": []})
            d["min"].append((h.hour, t))
    salida = {}
    for dia, d in dias.items():
        hmax, hmin = {x for x, _ in d["max"]}, {x for x, _ in d["min"]}
        salida[dia] = {
            "tmax_parcial": max((t for _, t in d["max"]), default=None),
            "tmin_parcial": min((t for _, t in d["min"]), default=None),
            "tmax": max(t for _, t in d["max"]) if len(hmax) >= HORAS_MINIMAS else None,
            "tmin": min(t for _, t in d["min"]) if len(hmin) >= HORAS_MINIMAS else None,
            "horas_max": len(hmax), "horas_min": len(hmin),
        }
    return salida


def pedir_pronostico() -> list[dict[str, Any]]:
    import requests

    url = ("https://api.open-meteo.com/v1/forecast?"
           f"latitude={LAT}&longitude={LON}&daily=temperature_2m_max,temperature_2m_min"
           f"&forecast_days={DIAS_PRONOSTICO + 1}&timezone=America%2FArgentina%2FBuenos_Aires&models=ecmwf_ifs025")
    r = requests.get(url, timeout=20)
    r.raise_for_status()
    d = r.json().get("daily") or {}
    return [{"fecha": f, "tmax": _num(a), "tmin": _num(b)}
            for f, a, b in zip(d.get("time") or [], d.get("temperature_2m_max") or [], d.get("temperature_2m_min") or [])]


def evaluar(medidos: dict[date, dict], pronostico: list[dict], hoy: date) -> dict[str, Any]:
    """Arma la serie de días (medidos hasta ayer; hoy, medido si ya está completo y si no
    pronóstico; después, pronóstico) y busca 3 días seguidos sobre los umbrales."""
    pron = {date.fromisoformat(p["fecha"]): p for p in pronostico if p.get("fecha")}
    serie = []
    for k in range(-(DIAS_SEGUIDOS + 1), DIAS_PRONOSTICO + 1):
        dia = hoy + timedelta(days=k)
        m = medidos.get(dia) or {}
        p = pron.get(dia) or {}
        tmax_m, tmin_m = m.get("tmax"), m.get("tmin")
        if k < 0:
            serie.append({"fecha": dia.isoformat(), "fuente": "medido", "tmax": tmax_m, "tmin": tmin_m})
        elif k == 0:
            # Hoy: lo medido hasta ahora (aunque el día no terminó) si ya pasó el umbral;
            # si no, el pronóstico. La mínima de hoy es la de la madrugada (ya medida a las 9).
            tmax_h, tmin_h = m.get("tmax_parcial"), tmin_m
            tmax = tmax_h if tmax_h is not None and tmax_h >= UMBRAL_TMAX else p.get("tmax")
            tmin = tmin_h if tmin_h is not None else p.get("tmin")
            serie.append({"fecha": dia.isoformat(), "fuente": "hoy", "tmax": tmax, "tmin": tmin,
                          "tmax_medida": tmax_h, "tmin_medida": tmin_h})
        else:
            serie.append({"fecha": dia.isoformat(), "fuente": "pronostico", "tmax": p.get("tmax"), "tmin": p.get("tmin")})

    def cumple(d, con_minima):
        if d["tmax"] is None or d["tmax"] < UMBRAL_TMAX:
            return False
        return not con_minima or (d["tmin"] is not None and d["tmin"] >= UMBRAL_TMIN)

    def medido(d, con_minima):
        if d["fuente"] == "medido":
            return True
        if d["fuente"] == "hoy":
            return (d.get("tmax_medida") is not None and d["tmax_medida"] >= UMBRAL_TMAX
                    and (not con_minima or (d.get("tmin_medida") is not None and d["tmin_medida"] >= UMBRAL_TMIN)))
        return False

    for con_minima, base in ((True, "ola_de_calor"), (False, "calor_en_maximas")):
        # Solo rachas que llegan a hoy o a los días que vienen: si hoy ya no hace calor
        # (medido o pronosticado), una racha que terminó ayer ya pasó y no se informa.
        for i in range(len(serie) - DIAS_SEGUIDOS + 1):
            tramo = serie[i:i + DIAS_SEGUIDOS]
            if date.fromisoformat(tramo[-1]["fecha"]) < hoy:
                continue
            if all(cumple(d, con_minima) for d in tramo):
                # ¿Ya hubo 3 días MEDIDOS seguidos que terminan ayer u hoy? Entonces está en curso.
                previos = [d for d in serie if date.fromisoformat(d["fecha"]) <= hoy]
                en_curso = any(all(cumple(d, con_minima) and medido(d, con_minima) for d in previos[j:j + DIAS_SEGUIDOS])
                               for j in range(len(previos) - DIAS_SEGUIDOS + 1)
                               if date.fromisoformat(previos[j + DIAS_SEGUIDOS - 1]["fecha"]) >= hoy - timedelta(days=1))
                todo_medido = all(medido(d, con_minima) for d in tramo)
                estado = base if (todo_medido or en_curso) else f"posible_{base}"
                return {"estado": estado, "nombre": NOMBRES[estado], "con_minima": con_minima,
                        "dias": tramo, "dias_pronosticados": [d["fecha"] for d in tramo if not medido(d, con_minima)],
                        "serie": serie}
    return {"estado": "sin_calor", "nombre": NOMBRES["sin_calor"], "dias": [], "dias_pronosticados": [], "serie": serie}


def texto(res: dict[str, Any]) -> str | None:
    if res.get("estado") in (None, "sin_calor"):
        return None
    dias = res["dias"]
    maxs = [d["tmax"] for d in dias if d["tmax"] is not None]
    t = f"{res['nombre']}: máximas de {round(min(maxs))} a {round(max(maxs))} °C"
    if res.get("con_minima"):
        mins = [d["tmin"] for d in dias if d["tmin"] is not None]
        t += f" y mínimas de {round(min(mins))} a {round(max(mins))} °C"
    t += f" (umbral del SMN para Bahía Blanca: {UMBRAL_TMAX:.1f} °C de máxima"
    t += f" y {UMBRAL_TMIN:.0f} °C de mínima)" if res.get("con_minima") else ")"
    if res.get("dias_pronosticados"):
        t += ". Incluye días pronosticados por el modelo europeo"
    return t + "."


def calcular(ahora: datetime, previo: dict | None, pedir=pedir_pronostico,
             historial: Path = HISTORIAL) -> dict[str, Any]:
    hoy = ahora.astimezone(ZONA).date()
    medidos = dias_medidos(leer_medido(historial), hoy)
    pron, pron_utc, motivo = None, None, None
    viejo = (previo or {}).get("pronostico") or {}
    try:
        edad = (ahora - datetime.fromisoformat(viejo["pedido_utc"])).total_seconds() / 60.0
    except (KeyError, TypeError, ValueError):
        edad = None
    if edad is not None and 0 <= edad < PRONOSTICO_CADA_MIN and viejo.get("dias"):
        pron, pron_utc = viejo["dias"], viejo["pedido_utc"]
    else:
        try:
            pron, pron_utc = pedir(), ahora.isoformat()
        except Exception as exc:  # sin pronóstico: se sigue con lo medido
            motivo = f"pronóstico no disponible: {type(exc).__name__}"
            if viejo.get("dias") and edad is not None and edad < 6 * 60:
                pron, pron_utc = viejo["dias"], viejo["pedido_utc"]
    res = evaluar(medidos, pron or [], hoy)
    return {
        "version": VERSION, "generado_utc": ahora.isoformat(), "hoy": hoy.isoformat(),
        "umbrales": {"tmax_c": UMBRAL_TMAX, "tmin_c": UMBRAL_TMIN, "dias_seguidos": DIAS_SEGUIDOS,
                     "fuente": "SMN, percentil 90 de octubre a marzo (1961-2010), Bahía Blanca"},
        "estado": res["estado"], "nombre": res["nombre"], "texto": texto(res),
        "dias": res["dias"], "dias_pronosticados": res["dias_pronosticados"], "serie": res["serie"],
        "pronostico": {"pedido_utc": pron_utc, "dias": pron or [], "motivo": motivo,
                       "fuente": "modelo europeo (ECMWF, Open-Meteo)"},
        "medido": {"fuente": "parte del aeropuerto (SMN, Bahía Blanca Aero)",
                   "dias": {d.isoformat(): v for d, v in sorted(medidos.items())[-7:]}},
    }


def main() -> int:
    try:
        previo = json.loads(SALIDA.read_text(encoding="utf-8")) if SALIDA.exists() else None
    except Exception:
        previo = None
    try:
        sal = calcular(datetime.now(timezone.utc), previo)
        SALIDA.write_text(json.dumps(sal, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        print(f"Calor: {sal['nombre']}" + (f" — {sal['texto']}" if sal["texto"] else ""))
    except Exception as exc:  # nunca corta el ciclo
        print(f"AVISO calor: {type(exc).__name__}: {exc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
