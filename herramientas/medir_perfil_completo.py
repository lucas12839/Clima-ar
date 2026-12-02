#!/usr/bin/env python3
"""¿Sirve el perfil completo del modelo (hasta 200 hPa, ~12 km)? (plan 2, 02/12/2026)

Hasta hoy ClimaAR pedía al modelo europeo solo hasta 500 hPa (~5,5 km): con eso no se puede
calcular la energía completa para tormentas (CAPE) ni hasta dónde puede subir una tormenta
(nivel de equilibrio). Esta herramienta lo mide con casos reales, en GitHub (necesita red):

1. Verifica que la API del modelo (Open-Meteo /v1/ecmwf) tenga las variables nuevas.
2. Baja los pronósticos viejos (Open-Meteo, pronósticos históricos del ECMWF) de cada nube en
   formación del 20/11 en adelante y calcula, con scripts/ambiente_corregido.py:
   CAPE y CIN de la burbuja de superficie (modelo, y con el aeropuerto si está a 40 km),
   nivel de equilibrio y viento de 0 a 6 km.
   Acierto: el estricto de herramientas/verificar_formacion.py (eco de tormenta nuevo en la
   misma nube). Se compara con la regla de hoy (CAPE del modelo >= 500).
3. Tormentas del radar (data/goes19/historial): altura del tope que mide GOES-19 (NOAA)
   contra el nivel de equilibrio: ¿el tope que ya pasó el nivel de equilibrio (corriente
   ascendente muy fuerte) anticipa un núcleo de 55 dBZ o que crezca en los 30 min siguientes?

Uso: python herramientas/medir_perfil_completo.py --salida resultado.md
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "scripts"))
sys.path.insert(0, str(BASE / "herramientas"))
import ambiente_corregido as ac  # noqa: E402

NIVELES = (1000, 925, 850, 700, 600, 500, 400, 300, 250, 200)
VARIABLES = (["temperature_2m", "dew_point_2m", "surface_pressure", "cape", "wind_speed_10m", "wind_direction_10m"]
             + [f"temperature_{p}hPa" for p in NIVELES]
             + [f"relative_humidity_{p}hPa" for p in NIVELES]
             + [f"geopotential_height_{p}hPa" for p in NIVELES]
             + [f"wind_speed_{p}hPa" for p in NIVELES]
             + [f"wind_direction_{p}hPa" for p in NIVELES])
API_VIVO = "https://api.open-meteo.com/v1/ecmwf"
API_HIST = "https://historical-forecast-api.open-meteo.com/v1/forecast"
AERO = (-38.7248, -62.1693)
HISTORIAL_CSV = BASE / "data" / "ia" / "historial_meteorologico.csv"


def verificar_api() -> tuple[list[str], list[str]]:
    ok, faltan = [], []
    r = requests.get(API_VIVO, params={"latitude": -38.72, "longitude": -62.27, "hourly": ",".join(VARIABLES),
                                       "forecast_hours": 2, "timezone": "UTC", "wind_speed_unit": "kmh"}, timeout=30)
    if r.status_code != 200:
        # Una variable desconocida hace fallar todo el pedido: se prueban de a una.
        for v in VARIABLES:
            rr = requests.get(API_VIVO, params={"latitude": -38.72, "longitude": -62.27, "hourly": v,
                                                "forecast_hours": 2, "timezone": "UTC"}, timeout=30)
            vals = (rr.json().get("hourly") or {}).get(v) if rr.status_code == 200 else None
            (ok if vals and any(x is not None for x in vals) else faltan).append(v)
            time.sleep(0.2)
        return ok, faltan
    h = r.json().get("hourly") or {}
    for v in VARIABLES:
        (ok if h.get(v) and any(x is not None for x in h[v]) else faltan).append(v)
    return ok, faltan


def bajar_historico(puntos: list[tuple[float, float]], desde: str, hasta: str, variables: list[str]) -> dict:
    """{(lat, lon): {"elev": m, "horas": {iso: {var: valor}}}} con los pronósticos guardados del ECMWF."""
    salida = {}
    for i in range(0, len(puntos), 10):
        grupo = puntos[i:i + 10]
        for intento in range(3):
            try:
                r = requests.get(API_HIST, params={
                    "latitude": ",".join(str(a) for a, _ in grupo), "longitude": ",".join(str(b) for _, b in grupo),
                    "hourly": ",".join(variables), "start_date": desde, "end_date": hasta, "timezone": "UTC",
                    "models": "ecmwf_ifs025", "wind_speed_unit": "kmh"}, timeout=90)
                r.raise_for_status()
                break
            except Exception as exc:
                print(f"reintento {intento}: {exc}"[:200])
                time.sleep(5)
        else:
            continue
        datos = r.json()
        datos = datos if isinstance(datos, list) else [datos]
        for (la, lo), d in zip(grupo, datos):
            h = d.get("hourly") or {}
            horas = {}
            for k, t in enumerate(h.get("time") or []):
                horas[t] = {v: (h.get(v) or [None] * (k + 1))[k] for v in variables}
            salida[(la, lo)] = {"elev": d.get("elevation"), "horas": horas}
        time.sleep(1)
    return salida


def redondear(la, lo):
    return round(round(la * 4) / 4, 2), round(round(lo * 4) / 4, 2)


def registro(hist, la, lo, t):
    p = hist.get(redondear(la, lo))
    if not p:
        return None, None
    hora = (t + timedelta(minutes=30)).replace(minute=0, second=0, microsecond=0)
    return p["horas"].get(hora.strftime("%Y-%m-%dT%H:%M")), p.get("elev")


def aeropuerto(t: datetime) -> tuple[float, float] | None:
    """Temperatura y rocío del parte del aeropuerto más cercano a t (60 min)."""
    mejor = None
    with HISTORIAL_CSV.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            try:
                h = datetime.fromisoformat(r["timestamp_utc"])
                d = abs((h - t).total_seconds())
                if d <= 3600 and (mejor is None or d < mejor[0]):
                    mejor = (d, float(r["sazb_temperatura_c"]), float(r["sazb_punto_rocio_c"]))
            except (KeyError, ValueError, TypeError):
                continue
    return (mejor[1], mejor[2]) if mejor else None


def ambiente(r, elev, t_sup=None, td_sup=None):
    if not r:
        return {}
    perfil = ac.perfil_de_registro(r)
    t = t_sup if t_sup is not None else ac.numero(r.get("temperature_2m"))
    td = td_sup if td_sup is not None else ac.numero(r.get("dew_point_2m"))
    b = ac.burbuja_completa(t, td, ac.numero(r.get("surface_pressure")), perfil, elev) or {}
    return {**b, "ciz_0_6": ac.cizalladura_0_6({**r, "elevacion_m": elev})}


def tabla(titulo, filas, casos, campo="acierto"):
    lineas = [f"\n### {titulo}\n", "| Regla | Casos | Acierto | Mitad 1 | Mitad 2 |", "| --- | --- | --- | --- | --- |"]
    dias = sorted({c["t"][:10] for c in casos})
    mitad = dias[len(dias) // 2] if dias else ""
    for nombre, f in filas:
        sel = [c for c in casos if f(c)]
        if not sel:
            lineas.append(f"| {nombre} | 0 | - | - | - |")
            continue
        pc = lambda xs: f"{round(100 * sum(c[campo] for c in xs) / len(xs))} % de {len(xs)}" if xs else "-"
        lineas.append(f"| {nombre} | {len(sel)} | {round(100 * sum(c[campo] for c in sel) / len(sel))} % "
                      f"| {pc([c for c in sel if c['t'][:10] < mitad])} | {pc([c for c in sel if c['t'][:10] >= mitad])} |")
    return "\n".join(lineas)


def main(argv=None) -> int:
    a = argparse.ArgumentParser()
    a.add_argument("--salida", default="resultado_perfil.md")
    a.add_argument("--desde", default="2026-11-20")
    a.add_argument("--solo-formacion", action="store_true")
    args = a.parse_args(argv)
    md = ["## Perfil completo del modelo: medición (02/12/2026)\n"]
    ok, faltan = verificar_api()
    md.append(f"**API /v1/ecmwf:** {len(ok)} variables con datos; faltan: {', '.join(faltan) or 'ninguna'}.\n")
    variables = [v for v in VARIABLES if v not in faltan] or VARIABLES

    import verificar_formacion as vf
    from medir_ambiente_formacion import base
    radar = vf.Radar()
    form = []
    for lista in vf.cargar_seguimientos(args.desde).values():
        lista.sort(key=lambda x: x[0])
        idx = next((i for i, (_, o) in enumerate(lista) if base(o)), None)
        if idx is None:
            continue
        r = vf.resultado(radar, lista, idx)
        if r is None:
            continue
        t, o = lista[idx]
        form.append({"t": t, "lat": o["lat"], "lon": o["lon"], "acierto": r[0], "cape_reg": o.get("cape")})

    # Tormentas del radar con altura del tope (GOES-19, NOAA) y qué pasó después.
    tormentas = []
    por_track = {}
    for f in sorted((BASE / "data/goes19/historial").glob("*.jsonl*")):
        abrir = gzip.open if f.suffix == ".gz" else open
        with abrir(f, "rt", encoding="utf-8") as fh:
            for linea in fh:
                try:
                    rr = json.loads(linea)
                except ValueError:
                    continue
                t = datetime.fromisoformat(rr["frame_radar_utc"].replace("Z", "+00:00"))
                for s in rr.get("tormentas") or []:
                    por_track.setdefault(str(s["track_id"]), []).append((t, s))
    for serie in por_track.values():
        serie.sort(key=lambda x: x[0])
        for i, (t, s) in enumerate(serie):
            if i % 2 or s.get("altura_max_km") is None or s.get("dbz_max") is None:
                continue          # una de cada dos imágenes alcanza (no se repite el mismo caso)
            fut = [x["dbz_max"] for tt, x in serie[i + 1:] if (tt - t).total_seconds() <= 1800 and x.get("dbz_max") is not None]
            tormentas.append({"t": t, "lat": s["lat"], "lon": s["lon"], "alt": s["altura_max_km"],
                              "dbz": s["dbz_max"], "nucleo55": s["dbz_max"] < 55 and bool(fut) and max(fut) >= 55,
                              "crece": bool(fut) and max(fut) >= s["dbz_max"] + 5, "con_futuro": bool(fut)})

    puntos = sorted({redondear(c["lat"], c["lon"]) for c in form + ([] if args.solo_formacion else tormentas)})
    hasta = (datetime.now(timezone.utc) - timedelta(days=1)).strftime("%Y-%m-%d")
    print(f"{len(form)} nubes en formación, {len(tormentas)} pasos de tormenta, {len(puntos)} puntos")
    hist = bajar_historico(puntos, args.desde, hasta, variables)
    md.append(f"Pronósticos viejos bajados: {len(hist)} de {len(puntos)} puntos.\n")

    for c in form:
        r, elev = registro(hist, c["lat"], c["lon"], c["t"])
        c.update({f"m_{k}": v for k, v in ambiente(r, elev).items()})
        c["m_ie"] = ac.indice_elevacion(ac.numero((r or {}).get("temperature_2m")), ac.numero((r or {}).get("dew_point_2m")),
                                        ac.numero((r or {}).get("surface_pressure")), ac.numero((r or {}).get("temperature_500hPa")))
        c["cape_modelo"] = ac.numero((r or {}).get("cape")) if r else None
        if ac.dist_km(c["lat"], c["lon"], *AERO) <= 40:
            aer = aeropuerto(c["t"])
            if aer and r:
                c.update({f"a_{k}": v for k, v in ambiente(r, elev, *aer).items()})
        c["t"] = c["t"].isoformat()
    n = lambda v: v if v is not None else -9e9
    filas = [
        ("Base (eco débil o rayos + tope <= -20 °C)", lambda c: True),
        ("Regla de hoy: CAPE del modelo >= 500 (guardada)", lambda c: (c["cape_reg"] or 0) >= 500),
        ("CAPE perfil completo >= 250", lambda c: n(c.get("m_cape")) >= 250),
        ("CAPE perfil completo >= 500", lambda c: n(c.get("m_cape")) >= 500),
        ("CAPE perfil completo >= 1000", lambda c: n(c.get("m_cape")) >= 1000),
        ("CAPE perfil completo < 250", lambda c: c.get("m_cape") is not None and c["m_cape"] < 250),
        ("CAPE >= 500 y CIN > -50 (poca tapa)", lambda c: n(c.get("m_cape")) >= 500 and n(c.get("m_cin")) > -50),
        ("CAPE >= 500 y CIN <= -50 (con tapa)", lambda c: n(c.get("m_cape")) >= 500 and c.get("m_cin") is not None and c["m_cin"] <= -50),
        ("Nivel de equilibrio >= 10 km", lambda c: n(c.get("m_z_el_km")) >= 10 or (c.get("m_p_el_hpa") or 999) <= 250),
        ("INMINENTE de hoy (aprox.): CAPE modelo >= 500 e índice <= -2", lambda c: (c["cape_reg"] or 0) >= 500 and n(-(c.get("m_ie") if c.get("m_ie") is not None else 9e9)) >= 2),
        ("PROBABLE de hoy (aprox.): CAPE modelo >= 500 e índice > -2", lambda c: (c["cape_reg"] or 0) >= 500 and (c.get("m_ie") is None or c["m_ie"] > -2)),
        ("CAPE completo >= 1000 e índice <= -2", lambda c: n(c.get("m_cape")) >= 1000 and c.get("m_ie") is not None and c["m_ie"] <= -2),
        ("CAPE modelo >= 500 y (índice <= -2 o CAPE completo >= 1000)", lambda c: (c["cape_reg"] or 0) >= 500 and ((c.get("m_ie") is not None and c["m_ie"] <= -2) or n(c.get("m_cape")) >= 1000)),
        ("CAPE modelo >= 500 y CAPE completo < 1000 e índice > -2", lambda c: (c["cape_reg"] or 0) >= 500 and n(c.get("m_cape")) < 1000 and (c.get("m_ie") is None or c["m_ie"] > -2)),
        ("CAPE completo 500 a 1000", lambda c: 500 <= n(c.get("m_cape")) < 1000),
        ("CAPE completo >= 1000 o nivel de equilibrio >= 11 km", lambda c: n(c.get("m_cape")) >= 1000 or n(c.get("m_z_el_km")) >= 11 or (c.get("m_p_el_hpa") or 999) <= 220),
        ("CAPE modelo < 500 y CAPE completo >= 500", lambda c: (c["cape_reg"] or 0) < 500 and n(c.get("m_cape")) >= 500),
        ("Viento 0-6 km >= 40 km/h", lambda c: n(c.get("m_ciz_0_6")) >= 40),
        ("Con el aeropuerto (40 km): CAPE >= 500", lambda c: n(c.get("a_cape")) >= 500),
        ("Con el aeropuerto (40 km): CAPE < 500", lambda c: c.get("a_cape") is not None and c["a_cape"] < 500),
    ]
    md.append(tabla("Nubes en formación (acierto estricto: eco de tormenta nuevo en la misma nube)", filas, form))
    Path("casos_formacion_perfil.json").write_text(json.dumps(form, ensure_ascii=False, default=str), encoding="utf-8")
    if args.solo_formacion:
        Path(args.salida).write_text("\n".join(md) + "\n", encoding="utf-8")
        print("\n".join(md))
        return 0

    for c in tormentas:
        r, elev = registro(hist, c["lat"], c["lon"], c["t"])
        amb = ambiente(r, elev)
        z_el = amb.get("z_el_km")
        c["sobre_el"] = None if z_el is None else c["alt"] - z_el
        c["ciz"] = amb.get("ciz_0_6")
        c["t"] = c["t"].isoformat()
    tor = [c for c in tormentas if c["con_futuro"]]
    filas_t = [
        ("Todas (con radar después)", lambda c: True),
        ("Tope 1 km o más SOBRE el nivel de equilibrio", lambda c: c["sobre_el"] is not None and c["sobre_el"] >= 1),
        ("Tope cerca del nivel de equilibrio (-1 a +1 km)", lambda c: c["sobre_el"] is not None and -1 < c["sobre_el"] < 1),
        ("Tope 2 km o más DEBAJO (puede crecer)", lambda c: c["sobre_el"] is not None and c["sobre_el"] <= -2),
        ("Viento 0-6 km >= 50 km/h", lambda c: n(c["ciz"]) >= 50),
        ("Viento 0-6 km < 30 km/h", lambda c: c["ciz"] is not None and c["ciz"] < 30),
    ]
    md.append(tabla("Tormentas del radar: núcleo nuevo de 55 dBZ en 30 min", filas_t,
                    [c for c in tor if c["dbz"] < 55], "nucleo55"))
    md.append(tabla("Tormentas del radar: el núcleo sube 5 dBZ en 30 min", filas_t, tor, "crece"))
    Path(args.salida).write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
