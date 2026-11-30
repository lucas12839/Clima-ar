#!/usr/bin/env python3
"""Ambiente del modelo europeo hora por hora en la zona de los 240 km (bloque 5,
30/11/2026). Corre en GitHub (acá no hay internet). Grilla de 0,5° con CAPE,
inhibición (CIN) e índice de elevación, del archivo de pronósticos de Open-Meteo
(el mismo modelo ECMWF que usa la producción). Guarda
herramientas/resultados/ambiente_historico.json para medir el aviso de formación.
"""
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

DESDE, HASTA = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("2026-11-20", "2026-11-30")
LATS = [round(-41.0 + 0.5 * i, 2) for i in range(10)]      # -41 a -36.5
LONS = [round(-65.0 + 0.5 * i, 2) for i in range(12)]      # -65 a -59.5
VARS = "cape,convective_inhibition,lifted_index"
URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
# El ECMWF de Open-Meteo no trae inhibición ni índice de elevación (vienen vacíos,
# también en producción). El GFS sí: se baja aparte para medir si sirve.
MODELO = sys.argv[3] if len(sys.argv) > 3 else "ecmwf_ifs025"
SALIDA = Path(__file__).resolve().parent / "resultados" / f"ambiente_historico_{MODELO}.json"

puntos = [(la, lo) for la in LATS for lo in LONS]
salida = {"desde": DESDE, "hasta": HASTA, "variables": VARS.split(","), "puntos": []}
for i in range(0, len(puntos), 20):
    grupo = puntos[i:i + 20]
    q = urllib.parse.urlencode({"latitude": ",".join(str(p[0]) for p in grupo),
                                "longitude": ",".join(str(p[1]) for p in grupo),
                                "hourly": VARS, "models": MODELO, "start_date": DESDE,
                                "end_date": HASTA, "timezone": "UTC"})
    for intento in range(4):
        try:
            with urllib.request.urlopen(f"{URL}?{q}", timeout=60) as r:
                datos = json.loads(r.read())
            break
        except Exception as exc:
            print("reintento", intento, exc, flush=True)
            time.sleep(5 * (intento + 1))
    else:
        sys.exit("no se pudo bajar")
    if isinstance(datos, dict):
        datos = [datos]
    for (la, lo), d in zip(grupo, datos):
        h = d.get("hourly") or {}
        salida["puntos"].append({"lat": la, "lon": lo, "tiempo": h.get("time"),
                                 **{v: h.get(v) for v in VARS.split(",")}})
    print(f"{len(salida['puntos'])}/{len(puntos)} puntos", flush=True)
SALIDA.parent.mkdir(parents=True, exist_ok=True)
SALIDA.write_text(json.dumps(salida, separators=(",", ":")), encoding="utf-8")
p0 = salida["puntos"][0]
print("ejemplo", p0["lat"], p0["lon"], [x for x in (p0["convective_inhibition"] or [])[:24]])
