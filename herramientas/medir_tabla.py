#!/usr/bin/env python3
"""Bloque 3 del plan de trabajo 2 (01/12/2026): medir lo que decía "sin medir".

1. Seguimiento (data/goes19/historial: cada tormenta en cada imagen con su
   número, posición, radio, movimiento y dBZ máximo):
   - número cambiado: una tormenta deja de aparecer y en la imagen siguiente
     aparece un número NUEVO donde ella tendría que estar (su posición movida
     con su propio movimiento, a su radio + 10 km o menos);
   - unida a otra: deja de aparecer y en su lugar hay otra tormenta que ya
     existía (el seguimiento junta las que se tocan; no es un error);
   - tormenta perdida: una tormenta fuerte (26,19 dBZ o más, escala corregida)
     deja de aparecer y no hay ninguna tormenta en su lugar.
   Solo entre imágenes seguidas (10 a 20 min).
2. Modelo contra lo que pasó (data/ia/historial_meteorologico.csv): el
   pronóstico europeo del momento en Bahía Blanca contra el informe del
   aeropuerto (SAZB, medido): temperatura, punto de rocío y viento.

Uso: python herramientas/medir_tabla.py [--salida data/ia/medidor/tabla.json]
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "scripts"))
from decodificador_rma10_dbz import escala_vieja_a_dbz  # noqa: E402

HIST_GOES = BASE / "data" / "goes19" / "historial"
HIST_METEO = BASE / "data" / "ia" / "historial_meteorologico.csv"
SALIDA = BASE / "data" / "ia" / "medidor" / "tabla.json"
# La escala de dBZ se corrigió en main el 01/12/2026 a las 04:35 UTC (#147):
# lo guardado antes está en la escala vieja.
ESCALA_CORREGIDA_DESDE = datetime(2026, 12, 1, 4, 35, tzinfo=timezone.utc)
FUERTE_DBZ = 26.19
MARGEN_KM = 10.0
GAP_MIN, GAP_MAX = 5.0, 20.0


def parse(t):
    try:
        return datetime.fromisoformat(str(t).replace("Z", "+00:00")).astimezone(timezone.utc)
    except ValueError:
        return None


def km(lat1, lon1, lat2, lon2):
    dy = (lat2 - lat1) * 110.574
    dx = (lon2 - lon1) * 111.320 * math.cos(math.radians((lat1 + lat2) / 2))
    return math.hypot(dx, dy)


def imagenes() -> list[tuple[datetime, dict]]:
    salida = {}
    for f in sorted(HIST_GOES.glob("*.jsonl*")):
        abrir = gzip.open if f.suffix == ".gz" else open
        with abrir(f, "rt", encoding="utf-8") as h:
            for linea in h:
                try:
                    r = json.loads(linea)
                except ValueError:
                    continue
                t = parse(r.get("frame_radar_utc"))
                if t is None:
                    continue
                tormentas = {}
                for s in r.get("tormentas") or []:
                    if s.get("track_id") is None or s.get("lat") is None:
                        continue
                    d = s.get("dbz_max")
                    if d is not None and t < ESCALA_CORREGIDA_DESDE:
                        d = escala_vieja_a_dbz(float(d))
                    tormentas[s["track_id"]] = {**s, "dbz_max": d}
                salida[t] = tormentas      # la última línea de una imagen manda
    return sorted(salida.items())


def seguimiento() -> dict:
    frames = imagenes()
    vistos: set = set()
    transiciones = terminan = cambiados = perdidas_fuertes = siguen = unidas = 0
    ejemplos = []
    for (t0, a), (t1, b) in zip(frames, frames[1:]):
        vistos |= set(a)
        gap = (t1 - t0).total_seconds() / 60.0
        if not GAP_MIN <= gap <= GAP_MAX:
            continue
        nuevos = {k: v for k, v in b.items() if k not in vistos}
        for k, s in a.items():
            transiciones += 1
            if k in b:
                siguen += 1
                continue
            terminan += 1
            lat = s["lat"] + (s.get("mov_norte_km_min") or 0.0) * gap / 110.574
            lon = s["lon"] + (s.get("mov_este_km_min") or 0.0) * gap / (111.320 * math.cos(math.radians(s["lat"])))
            cerca = [n for n in nuevos.values()
                     if km(lat, lon, n["lat"], n["lon"]) <= (s.get("radio_km") or 0.0) + MARGEN_KM]
            if cerca:
                cambiados += 1
                if len(ejemplos) < 15:
                    ejemplos.append({"imagen_utc": t1.isoformat(), "antes": k, "despues": cerca[0]["track_id"]})
                continue
            # Unida a otra tormenta que ya existía (el seguimiento junta las que se tocan).
            if any(km(lat, lon, n["lat"], n["lon"]) <= (s.get("radio_km") or 0.0) + (n.get("radio_km") or 0.0) + MARGEN_KM
                   for kk, n in b.items() if kk not in nuevos):
                unidas += 1
            elif (s.get("dbz_max") or 0.0) >= FUERTE_DBZ:
                perdidas_fuertes += 1
    return {
        "imagenes": len(frames),
        "desde_utc": frames[0][0].isoformat() if frames else None,
        "hasta_utc": frames[-1][0].isoformat() if frames else None,
        "tormenta_imagen_siguiente": transiciones,
        "siguen_con_su_numero_pct": round(100.0 * siguen / transiciones, 1) if transiciones else None,
        "numero_cambiado": cambiados,
        "numero_cambiado_pct": round(100.0 * cambiados / transiciones, 2) if transiciones else None,
        "fuertes_perdidas": perdidas_fuertes,
        "fuertes_perdidas_pct": round(100.0 * perdidas_fuertes / transiciones, 2) if transiciones else None,
        "unidas_a_otra": unidas,
        "terminan_debiles_sin_nada_cerca": terminan - cambiados - perdidas_fuertes - unidas,
        "criterio": f"posición movida con su movimiento, radio + {MARGEN_KM:g} km; fuerte = {FUERTE_DBZ} dBZ "
                    "(escala corregida); imágenes seguidas de 5 a 20 min",
        "ejemplos_numero_cambiado": ejemplos,
    }


def num(v):
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def modelo() -> dict:
    pares = {"temperatura_c": [], "punto_rocio_c": [], "viento_kmh": []}
    vistos = set()
    with HIST_METEO.open(encoding="utf-8") as h:
        for r in csv.DictReader(h):
            # Un informe del aeropuerto por hora: no contar el mismo dos veces.
            clave = (r.get("timestamp_utc", "")[:13], r.get("sazb_temperatura_c"), r.get("sazb_viento_kt"))
            if clave in vistos:
                continue
            vistos.add(clave)
            for k, mod, obs, f in (("temperatura_c", "ecmwf_temperatura_2m", "sazb_temperatura_c", 1.0),
                                   ("punto_rocio_c", "ecmwf_punto_rocio_2m", "sazb_punto_rocio_c", 1.0),
                                   ("viento_kmh", "ecmwf_viento_10m", "sazb_viento_kt", 1.852)):
                m, o = num(r.get(mod)), num(r.get(obs))
                if m is not None and o is not None:
                    pares[k].append((m, o * f))
    salida = {}
    for k, ps in pares.items():
        if not ps:
            continue
        err = [m - o for m, o in ps]
        salida[k] = {"casos": len(ps), "sesgo": round(statistics.mean(err), 2),
                     "error_medio_absoluto": round(statistics.mean(abs(e) for e in err), 2),
                     "error_p90_absoluto": round(sorted(abs(e) for e in err)[int(len(err) * 0.9)], 2)}
    salida["nota"] = ("Pronóstico europeo (Open-Meteo) del momento en Bahía Blanca contra el informe del aeropuerto "
                      "SAZB. Sesgo = modelo - medido.")
    return salida


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", default=str(SALIDA))
    args = ap.parse_args(argv)
    res = {"version": "1.0.0", "generado_utc": datetime.now(timezone.utc).isoformat(),
           "seguimiento": seguimiento(), "modelo_contra_medido": modelo()}
    out = Path(args.salida)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    s = res["seguimiento"]
    print(f"Seguimiento: {s['tormenta_imagen_siguiente']} pasos | siguen {s['siguen_con_su_numero_pct']} % | "
          f"número cambiado {s['numero_cambiado']} ({s['numero_cambiado_pct']} %) | "
          f"fuertes perdidas {s['fuertes_perdidas']} ({s['fuertes_perdidas_pct']} %)")
    for k, v in res["modelo_contra_medido"].items():
        if isinstance(v, dict):
            print(f"Modelo {k}: {v['casos']} casos, sesgo {v['sesgo']}, error medio {v['error_medio_absoluto']}, "
                  f"p90 {v['error_p90_absoluto']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
