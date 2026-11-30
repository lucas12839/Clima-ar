#!/usr/bin/env python3
"""Nubes (GOES-19) de los casos medidos del recolector (bloque 4). Corre en GitHub.

Para cada caso de herramientas/comparar_casos_recoleccion.py (lugar y ventana
horaria con lluvia medida) baja del archivo público de GOES-19 en AWS:

  - canal 13 (infrarrojo, cada 10 min): temperatura del tope de la nube más fría
    a 15 km o menos del lugar, cuánto se enfrió en 10 min (nube que crece) y
    qué parte de la zona estaba a -60 °C o menos (topes muy altos);
  - rayos GLM: cuántos cayeron a 20 km o menos, por cada 10 min, y el máximo.

Solo lee la zona de cada lugar (lectura parcial del archivo por internet).
Guarda herramientas/resultados/goes_casos.json. No toca main ni la producción.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "scripts", ROOT / "herramientas"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from comparar_casos_recoleccion import CASOS  # noqa: E402
from goes19 import geospatial as geo  # noqa: E402
from goes19 import glm_ventana as gv  # noqa: E402
from goes19.goes19_engine import PRODUCT_SPECS, _enrich_object_metadata, _list_candidate_objects  # noqa: E402

ARG = timezone(timedelta(hours=-3))
RADIO_NUBE_KM = 15.0
RADIO_RAYOS_KM = 20.0
VENTANA_PX = 14          # el canal 13 tiene ~2 km por píxel: +-28 km alrededor del lugar
SALIDA = ROOT / "herramientas" / "resultados" / "goes_casos.json"


def a_utc(texto: str) -> datetime:
    return datetime.strptime(texto, "%Y-%m-%d %H:%M").replace(tzinfo=ARG).astimezone(timezone.utc)


def horas(desde: datetime, hasta: datetime) -> list[datetime]:
    h = desde.replace(minute=0, second=0, microsecond=0)
    out = []
    while h <= hasta:
        out.append(h)
        h += timedelta(hours=1)
    return out


def leer_c13(meta: dict, puntos: list[dict]) -> dict:
    """Mínimo del tope (°C) y fracción <= -60 °C a 15 km de cada punto, en un barrido."""
    res = {}
    with geo.abrir_goes(meta["url"]) as ds:
        lam, req, rpol, h = geo.get_projection(ds)
        xs = np.asarray(ds["x"].values, dtype=np.float64)
        ys = np.asarray(ds["y"].values, dtype=np.float64)
        for p in puntos:
            x0, y0 = geo.geodetic_to_fixed_grid(p["lat"], p["lon"], lambda_0=lam, r_eq=req, r_pol=rpol, h=h)
            ix, iy = int(np.argmin(np.abs(xs - x0))), int(np.argmin(np.abs(ys - y0)))
            sx = slice(max(ix - VENTANA_PX, 0), ix + VENTANA_PX + 1)
            sy = slice(max(iy - VENTANA_PX, 0), iy + VENTANA_PX + 1)
            sub = ds["CMI"].isel(x=sx, y=sy)
            v = np.asarray(sub.values, dtype=np.float32) - 273.15
            xx, yy = np.meshgrid(xs[sx], ys[sy])
            lat, lon = geo.fixed_grid_to_latlon(xx, yy, lambda_0=lam, r_eq=req, r_pol=rpol, h=h)
            d = gv.distancia_km(p["lat"], p["lon"], lat, lon)
            zona = (d <= RADIO_NUBE_KM) & np.isfinite(v)
            if not zona.any():
                continue
            res[p["id"]] = (round(float(v[zona].min()), 1), round(float((v[zona] <= -60.0).mean()), 2))
    return res


def main() -> int:
    puntos = [{"id": c["id"], "lugar": c["lugar"], "lat": c["lat"], "lon": c["lon"],
               "desde": a_utc(c["desde"]), "hasta": a_utc(c["hasta"])} for c in CASOS]
    todas = sorted({h for p in puntos for h in horas(p["desde"], p["hasta"])})
    print(f"{len(puntos)} casos, {len(todas)} horas", flush=True)
    c13 = defaultdict(list)       # id -> [(hora, min °C, frac <= -60)]
    rayos = defaultdict(lambda: defaultdict(int))   # id -> {bloque de 10 min: rayos}
    prefijo, filtro = PRODUCT_SPECS["abi_c13"]
    centro = (float(np.mean([p["lat"] for p in puntos])), float(np.mean([p["lon"] for p in puntos])))
    radio = max(gv.distancia_km(centro[0], centro[1], p["lat"], p["lon"]) for p in puntos) + RADIO_RAYOS_KM + 5
    for hora in todas:
        activos = [p for p in puntos if p["desde"] - timedelta(minutes=20) <= hora + timedelta(hours=1)
                   and hora <= p["hasta"]]
        metas = [m for m in (_enrich_object_metadata(o) for o in _list_candidate_objects(prefijo, hora)) if m]
        metas = sorted((m for m in metas if filtro in m["key"]), key=lambda m: m["start_time_utc"])
        for m in metas:
            try:
                r = leer_c13(m, activos)
            except Exception as exc:
                print("  c13 error", m["key"][-30:], str(exc)[:120], flush=True)
                continue
            for pid, (vmin, frac) in r.items():
                c13[pid].append((m["start_time_utc"], vmin, frac))
        archivos = gv._elegir(gv._listar([hora]), hora, hora + timedelta(hours=1))
        for res in gv._bajar_y_leer(archivos, centro, radio):
            if not res["lat"].size:
                continue
            fin = res["fin"]
            bloque = fin.replace(minute=fin.minute - fin.minute % 10, second=0, microsecond=0)
            for p in activos:
                n = int((gv.distancia_km(p["lat"], p["lon"], res["lat"], res["lon"]) <= RADIO_RAYOS_KM).sum())
                if n:
                    rayos[p["id"]][bloque.isoformat()] += n
        print(f"  {hora:%d/%m %H} UTC: {len(metas)} barridos, {len(archivos)} archivos de rayos", flush=True)

    salida = []
    for p in puntos:
        serie = sorted(x for x in c13[p["id"]] if p["desde"].isoformat() <= x[0] <= p["hasta"].isoformat())
        enfr = 0.0
        for (t0, v0, _), (t1, v1, _) in zip(serie, serie[1:]):
            enfr = min(enfr, v1 - v0)   # más negativo = se enfrió más rápido
        r10 = rayos[p["id"]]
        dentro = {k: v for k, v in r10.items() if p["desde"].isoformat() <= k <= p["hasta"].isoformat()}
        salida.append({
            "id": p["id"], "lugar": p["lugar"],
            "barridos": len(serie),
            "tope_min_c": min((v for _, v, _ in serie), default=None),
            "max_frac_bajo_60": max((f for _, _, f in serie), default=None),
            "enfriamiento_max_c_10min": round(enfr, 1),
            "rayos_total": int(sum(dentro.values())),
            "rayos_max_10min": int(max(dentro.values(), default=0)),
            "rayos_por_minuto_max": round(max(dentro.values(), default=0) / 10.0, 1),
            "serie_c13": serie, "rayos_10min": dict(sorted(dentro.items())),
        })
        s = salida[-1]
        print(f"- {p['lugar']}: tope mín {s['tope_min_c']} °C, enfriamiento {s['enfriamiento_max_c_10min']} °C/10min, "
              f"rayos {s['rayos_total']} (máx {s['rayos_max_10min']} en 10 min), barridos {s['barridos']}", flush=True)
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    SALIDA.write_text(json.dumps(salida, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
