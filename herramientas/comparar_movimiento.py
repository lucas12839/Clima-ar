#!/usr/bin/env python3
"""Bloque 6 (plan del 30/11/2026): ¿qué movimiento ubica mejor a cada tormenta?

Vuelve a correr días guardados imagen por imagen, como en producción (misma
copia aparte que herramientas/comparar_trayectorias.py): seguimiento ->
trayectorias. Para cada tormenta presente se predice dónde va a estar a 10, 20
y 30 min con varios movimientos, y se compara con dónde estuvo DE VERDAD esa
misma tormenta (mismo número del seguimiento) en la imagen de esa hora.

Movimientos que se comparan (todos con las mismas 3 imágenes y la misma forma
de avanzar a la tormenta por el campo):
- nuestro:  el de producción (Farnebäck de 3 imágenes con control de velocidad).
- lk:       Lucas-Kanade de pysteps.
- vet:      VET de pysteps (busca un campo suave que mejor lleva una imagen a la otra).
- propio:   la velocidad que el seguimiento midió para esa tormenta, constante.
- escala_F: nuestra trayectoria con la velocidad multiplicada por F (--escalas).
- mezcla_P: P % la velocidad propia de la tormenta + el resto el campo nuestro
            (solo si la tormenta lleva 3 imágenes o más en el seguimiento;
            si no, igual a "nuestro").

Uso: python herramientas/comparar_movimiento.py [--dias 20261119,20261120]
     [--desde-hora 0] [--horas 24] [--salida x.json] [--sin-vet]
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "herramientas"))
import comparar_trayectorias as ct  # noqa: E402

KM_PX = ct.KM_PX
HORIZONTES = (10, 20, 30)
MEZCLAS = (0.3, 0.5, 0.7)

DRIVER = r'''
import contextlib, io, json, math, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
sys.path.insert(0, "scripts"); sys.path.insert(0, ".")
import nowcast_capas as capas
import nowcast_capas_nucleo as nc
import nowcast_flujo_optico as nf
import trayectorias_capas as tc
frame, usar_vet, mezclas = sys.argv[1], sys.argv[2] == "1", [float(x) for x in sys.argv[3].split(",")]
radar_dt = datetime.strptime(frame, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
estado = json.loads(Path("data/radar/seguimiento/estado.json").read_text())
tracks = [t for t in tc.tracks_actuales(estado, radar_dt.isoformat()) if t.get("x") is not None]
obs = {str(t["track_id"]): [t["x"], t["y"]] for t in tracks}
salida = {"obs": obs, "metodos": {}, "segundos": {}}
actual = nf.cargar_dbz(nf.ACTUAL)
cfg = {**capas.CONFIG_DEFECTO, **capas.leer_json(capas.CONFIG)}
clutter = nc.cargar_clutter_total(actual.shape)
campo = nc.campo_limpio(actual, clutter)
t0 = time.time()
flujo = capas.movimiento(radar_dt, campo, actual, clutter, cfg)
salida["segundos"]["nuestro"] = time.time() - t0
if flujo is None or not tracks:
    print(json.dumps(salida)); sys.exit(0)

def trays(u, v):
    out = {}
    for t in tracks:
        r = tc.trayectoria(u, v, flujo["km_px"], t, radar_dt)
        out[str(t["track_id"])] = {str(h["minutos"]): [h["x"], h["y"]] for h in r["horizontes"]}
    return out

nuestro = trays(flujo["u"], flujo["v"])
salida["metodos"]["nuestro"] = nuestro
# Velocidad propia de cada tormenta (la que midió el seguimiento).
propio, mezcla = {}, {p: {} for p in mezclas}
for t in tracks:
    k = str(t["track_id"])
    vx, vy = t.get("velocidad_x_pixeles_min"), t.get("velocidad_y_pixeles_min")
    n_hist = len(t.get("historial") or [])
    if vx is None or vy is None:
        continue
    propio[k] = {str(h): [t["x"] + vx * h, t["y"] + vy * h] for h in (5, 10, 20, 30, 60)}
    for p in mezclas:
        if n_hist >= 3:
            mezcla[p][k] = {h: [p * propio[k][h][0] + (1 - p) * nuestro[k][h][0],
                                p * propio[k][h][1] + (1 - p) * nuestro[k][h][1]] for h in nuestro[k]}
        else:
            mezcla[p][k] = nuestro[k]
salida["metodos"]["propio"] = propio
# Misma trayectoria nuestra con la velocidad corregida (¿el campo es lento o rápido?).
for f in (0.9, 1.1, 1.2):
    esc = {}
    for t in tracks:
        k = str(t["track_id"])
        esc[k] = {h: [t["x"] + f * (xy[0] - t["x"]), t["y"] + f * (xy[1] - t["y"])] for h, xy in nuestro[k].items()}
    salida["metodos"][f"escala_{int(round(f * 100))}"] = esc
for p in mezclas:
    salida["metodos"][f"mezcla_{int(p * 100)}"] = mezcla[p]
tres = flujo.get("tres")
if tres is not None:
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        from pysteps import motion
    z3 = np.stack([np.nan_to_num(c) for c in tres]).astype(float)
    paso = float(flujo["intervalo_min"]) or 10.0
    t0 = time.time()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            V = motion.get_method("LK")(z3)
        salida["metodos"]["lk"] = trays((V[0] / paso).astype(np.float32), (V[1] / paso).astype(np.float32))
    except Exception as exc:
        salida["error_lk"] = str(exc)[:200]
    salida["segundos"]["lk"] = time.time() - t0
    if usar_vet:
        t0 = time.time()
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                V = motion.get_method("VET")(z3)
            salida["metodos"]["vet"] = trays((V[0] / paso).astype(np.float32), (V[1] / paso).astype(np.float32))
        except Exception as exc:
            salida["error_vet"] = str(exc)[:200]
        salida["segundos"]["vet"] = time.time() - t0
print(json.dumps(salida))
'''


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dias", default=ct.DIAS_DEFECTO)
    ap.add_argument("--desde-hora", type=int, default=15)
    ap.add_argument("--horas", type=int, default=12)
    ap.add_argument("--salida", default=None)
    ap.add_argument("--sin-vet", action="store_true")
    ap.add_argument("--escalas", action="store_true", help="probar también la velocidad x0,9 / x1,1 / x1,2")
    a = ap.parse_args(argv)
    metodos = ["nuestro", "lk", *([] if a.sin_vet else ["vet"]), "propio", *[f"mezcla_{int(p * 100)}" for p in MEZCLAS],
               *(["escala_90", "escala_110", "escala_120"] if a.escalas else [])]
    errores = {m: defaultdict(list) for m in metodos}
    segundos = defaultdict(list)
    for dia in a.dias.split(","):
        tmp = ct.preparar_copia()
        (tmp / "driver_mov.py").write_text(DRIVER, encoding="utf-8")
        radar = tmp / "data" / "radar"
        ini = datetime.strptime(dia, "%Y%m%d").replace(hour=a.desde_hora, tzinfo=timezone.utc)
        fin = ini + timedelta(hours=a.horas)
        frames = [p for p in sorted((ROOT / "data/radar/historico").glob("20*.png"))
                  if ini <= datetime.strptime(p.stem, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc) <= fin]
        pred = {m: {} for m in metodos}   # (track, hora objetivo, plazo) -> (x, y)
        n_ok = 0
        t_dia = time.time()
        for p in frames:
            t = datetime.strptime(p.stem, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
            shutil.copy(p, radar / "historico" / p.name)
            shutil.copy(p, radar / "actual.png")
            (radar / "radar_timestamp.txt").write_text(t.isoformat())
            try:
                ct.correr([sys.executable, "seguimiento_temporal.py"], tmp)
                r = json.loads(ct.correr([sys.executable, "driver_mov.py", p.stem, "0" if a.sin_vet else "1",
                                          ",".join(str(x) for x in MEZCLAS)], tmp).strip().splitlines()[-1])
            except Exception as exc:
                print(f"  {p.stem}: {exc}"[:200])
                continue
            n_ok += 1
            for k, s in r.get("segundos", {}).items():
                segundos[k].append(s)
            for metodo in metodos:
                for (tid, objetivo, plazo), (x, y) in list(pred[metodo].items()):
                    if abs((objetivo - t).total_seconds()) > 60:
                        continue
                    if tid in r["obs"]:
                        ox, oy = r["obs"][tid]
                        errores[metodo][plazo].append(math.hypot(ox - x, oy - y) * KM_PX)
                    del pred[metodo][(tid, objetivo, plazo)]
            # Comparación justa: solo tormentas con predicción de TODOS los métodos.
            ms = r.get("metodos") or {}
            if not all(m in ms for m in metodos):
                continue
            comunes = set.intersection(*(set(ms[m]) for m in metodos))
            for tid in comunes:
                for h in HORIZONTES:
                    obj = t + timedelta(minutes=h)
                    for m in metodos:
                        pred[m][(tid, obj, h)] = tuple(ms[m][tid][str(h)])
        print(f"{dia}: {n_ok}/{len(frames)} imágenes ({time.time() - t_dia:.0f} s)", flush=True)
        shutil.rmtree(tmp, ignore_errors=True)
    resumen = {"metodos": {}, "segundos_por_imagen": {k: round(statistics.mean(v), 2) for k, v in segundos.items()}}
    for metodo, por_plazo in errores.items():
        resumen["metodos"][metodo] = {}
        for h in HORIZONTES:
            e = por_plazo.get(h) or []
            if not e:
                continue
            resumen["metodos"][metodo][f"{h}_min"] = {
                "casos": len(e),
                "error_mediano_km": round(statistics.median(e), 2),
                "error_medio_km": round(statistics.mean(e), 2),
                "error_p75_km": round(sorted(e)[int(0.75 * (len(e) - 1))], 1),
                "dentro_5km_pct": round(100 * sum(x <= 5 for x in e) / len(e), 1),
                "dentro_10km_pct": round(100 * sum(x <= 10 for x in e) / len(e), 1),
            }
    print(json.dumps(resumen, ensure_ascii=False, indent=1))
    if a.salida:
        Path(a.salida).write_text(json.dumps(resumen, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
