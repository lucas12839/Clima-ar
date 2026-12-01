#!/usr/bin/env python3
"""Error real del movimiento, por tipo de tormenta (plan de trabajo 2, bloque 5).

Vuelve a correr días guardados imagen por imagen, como en producción (misma
copia aparte que herramientas/comparar_trayectorias.py): seguimiento ->
movimiento de producción (nowcast_capas.movimiento + trayectorias_capas). Cada
posición pronosticada de una tormenta a 10, 20 y 30 min se compara con dónde
estuvo DE VERDAD esa misma tormenta (mismo número) en la imagen de esa hora.

El error se separa por lo que se sabe de la tormenta en el momento del aviso:
- tamaño: chica (menos de 60 píxeles, ~50 km²), mediana (60 a 250) o grande;
- edad: cuántas imágenes lleva en el seguimiento (1-2, 3-5, 6 o más);
- distancia al radar (hasta 100 km o más lejos).

Lo que sale (data/ia/medidor/error_movimiento.json) es el error mediano y el
del 80 % de los casos para cada plazo y tipo. Lo usa el aviso de llegada
(bloque 6) para decir la hora con su margen real.

Uso: python herramientas/medir_error_movimiento.py [--dias 20261120,20261128]
     [--desde-hora 0] [--horas 24] [--procesos 2] [--salida data/ia/medidor/error_movimiento.json]
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "herramientas"))
import comparar_trayectorias as ct  # noqa: E402

KM_PX = ct.KM_PX
HORIZONTES = (10, 20, 30)
DIAS_DEFECTO = "20261101,20261103,20261105,20261112,20261113,20261120,20261127,20261128,20261130"
SALIDA = ROOT / "data" / "ia" / "medidor" / "error_movimiento.json"
RADAR_PX = 255.5

DRIVER = r'''
import json, sys
from datetime import datetime, timezone
from pathlib import Path
sys.path.insert(0, "scripts"); sys.path.insert(0, ".")
import nowcast_capas as capas
import nowcast_capas_nucleo as nc
import nowcast_flujo_optico as nf
import trayectorias_capas as tc
frame = sys.argv[1]
radar_dt = datetime.strptime(frame, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
estado = json.loads(Path("data/radar/seguimiento/estado.json").read_text())
tracks = [t for t in tc.tracks_actuales(estado, radar_dt.isoformat()) if t.get("x") is not None]
salida = {"obs": {str(t["track_id"]): [t["x"], t["y"]] for t in tracks}, "pred": {}}
actual = nf.cargar_dbz(nf.ACTUAL)
cfg = {**capas.CONFIG_DEFECTO, **capas.leer_json(capas.CONFIG)}
clutter = nc.cargar_clutter_total(actual.shape)
flujo = capas.movimiento(radar_dt, nc.campo_limpio(actual, clutter), actual, clutter, cfg)
if flujo is not None:
    for t in tracks:
        r = tc.trayectoria(flujo["u"], flujo["v"], flujo["km_px"], t, radar_dt)
        salida["pred"][str(t["track_id"])] = {
            "pos": {str(h["minutos"]): [h["x"], h["y"]] for h in r["horizontes"]},
            "pixeles": t.get("pixeles"),
            "edad": len(t.get("historial") or []),
            "intensidad": t.get("intensidad"),
        }
print(json.dumps(salida))
'''


def clase_tamano(px: float | None) -> str:
    px = px or 0
    return "chica" if px < 60 else "mediana" if px <= 250 else "grande"


def clase_edad(n: int) -> str:
    return "1-2 imagenes" if n <= 2 else "3-5 imagenes" if n <= 5 else "6 o mas"


def clase_distancia(x: float, y: float) -> str:
    return "hasta 100 km" if math.hypot(x - RADAR_PX, y - RADAR_PX) * KM_PX <= 100 else "mas de 100 km"


def correr_dia(dia: str, desde_hora: int, horas: int) -> list[dict]:
    """Casos (plazo, error y tipo de tormenta) de un día."""
    tmp = ct.preparar_copia()
    (tmp / "driver_err.py").write_text(DRIVER, encoding="utf-8")
    radar = tmp / "data" / "radar"
    ini = datetime.strptime(dia, "%Y%m%d").replace(hour=desde_hora, tzinfo=timezone.utc)
    fin = ini + timedelta(hours=horas)
    frames = [p for p in sorted((ROOT / "data/radar/historico").glob("20*.png"))
              if ini <= datetime.strptime(p.stem, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc) <= fin]
    pendientes: dict[tuple, dict] = {}   # (track, hora objetivo, plazo) -> pronóstico
    casos = []
    for p in frames:
        t = datetime.strptime(p.stem, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
        shutil.copy(p, radar / "historico" / p.name)
        shutil.copy(p, radar / "actual.png")
        (radar / "radar_timestamp.txt").write_text(t.isoformat())
        try:
            ct.correr([sys.executable, "seguimiento_temporal.py"], tmp)
            r = json.loads(ct.correr([sys.executable, "driver_err.py", p.stem], tmp).strip().splitlines()[-1])
        except Exception as exc:  # una imagen rota no corta el día
            print(f"  {p.stem}: {exc}"[:200], flush=True)
            continue
        for clave in [k for k in pendientes if abs((k[1] - t).total_seconds()) <= 60]:
            pred = pendientes.pop(clave)
            if clave[0] in r["obs"]:
                ox, oy = r["obs"][clave[0]]
                casos.append({**pred, "error_km": round(math.hypot(ox - pred["x"], oy - pred["y"]) * KM_PX, 2)})
        for clave in [k for k in pendientes if k[1] < t]:
            del pendientes[clave]
        for tid, info in (r.get("pred") or {}).items():
            x0, y0 = r["obs"][tid]
            for h in HORIZONTES:
                xy = info["pos"].get(str(h))
                if xy is None:
                    continue
                pendientes[(tid, t + timedelta(minutes=h), h)] = {
                    "plazo": h, "x": xy[0], "y": xy[1], "dia": dia,
                    "tamano": clase_tamano(info.get("pixeles")), "edad": clase_edad(info.get("edad") or 0),
                    "distancia": clase_distancia(x0, y0),
                }
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"{dia}: {len(frames)} imágenes, {len(casos)} casos", flush=True)
    return casos


def percentil(v: list[float], q: float) -> float | None:
    if not v:
        return None
    v = sorted(v)
    i = (len(v) - 1) * q
    a, b = int(math.floor(i)), int(math.ceil(i))
    return round(v[a] + (v[b] - v[a]) * (i - a), 1)


def resumir(casos: list[dict]) -> dict:
    def bloque(sub):
        out = {}
        for h in HORIZONTES:
            e = [c["error_km"] for c in sub if c["plazo"] == h]
            if e:
                out[f"{h}_min"] = {"casos": len(e), "mediana_km": percentil(e, 0.5), "p80_km": percentil(e, 0.8)}
        return out

    res = {"todas": bloque(casos), "por_tipo": {}}
    for campo in ("tamano", "edad", "distancia"):
        grupos = defaultdict(list)
        for c in casos:
            grupos[c[campo]].append(c)
        res["por_tipo"][campo] = {k: bloque(v) for k, v in sorted(grupos.items())}
    combinados = defaultdict(list)
    for c in casos:
        combinados[f"{c['tamano']}|{c['edad']}"].append(c)
    res["por_tamano_y_edad"] = {k: bloque(v) for k, v in sorted(combinados.items())}
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dias", default=DIAS_DEFECTO)
    ap.add_argument("--desde-hora", type=int, default=0)
    ap.add_argument("--horas", type=int, default=24)
    ap.add_argument("--procesos", type=int, default=2)
    ap.add_argument("--salida", default=str(SALIDA))
    ap.add_argument("--casos", default=None, help="guardar también cada caso (para analizar)")
    a = ap.parse_args(argv)
    t0 = time.time()
    dias = a.dias.split(",")
    with ProcessPoolExecutor(max_workers=max(1, a.procesos)) as ex:
        partes = list(ex.map(correr_dia, dias, [a.desde_hora] * len(dias), [a.horas] * len(dias)))
    casos = [c for p in partes for c in p]
    salida = {
        "version": 1,
        "generado_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dias": dias,
        "criterio": "posición pronosticada con el movimiento de producción contra la posición real de la misma "
                    "tormenta (mismo número) a 10, 20 y 30 min; mediana y 80 % de los casos",
        **resumir(casos),
    }
    Path(a.salida).parent.mkdir(parents=True, exist_ok=True)
    Path(a.salida).write_text(json.dumps(salida, ensure_ascii=False, indent=1), encoding="utf-8")
    if a.casos:
        Path(a.casos).write_text(json.dumps(casos), encoding="utf-8")
    print(json.dumps(salida["todas"], ensure_ascii=False), f"({time.time() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
