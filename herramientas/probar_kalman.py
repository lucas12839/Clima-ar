#!/usr/bin/env python3
"""¿Un filtro de Kalman en el seguimiento baja el error de trayectoria? (plan 2, punto 5)

Vuelve a correr días guardados imagen por imagen, como en producción (la misma copia
aparte que herramientas/medir_error_movimiento.py): seguimiento -> movimiento de
producción (flujo óptico del 5b, trayectorias_capas). Para cada tormenta guarda
además su historia de posiciones (centro de la celda en cada imagen) y, fuera de la
copia, calcula con eso:

- Kalman: velocidad constante (estado x, y, vx, vy) filtrando las posiciones del
  seguimiento; ruido de la posición medido (el centro de una celda salta 1-3 px
  cuando cambia de forma) y ruido del movimiento para varios valores;
- mezcla: promedio pesado entre el flujo óptico y el Kalman.

Cada pronóstico a 10, 20 y 30 min se compara con dónde estuvo DE VERDAD la misma
tormenta (mismo número) en la imagen de esa hora. Mismos casos para todos: solo se
cuentan los pronósticos que tienen los tres métodos.

Uso: python herramientas/probar_kalman.py [--dias 20261113,20261127] [--procesos 2]
     [--casos /tmp/kalman_casos.json]
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "herramientas"))
import comparar_trayectorias as ct  # noqa: E402
import medir_error_movimiento as mem  # noqa: E402

KM_PX = ct.KM_PX
HORIZONTES = (10, 20, 30)
DIAS_DEFECTO = "20261113,20261120,20261127,20261128,20261130"

DRIVER = mem.DRIVER.replace(
    '''            "intensidad": t.get("intensidad"),
        }''',
    '''            "intensidad": t.get("intensidad"),
            "hist": [[h.get("timestamp"), h.get("x"), h.get("y")] for h in (t.get("historial") or [])[-8:]],
        }''')
assert "hist" in DRIVER


def correr_dia(dia: str) -> list[dict]:
    tmp = ct.preparar_copia()
    (tmp / "driver_k.py").write_text(DRIVER, encoding="utf-8")
    radar = tmp / "data" / "radar"
    ini = datetime.strptime(dia, "%Y%m%d").replace(tzinfo=timezone.utc)
    fin = ini + timedelta(hours=24)
    frames = [p for p in sorted((ROOT / "data/radar/historico").glob("20*.png"))
              if ini <= datetime.strptime(p.stem, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc) <= fin]
    pendientes: dict[tuple, dict] = {}
    casos = []
    for p in frames:
        t = datetime.strptime(p.stem, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
        shutil.copy(p, radar / "historico" / p.name)
        shutil.copy(p, radar / "actual.png")
        (radar / "radar_timestamp.txt").write_text(t.isoformat())
        try:
            ct.correr([sys.executable, "seguimiento_temporal.py"], tmp)
            r = json.loads(ct.correr([sys.executable, "driver_k.py", p.stem], tmp).strip().splitlines()[-1])
        except Exception as exc:
            print(f"  {p.stem}: {exc}"[:200], flush=True)
            continue
        for clave in [k for k in pendientes if abs((k[1] - t).total_seconds()) <= 60]:
            pred = pendientes.pop(clave)
            if clave[0] in r["obs"]:
                casos.append({**pred, "obs": r["obs"][clave[0]]})
        for clave in [k for k in pendientes if k[1] < t]:
            del pendientes[clave]
        for tid, info in (r.get("pred") or {}).items():
            for h in HORIZONTES:
                xy = info["pos"].get(str(h))
                if xy is None:
                    continue
                pendientes[(tid, t + timedelta(minutes=h), h)] = {
                    "plazo": h, "flujo": xy, "hist": info.get("hist") or [], "t0": t.isoformat(),
                    "pixeles": info.get("pixeles"), "dia": dia}
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"{dia}: {len(frames)} imágenes, {len(casos)} casos", flush=True)
    return casos


def _seg(ts: str) -> float:
    return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()


def kalman(hist: list, t0: str, minutos: float, q: float, r: float = 1.5) -> list[float] | None:
    """Velocidad constante. q: ruido del movimiento (px/min² aprox.), r: de la posición (px).
    Necesita 3 posiciones (con 2 la velocidad es solo una diferencia, sin filtrar)."""
    pts = [(_seg(a), x, y) for a, x, y in hist if a and x is not None and y is not None and _seg(a) <= _seg(t0) + 1]
    if len(pts) < 3:
        return None
    x = np.array([pts[0][1], pts[0][2], 0.0, 0.0])
    P = np.diag([r * r, r * r, 4.0, 4.0])
    H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
    R = np.eye(2) * r * r
    tprev = pts[0][0]
    for tt, px, py in pts[1:]:
        dt = (tt - tprev) / 60.0
        tprev = tt
        if dt <= 0:
            continue
        F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], float)
        G = np.array([[dt * dt / 2, 0], [0, dt * dt / 2], [dt, 0], [0, dt]])
        Q = G @ G.T * q * q
        x = F @ x
        P = F @ P @ F.T + Q
        y = np.array([px, py]) - H @ x
        S = H @ P @ H.T + R
        K = P @ H.T @ np.linalg.inv(S)
        x = x + K @ y
        P = (np.eye(4) - K @ H) @ P
    dt = minutos + (_seg(t0) - tprev) / 60.0
    return [float(x[0] + x[2] * dt), float(x[1] + x[3] * dt)]


def errores(casos: list[dict], q: float, peso_kalman: float) -> dict:
    sal = {}
    for h in HORIZONTES:
        ef, ek, em = [], [], []
        for c in casos:
            if c["plazo"] != h:
                continue
            k = kalman(c["hist"], c["t0"], h, q)
            if k is None:
                continue
            ox, oy = c["obs"]
            fx, fy = c["flujo"]
            mx, my = (1 - peso_kalman) * fx + peso_kalman * k[0], (1 - peso_kalman) * fy + peso_kalman * k[1]
            ef.append(math.hypot(ox - fx, oy - fy) * KM_PX)
            ek.append(math.hypot(ox - k[0], oy - k[1]) * KM_PX)
            em.append(math.hypot(ox - mx, oy - my) * KM_PX)
        if ef:
            sal[f"{h}_min"] = {"casos": len(ef), "flujo_mediana_km": round(float(np.median(ef)), 2),
                               "kalman_mediana_km": round(float(np.median(ek)), 2),
                               "mezcla_mediana_km": round(float(np.median(em)), 2),
                               "flujo_p80_km": round(float(np.percentile(ef, 80)), 2),
                               "kalman_p80_km": round(float(np.percentile(ek, 80)), 2),
                               "mezcla_p80_km": round(float(np.percentile(em, 80)), 2)}
    return sal


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dias", default=DIAS_DEFECTO)
    ap.add_argument("--procesos", type=int, default=2)
    ap.add_argument("--casos", default=None, help="guardar o reusar los casos (json)")
    a = ap.parse_args(argv)
    t0 = time.time()
    if a.casos and Path(a.casos).exists():
        casos = json.loads(Path(a.casos).read_text())
    else:
        dias = a.dias.split(",")
        with ProcessPoolExecutor(max_workers=max(1, a.procesos)) as ex:
            casos = [c for parte in ex.map(correr_dia, dias) for c in parte]
        if a.casos:
            Path(a.casos).write_text(json.dumps(casos))
    dias = sorted({c["dia"] for c in casos})
    mitad = dias[len(dias) // 2] if dias else ""
    for q in (0.02, 0.05, 0.1, 0.2):
        for peso in (0.3, 0.5):
            print(f"q={q} peso Kalman en la mezcla={peso}: {json.dumps(errores(casos, q, peso), ensure_ascii=False)}")
    for nombre, sub in (("primera mitad", [c for c in casos if c["dia"] < mitad]),
                        ("segunda mitad", [c for c in casos if c["dia"] >= mitad])):
        print(f"{nombre} (q=0.05, peso 0.5): {json.dumps(errores(sub, 0.05, 0.5), ensure_ascii=False)}")
    print(f"{len(casos)} casos, {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
