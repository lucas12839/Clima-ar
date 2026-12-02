#!/usr/bin/env python3
"""¿El tope que se calienta anticipa que la tormenta se debilita? ¿El que se enfría, que crece?
(plan 2, GOES-19 al máximo, 02/12/2026)

Con cada tormenta guardada (data/goes19/historial: la misma tormenta del radar en cada
imagen, con su tope del canal 13 y su núcleo en dBZ) compara el tope de ahora con el de la
imagen anterior (8 a 12 min antes, misma tormenta) y mira qué pasó en el radar DESPUÉS:

- se debilita: en los 30 min siguientes el núcleo baja 5 dBZ o más, o la tormenta
  desaparece del seguimiento lejos del borde del radar (a menos de 200 km del radar);
- crece: en los 30 min siguientes el núcleo sube 5 dBZ o más.

Tendencia del tope (p10 del canal 13 sobre la celda, el valor que no depende de un píxel
suelto): "se calienta" si sube 3 °C o más en 10 min; "se enfría" si baja 3 °C o más
(el mismo umbral del aviso de formación, UW-CI); "estable" el resto. Se mide también con
2 imágenes seguidas en la misma dirección (20 min), que filtra el ruido de una sola.

Se separa por mitades de días para ver si se sostiene.

Uso: python herramientas/medir_tendencia_topes.py [--json salida.json]
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
HISTORIAL = BASE / "data" / "goes19" / "historial"
RADAR_LAT, RADAR_LON = -38.7342, -62.1654
UMBRAL_C = 3.0
CAMBIO_DBZ = 5.0
PLAZO_MIN = 30.0
BORDE_KM = 200.0


def km(la1, lo1, la2, lo2):
    p1, p2 = math.radians(la1), math.radians(la2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lo2 - lo1) / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(a))


def t_utc(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def cargar():
    por_track, frames = {}, []
    for f in sorted(HISTORIAL.glob("*.jsonl*")):
        abrir = gzip.open if f.suffix == ".gz" else open
        with abrir(f, "rt", encoding="utf-8") as fh:
            for linea in fh:
                try:
                    r = json.loads(linea)
                except ValueError:
                    continue
                t = t_utc(r["frame_radar_utc"])
                frames.append(t)
                for s in r.get("tormentas") or []:
                    por_track.setdefault(str(s["track_id"]), []).append((t, s))
    for v in por_track.values():
        v.sort(key=lambda x: x[0])
    return por_track, sorted(set(frames))


def minutos(a, b):
    return (b - a).total_seconds() / 60.0


def casos():
    por_track, frames = cargar()
    salida = []
    for serie in por_track.values():
        for i in range(1, len(serie)):
            t, s = serie[i]
            tp, sp = serie[i - 1]
            m = minutos(tp, t)
            p, pp = s.get("c13_p10_c"), sp.get("c13_p10_c")
            if not 8 <= m <= 12 or p is None or pp is None or s.get("dbz_max") is None:
                continue
            if s.get("c13_estado") != "ok" or sp.get("c13_estado") != "ok":
                continue
            cambio = (p - pp) * 10.0 / m          # + = se calienta
            dos = None
            if i >= 2:
                t2, s2 = serie[i - 2]
                if 8 <= minutos(t2, tp) <= 12 and s2.get("c13_p10_c") is not None:
                    c1 = (pp - s2["c13_p10_c"]) * 10.0 / minutos(t2, tp)
                    dos = c1
            # Qué pasó después en el radar (la misma tormenta).
            fut = [(tt, ss) for tt, ss in serie[i + 1:] if minutos(t, tt) <= PLAZO_MIN]
            dbz0 = s["dbz_max"]
            dbz_fut = [ss["dbz_max"] for _, ss in fut if ss.get("dbz_max") is not None]
            ultimo_t = serie[-1][0]
            # ¿El radar siguió andando? (que la tormenta no "desaparezca" por un hueco del radar)
            radar_siguio = any(0 < minutos(t, f) <= PLAZO_MIN for f in frames)
            lejos_borde = km(s["lat"], s["lon"], RADAR_LAT, RADAR_LON) < BORDE_KM
            desaparece = (not fut and radar_siguio and lejos_borde and ultimo_t == t)
            debilita = desaparece or (bool(dbz_fut) and min(dbz_fut) <= dbz0 - CAMBIO_DBZ
                                      and dbz_fut[-1] <= dbz0 - CAMBIO_DBZ)
            crece = bool(dbz_fut) and max(dbz_fut) >= dbz0 + CAMBIO_DBZ
            salida.append({"t": t.isoformat(), "track": s["track_id"], "dbz": dbz0, "tope": p,
                           "cambio_c_10min": round(cambio, 1), "cambio_previo": None if dos is None else round(dos, 1),
                           "debilita": debilita, "crece": crece, "desaparece": desaparece,
                           "rayos": s.get("rayos_10min")})
    return salida


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    cs = casos()
    dias = sorted({c["t"][:10] for c in cs})
    mitad = dias[len(dias) // 2]

    def fila(nombre, filtro):
        sel = [c for c in cs if filtro(c)]
        if not sel:
            print(f"{nombre:60s} sin casos")
            return {}
        r = {"casos": len(sel),
             "debilita_pct": round(100 * sum(c["debilita"] for c in sel) / len(sel)),
             "crece_pct": round(100 * sum(c["crece"] for c in sel) / len(sel))}
        for etiqueta, sub in (("m1", [c for c in sel if c["t"][:10] < mitad]),
                              ("m2", [c for c in sel if c["t"][:10] >= mitad])):
            if sub:
                r[f"{etiqueta}_debilita"] = f"{round(100 * sum(c['debilita'] for c in sub) / len(sub))}% de {len(sub)}"
                r[f"{etiqueta}_crece"] = f"{round(100 * sum(c['crece'] for c in sub) / len(sub))}% de {len(sub)}"
        print(f"{nombre:60s} {json.dumps(r, ensure_ascii=False)}")
        return r

    reglas = {
        "todas": lambda c: True,
        "tope se calienta >= 3 °C/10 min": lambda c: c["cambio_c_10min"] >= UMBRAL_C,
        "tope se calienta 2 imágenes seguidas (>= 3 y >= 1,5)":
            lambda c: c["cambio_c_10min"] >= UMBRAL_C and (c["cambio_previo"] or 0) >= UMBRAL_C / 2,
        "tope se calienta >= 6 °C/10 min": lambda c: c["cambio_c_10min"] >= 2 * UMBRAL_C,
        "tope estable (-3 a +3)": lambda c: abs(c["cambio_c_10min"]) < UMBRAL_C,
        "tope se enfría >= 3 °C/10 min": lambda c: c["cambio_c_10min"] <= -UMBRAL_C,
        "tope se enfría 2 imágenes seguidas": lambda c: c["cambio_c_10min"] <= -UMBRAL_C and (c["cambio_previo"] or 0) <= -UMBRAL_C / 2,
        "  solo tormentas fuertes (>= 45 dBZ): todas": lambda c: c["dbz"] >= 45,
        "  >= 45 dBZ y tope se calienta >= 3": lambda c: c["dbz"] >= 45 and c["cambio_c_10min"] >= UMBRAL_C,
        "  >= 45 dBZ y tope estable": lambda c: c["dbz"] >= 45 and abs(c["cambio_c_10min"]) < UMBRAL_C,
        "  >= 45 dBZ y tope se enfría >= 3": lambda c: c["dbz"] >= 45 and c["cambio_c_10min"] <= -UMBRAL_C,
        "  tope frío (<= -40 °C) y se calienta >= 3": lambda c: c["tope"] <= -40 and c["cambio_c_10min"] >= UMBRAL_C,
        "  tope frío (<= -40 °C) y estable": lambda c: c["tope"] <= -40 and abs(c["cambio_c_10min"]) < UMBRAL_C,
    }
    res = {n: fila(n, f) for n, f in reglas.items()}
    print(f"{len(cs)} casos, días {dias[0]} a {dias[-1]}, mitad {mitad}")
    if a.json:
        Path(a.json).write_text(json.dumps({"reglas": res, "casos": cs}, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
