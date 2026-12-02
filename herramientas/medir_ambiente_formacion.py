#!/usr/bin/env python3
"""Mide si el ambiente corregido con estaciones mejora el aviso de formación (plan 2, bloque 8).

Para cada nube en formación con la condición base del aviso que se ve (eco débil
o rayos + tope <= -20 °C), reconstruye el ambiente que había EN ESE MOMENTO, con
los archivos que la cadena tenía guardados antes de esa hora (nunca uno
posterior):

- modelo ECMWF (data/meteorologia/ambiente_futuro.json),
- estaciones (data/ia/estaciones/senales_superficie.json),
- satélite GOES-19 (data/ia/ambiente_satelite.json),

y calcula el índice de elevación del modelo, el corregido con estaciones y el del
satélite (scripts/ambiente_corregido.py). El acierto es el estricto de
herramientas/verificar_formacion.py (eco de tormenta NUEVO en la misma nube,
12 km, 60 min; si ya había eco, no cuenta).

Las versiones viejas de esos tres archivos se sacan de la historia de git (los
bots los guardan en cada ciclo). Uso:
  python herramientas/medir_ambiente_formacion.py --historial /tmp/hist [--extraer]
--extraer baja de git una versión cada ~2 h (modelo), ~18 min (satélite) y ~9 min
(estaciones) desde --desde.
"""
from __future__ import annotations

import argparse
import bisect
import json
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "scripts"))
sys.path.insert(0, str(BASE / "herramientas"))
import ambiente_corregido as ac  # noqa: E402
import verificar_formacion as vf  # noqa: E402

ARCHIVOS = {"af": ("data/meteorologia/ambiente_futuro.json", 110),
            "as": ("data/ia/ambiente_satelite.json", 18),
            "ss": ("data/ia/estaciones/senales_superficie.json", 9)}


def extraer(destino: Path, desde: str) -> None:
    subprocess.run(["git", "fetch", "-q", "--filter=blob:none", f"--shallow-since={desde}", "origin", "main"],
                   cwd=BASE, check=True)
    cabeza = subprocess.run(["git", "rev-parse", "FETCH_HEAD"], cwd=BASE, capture_output=True, text=True).stdout.strip()
    for clave, (ruta, paso) in ARCHIVOS.items():
        log = subprocess.run(["git", "log", "--format=%H %cI", cabeza, "--", ruta], cwd=BASE,
                             capture_output=True, text=True).stdout.split("\n")
        filas = [l.split() for l in log if l.strip()][::-1]
        elegidos, ultimo = [], None
        for h, t in filas:
            tt = datetime.fromisoformat(t)
            if ultimo is None or tt - ultimo >= timedelta(minutes=paso):
                elegidos.append((h, t))
                ultimo = tt
        oids = [subprocess.run(["git", "rev-parse", f"{h}:{ruta}"], cwd=BASE, capture_output=True,
                               text=True).stdout.strip() for h, _ in elegidos]
        for i in range(0, len(oids), 300):
            subprocess.run(["git", "fetch", "-q", "origin", *oids[i:i + 300]], cwd=BASE, check=True)
        (destino / clave).mkdir(parents=True, exist_ok=True)
        for oid, (_, t) in zip(oids, elegidos):
            contenido = subprocess.run(["git", "cat-file", "blob", oid], cwd=BASE, capture_output=True).stdout
            (destino / clave / f"{t}.json").write_bytes(contenido)


class Historia:
    """Versión guardada más reciente ANTES de una hora (lo que la cadena tenía)."""

    def __init__(self, carpeta: Path):
        self.archivos = sorted(carpeta.glob("*.json"))
        self.horas = [datetime.fromisoformat(p.stem) for p in self.archivos]
        self.cache: dict[int, dict | None] = {}

    def antes(self, t: datetime) -> dict | None:
        i = bisect.bisect_right(self.horas, t) - 1
        if i < 0:
            return None
        if i not in self.cache:
            try:
                self.cache[i] = json.loads(self.archivos[i].read_text(encoding="utf-8"))
            except ValueError:
                self.cache[i] = None
            if len(self.cache) > 200:
                self.cache.pop(next(iter(self.cache)))
        return self.cache[i]


def base(o: dict) -> bool:
    tope = o.get("tope_min_c")
    return ((o.get("eco") == "eco_debil" or (o.get("rayos") or 0) > 0)
            and tope is not None and tope <= -20)


def main() -> int:
    a = argparse.ArgumentParser()
    a.add_argument("--historial", required=True)
    a.add_argument("--desde", default="2026-11-19")
    a.add_argument("--extraer", action="store_true")
    a.add_argument("--json", default=None)
    args = a.parse_args()
    hist = Path(args.historial)
    if args.extraer:
        extraer(hist, args.desde)
    modelo, satelite, superficie = Historia(hist / "af"), Historia(hist / "as"), Historia(hist / "ss")
    localidades = json.loads((BASE / "config" / "localidades.json").read_text(encoding="utf-8"))["localidades"]
    radar = vf.Radar()
    casos = []
    for lista in vf.cargar_seguimientos(args.desde).values():
        lista.sort(key=lambda x: x[0])
        idx = next((i for i, (_, o) in enumerate(lista) if base(o)), None)
        if idx is None:
            continue
        r = vf.resultado(radar, lista, idx)
        if r is None:
            continue
        t, o = lista[idx]
        ss = superficie.antes(t) or {}
        amb = ac.corregir(o["lat"], o["lon"], t, modelo.antes(t), ss.get("estaciones"), satelite.antes(t), localidades)
        casos.append({"t": t.isoformat(), "acierto": r[0], "ventaja": r[1], "cape": o.get("cape"), "li_gfs": o.get("li"),
                      "ie_modelo": (amb.get("modelo") or {}).get("ie"), "ie": amb.get("ie"),
                      "corregido": amb.get("corregido"), "fuente": amb.get("fuente"),
                      "ie_sat": (amb.get("satelite") or {}).get("ie"), "control": amb.get("control_satelite"),
                      "dist": o.get("distancia_radar_km")})
    dias = sorted({c["t"][:10] for c in casos})
    mitad = dias[len(dias) // 2] if dias else ""

    def fila(nombre, filtro):
        sel = [c for c in casos if filtro(c)]
        n, ac_ = len(sel), sum(c["acierto"] for c in sel)
        m1 = [c["acierto"] for c in sel if c["t"][:10] < mitad]
        m2 = [c["acierto"] for c in sel if c["t"][:10] >= mitad]
        p = lambda xs: f"{round(100 * sum(xs) / len(xs))}% de {len(xs)}" if xs else "-"
        print(f"{nombre:62s} {ac_:3d}/{n:3d} = {round(100 * ac_ / n) if n else '-'}%   mitades {p(m1)} · {p(m2)}")
        return {"avisos": n, "aciertos": ac_, "acierto_pct": round(100 * ac_ / n) if n else None}

    num = lambda v: v if v is not None else 99.0
    reglas = {
        "base: (eco débil o rayos) + tope <= -20": lambda c: True,
        "base + CAPE >= 500 (regla de hoy)": lambda c: (c["cape"] or 0) >= 500,
        "base + CAPE < 500": lambda c: c["cape"] is not None and c["cape"] < 500,
        "base + IE modelo <= 0": lambda c: num(c["ie_modelo"]) <= 0,
        "base + IE modelo > 0": lambda c: c["ie_modelo"] is not None and c["ie_modelo"] > 0,
        "base + IE corregido <= 0": lambda c: num(c["ie"]) <= 0,
        "base + IE corregido > 0": lambda c: c["ie"] is not None and c["ie"] > 0,
        "base + IE corregido <= -2": lambda c: num(c["ie"]) <= -2,
        "base + CAPE >= 500 + IE corregido <= 0": lambda c: (c["cape"] or 0) >= 500 and num(c["ie"]) <= 0,
        "base + CAPE >= 500 + IE corregido > 0": lambda c: (c["cape"] or 0) >= 500 and c["ie"] is not None and c["ie"] > 0,
        "  (solo con estación cerca) base + IE corregido <= 0":
            lambda c: c["fuente"] == "estaciones+modelo" and num(c["ie"]) <= 0,
        "  (solo con estación cerca) base + IE corregido > 0":
            lambda c: c["fuente"] == "estaciones+modelo" and c["ie"] is not None and c["ie"] > 0,
        "  (solo con estación cerca) base + IE modelo <= 0":
            lambda c: c["fuente"] == "estaciones+modelo" and num(c["ie_modelo"]) <= 0,
        "  (solo con estación cerca) base + CAPE >= 500":
            lambda c: c["fuente"] == "estaciones+modelo" and (c["cape"] or 0) >= 500,
        "base + IE satélite <= 0": lambda c: num(c["ie_sat"]) <= 0,
        "base + IE satélite > 0": lambda c: c["ie_sat"] is not None and c["ie_sat"] > 0,
        "base + CAPE >= 500, satélite coincide": lambda c: (c["cape"] or 0) >= 500 and c["control"] == "coincide",
        "base + CAPE >= 500, satélite NO coincide": lambda c: (c["cape"] or 0) >= 500 and c["control"] == "no_es_seguro",
        "base + CAPE >= 500, sin satélite": lambda c: (c["cape"] or 0) >= 500 and c["control"] == "sin_satelite",
        "base + índice GFS <= -2 (guardado desde 01/12)": lambda c: num(c["li_gfs"]) <= -2,
        "base + índice GFS > -2 (guardado desde 01/12)": lambda c: c["li_gfs"] is not None and c["li_gfs"] > -2,
    }
    salida = {n: fila(n, f) for n, f in reglas.items()}
    con_est = sum(1 for c in casos if c["fuente"] == "estaciones+modelo")
    con_hum = sum(1 for c in casos if c["corregido"] == "temperatura_y_humedad")
    con_sat = sum(1 for c in casos if c["ie_sat"] is not None)
    print(f"Casos: {len(casos)}; con estación a 40 km: {con_est} (con humedad medida: {con_hum}); "
          f"con satélite: {con_sat}. Días {dias[0] if dias else '-'} a {dias[-1] if dias else '-'}, mitad {mitad}")
    if args.json:
        Path(args.json).write_text(json.dumps({"reglas": salida, "casos": casos}, ensure_ascii=False, indent=1),
                                   encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
