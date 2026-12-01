#!/usr/bin/env python3
"""Verificación ESTRICTA del aviso de formación (bloque 5, 30/11/2026).

El control del propio aviso es generoso: cuenta como acierto cualquier eco de
tormenta que aparezca hasta a 30 km en la hora siguiente. Este control usa las
imágenes del radar guardadas (data/radar/historico) y pide que el eco aparezca
en la MISMA nube:

  - acierto: en los 60 min después del primer aviso aparecen 3 píxeles o más de
    35 dBZ a 12 km o menos de alguna posición de esa nube, sin contar ecos fijos;
  - si ya había eco de 35 dBZ ahí en el momento del aviso, no es una tormenta
    nueva y se descarta (no suma ni resta);
  - si falta radar en esa hora (menos de 4 imágenes), se descarta.

Para cada regla da: aciertos / avisos, por mitad del período (para ver que no
sea casualidad) y la ventaja en minutos. También la base: una nube cualquiera.

Uso: python herramientas/verificar_formacion.py [--desde AAAA-MM-DD]
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / "scripts"))
import aviso_formacion as af  # noqa: E402

HISTORICO = BASE / "data" / "radar" / "historico"
RADIO_KM = 12.0
VENTANA_MIN = 60.0
MIN_IMAGENES = 4


def _utc(texto: str) -> datetime:
    return datetime.fromisoformat(texto.replace("Z", "+00:00")).astimezone(timezone.utc)


def cargar_seguimientos(desde: str | None) -> dict[str, list[tuple[datetime, dict]]]:
    obj: dict[str, list[tuple[datetime, dict]]] = {}
    for f in sorted(glob.glob(str(BASE / "data" / "ia" / "formacion" / "*.jsonl"))):
        if desde and Path(f).stem < desde:
            continue
        for linea in open(f, encoding="utf-8"):
            try:
                r = json.loads(linea)
            except ValueError:
                continue
            hora = r.get("hora_satelite_utc") or r.get("frame_radar_utc")
            for o in r.get("objetos") or []:
                if o.get("id") and o.get("tipo") == "formacion" and hora:
                    obj.setdefault(o["id"], []).append((_utc(hora), o))
    return obj


class Radar:
    def __init__(self):
        self.archivos = {}
        for p in HISTORICO.glob("*.png"):
            try:
                self.archivos[datetime.strptime(p.stem, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)] = p
            except ValueError:
                pass
        self.horas = sorted(self.archivos)
        self.cache: dict[datetime, np.ndarray | None] = {}
        self.mascara = None

    def entre(self, a: datetime, b: datetime) -> list[datetime]:
        return [h for h in self.horas if a <= h <= b]

    def dbz(self, h: datetime):
        if h not in self.cache:
            d = af.leer_radar_dbz(self.archivos[h])
            if d is not None and self.mascara is None:
                self.mascara = af.leer_mascara(d.shape)
            self.cache[h] = d
            if len(self.cache) > 400:
                self.cache.pop(next(iter(self.cache)))
        return self.cache[h]

    def hay_eco(self, h: datetime, puntos: list[tuple[float, float]]) -> bool:
        d = self.dbz(h)
        if d is None:
            return False
        return any(af.eco_en(d, self.mascara, la, lo, RADIO_KM).get("clase") == "eco_tormenta" for la, lo in puntos)


def resultado(radar: Radar, lista: list[tuple[datetime, dict]], desde_idx: int):
    """(acierto True/False, ventaja min) o None si no se puede verificar."""
    t0 = lista[desde_idx][0]
    puntos = [(o["lat"], o["lon"]) for _, o in lista[desde_idx:]]
    previas = radar.entre(t0 - timedelta(minutes=10), t0 + timedelta(minutes=2))
    if previas and radar.hay_eco(previas[-1], puntos[:1]):
        return None   # ya había eco de tormenta: no es nueva
    horas = radar.entre(t0 + timedelta(minutes=3), t0 + timedelta(minutes=VENTANA_MIN))
    if len(horas) < MIN_IMAGENES:
        return None
    for h in horas:
        if radar.hay_eco(h, puntos):
            return True, round((h - t0).total_seconds() / 60.0, 1)
    return False, None


REGLAS = {
    "nube cualquiera (base)": lambda o: True,
    "hoy: vigilancia o más (grado >= 1)": lambda o: (o.get("grado") or 0) >= 1,
    "hoy: probable o más (grado >= 2)": lambda o: (o.get("grado") or 0) >= 2,
    "hoy: inminente (grado 3)": lambda o: (o.get("grado") or 0) >= 3,
    "eco débil": lambda o: o.get("eco") == "eco_debil",
    "eco débil + CAPE >= 500": lambda o: o.get("eco") == "eco_debil" and (o.get("cape") or 0) >= 500,
    "eco débil + CAPE < 500": lambda o: o.get("eco") == "eco_debil" and (o.get("cape") or 0) < 500,
    "rayos": lambda o: (o.get("rayos") or 0) > 0,
    # Bloque 8 del plan 2 (01/12/2026): la regla de hoy sin el índice de elevación (no se guarda).
    "regla de hoy sin índice: (eco débil o rayos) + tope <= -20 + CAPE >= 500":
        lambda o: (o.get("eco") == "eco_debil" or (o.get("rayos") or 0) > 0)
        and (o.get("tope_min_c") if o.get("tope_min_c") is not None else 99) <= -20 and (o.get("cape") or 0) >= 500,
    "(eco débil o rayos) + tope <= -30 + CAPE >= 500":
        lambda o: (o.get("eco") == "eco_debil" or (o.get("rayos") or 0) > 0)
        and (o.get("tope_min_c") if o.get("tope_min_c") is not None else 99) <= -30 and (o.get("cape") or 0) >= 500,
    "(eco débil o rayos) + enfría >= 4 °C en 10 min + CAPE >= 500":
        lambda o: (o.get("eco") == "eco_debil" or (o.get("rayos") or 0) > 0)
        and (o.get("enfr10") or 0) >= 4 and (o.get("cape") or 0) >= 500,
    "eco débil + rayos": lambda o: o.get("eco") == "eco_debil" and (o.get("rayos") or 0) > 0,
    "solo satélite + CAPE >= 1000 + enfría 10 °C en 20 min":
        lambda o: o.get("eco") == "sin_eco" and not (o.get("rayos") or 0) and (o.get("cape") or 0) >= 1000
        and (o.get("enfr20") or 0) >= 10,
    "solo satélite + CAPE >= 500": lambda o: o.get("eco") == "sin_eco" and not (o.get("rayos") or 0)
        and (o.get("cape") or 0) >= 500,
}


def main() -> int:
    a = argparse.ArgumentParser()
    a.add_argument("--desde", default=None)
    a.add_argument("--json", default=None)
    args = a.parse_args()
    seguimientos = cargar_seguimientos(args.desde)
    radar = Radar()
    dias = sorted({t.strftime("%Y-%m-%d") for lst in seguimientos.values() for t, _ in lst})
    mitad = dias[len(dias) // 2] if dias else ""
    salida = {}
    for nombre, regla in REGLAS.items():
        res = []
        for lista in seguimientos.values():
            lista.sort(key=lambda x: x[0])
            idx = next((i for i, (_, o) in enumerate(lista) if regla(o)), None)
            if idx is None:
                continue
            r = resultado(radar, lista, idx)
            if r is not None:
                res.append((lista[idx][0].strftime("%Y-%m-%d") < mitad, r[0], r[1]))
        n = len(res)
        ac = sum(1 for _, y, _ in res if y)
        m1 = [y for p, y, _ in res if p]
        m2 = [y for p, y, _ in res if not p]
        v = sorted(x for _, y, x in res if y and x is not None)
        salida[nombre] = {"avisos": n, "aciertos": ac, "acierto_pct": round(100 * ac / n) if n else None,
                          "mitad1_pct": round(100 * sum(m1) / len(m1)) if m1 else None,
                          "mitad2_pct": round(100 * sum(m2) / len(m2)) if m2 else None,
                          "ventaja_mediana_min": v[len(v) // 2] if v else None}
        s = salida[nombre]
        print(f"{nombre:55s} {ac:4d}/{n:4d} = {s['acierto_pct']}%  (mitades {s['mitad1_pct']}% / {s['mitad2_pct']}%)"
              f"  ventaja {s['ventaja_mediana_min']} min", flush=True)
    print(f"Días: {dias[0] if dias else '-'} a {dias[-1] if dias else '-'}; corte de mitades: {mitad}")
    if args.json:
        Path(args.json).write_text(json.dumps(salida, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
