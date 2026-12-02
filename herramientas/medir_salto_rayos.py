#!/usr/bin/env python3
"""¿Qué pasa después de un salto de rayos? (plan 2, pedido de Lucas del 02/12/2026)

Lucas: "una tormenta eléctrica intensa puede ser solo rayos, rayos y lluvia, etc.".
Esta herramienta mide, con las tormentas reales guardadas, qué vino DESPUÉS de cada
salto de rayos, por separado:

- crece en el radar: el núcleo sube 5 dBZ o más en los 30 min siguientes;
- núcleo de 55 dBZ o más en el radar (granizo posible, no confirmado: no hay medición
  de granizo);
- ráfaga de 70 km/h o más medida por una estación confiable a 25 km o menos de la
  tormenta en los 60 min siguientes;
- lluvia fuerte medida (15 mm en 1 h o más) por una estación a 25 km o menos;
- solo rayos: nada de lo anterior.

Las estaciones son pocas: ráfaga y lluvia solo se cuentan para las tormentas que pasaron
a 25 km o menos de alguna estación (si no, "sin estación cerca").

Datos: data/goes19/historial (cada tormenta en cada imagen: dBZ, rayos por tramo de 2 min,
salto 2σ) y la historia de data/ia/estaciones/senales_superficie.json (versiones viejas
sacadas de git; ver herramientas/medir_ambiente_formacion.py --extraer, carpeta "ss").

Saltos que se comparan (en la misma tormenta, misma imagen):
- "2σ (10 rayos/min)": el algoritmo de Schultz que ya calcula goes19/rayos_tormenta.py;
- "2σ (3 rayos/min)": el mismo con umbral de activación más bajo (los estudios con GLM
  dicen que 10 puede ser alto);
- "duplica (3 rayos/min)": la regla de la tarjeta de cada localidad (tasa de los últimos
  10 min >= 3/min y el doble que los 10 min anteriores, que ya tenían >= 1/min);
- base: tormentas con >= 3 rayos/min sin ningún salto (para ver si el salto agrega algo).

Uso: python herramientas/medir_salto_rayos.py --estaciones /tmp/hist/ss [--json salida.json]
"""
from __future__ import annotations

import argparse
import bisect
import gzip
import json
import math
import sys
from datetime import datetime, timedelta
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
HISTORIAL = BASE / "data" / "goes19" / "historial"
RADIO_ESTACION_KM = 25.0
PLAZO_RADAR_MIN = 30.0
PLAZO_ESTACION_MIN = 60.0
CRECE_DBZ = 5.0
NUCLEO_DBZ = 55.0
RAFAGA_KMH = 70.0
LLUVIA_FUERTE_MM = 15.0


def km(la1, lo1, la2, lo2):
    p1, p2 = math.radians(la1), math.radians(la2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lo2 - lo1) / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(a))


def t_utc(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def cargar_tormentas() -> dict[str, list[tuple[datetime, dict]]]:
    por_track: dict[str, list] = {}
    for f in sorted(HISTORIAL.glob("*.jsonl*")):
        abrir = gzip.open if f.suffix == ".gz" else open
        with abrir(f, "rt", encoding="utf-8") as fh:
            for linea in fh:
                try:
                    r = json.loads(linea)
                except ValueError:
                    continue
                t = t_utc(r["frame_radar_utc"])
                for s in r.get("tormentas") or []:
                    por_track.setdefault(str(s["track_id"]), []).append((t, s))
    for v in por_track.values():
        v.sort(key=lambda x: x[0])
    return por_track


class Estaciones:
    """Lecturas de cada estación (versión guardada de senales_superficie.json)."""

    def __init__(self, carpeta: Path):
        self.lecturas = []   # (hora de la medición, lat, lon, ráfaga, lluvia 1 h)
        vistas = set()
        for f in sorted(carpeta.glob("*.json")):
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
            except ValueError:
                continue
            for e in d.get("estaciones") or []:
                if e.get("calidad") not in (None, "confiable") or e.get("lat") is None or not e.get("utc"):
                    continue
                clave = (e.get("nombre"), e["utc"])
                if clave in vistas:
                    continue
                vistas.add(clave)
                desc = e.get("descartes") or {}
                raf = e.get("rafaga_kmh") if not desc.get("rafaga_kmh") else None
                llu = e.get("lluvia_1h_mm") if e.get("calidad_lluvia") in (None, "confiable") else None
                self.lecturas.append((t_utc(e["utc"]), e["lat"], e["lon"], raf, llu))
        self.lecturas.sort(key=lambda x: x[0])
        self.horas = [x[0] for x in self.lecturas]

    def entre(self, a: datetime, b: datetime):
        i, j = bisect.bisect_left(self.horas, a), bisect.bisect_right(self.horas, b)
        return self.lecturas[i:j]


def tasa(tasas: list | None, ultimos: int = 5) -> float | None:
    if not tasas or len(tasas) < ultimos:
        return None
    return sum(tasas[-ultimos:]) / ultimos


def salto_2sigma(tasas: list | None, activacion: float) -> bool:
    if not tasas or len(tasas) < 7:
        return False
    dfrdt = [(b - a) / 2.0 for a, b in zip(tasas, tasas[1:])]
    previos, actual = dfrdt[:-1], dfrdt[-1]
    m = sum(previos) / len(previos)
    sigma = math.sqrt(sum((x - m) ** 2 for x in previos) / len(previos))
    return tasas[-1] >= activacion and actual > 0 and actual > 2.0 * sigma


def resultado(serie: list[tuple[datetime, dict]], i: int, est: Estaciones) -> dict:
    t0, s0 = serie[i]
    despues = [(t, s) for t, s in serie[i + 1:] if (t - t0).total_seconds() / 60.0 <= PLAZO_ESTACION_MIN]
    radar = [s.get("dbz_max") for t, s in despues if (t - t0).total_seconds() / 60.0 <= PLAZO_RADAR_MIN
             and s.get("dbz_max") is not None]
    d0 = s0.get("dbz_max") or 0.0
    out = {"crece_radar": bool(radar) and max(radar) >= d0 + CRECE_DBZ,
           "nucleo_55": bool(radar) and max(radar) >= NUCLEO_DBZ,
           "radar_sigue": bool(radar)}
    posiciones = [(t0, s0)] + despues
    cerca, raf, llu = False, False, False
    for (ta, sa) in posiciones:
        for (te, la, lo, r, l) in est.entre(ta - timedelta(minutes=5), ta + timedelta(minutes=15)):
            if te < t0 or km(sa["lat"], sa["lon"], la, lo) > RADIO_ESTACION_KM:
                continue
            cerca = True
            raf = raf or (r is not None and r >= RAFAGA_KMH)
            llu = llu or (l is not None and l >= LLUVIA_FUERTE_MM)
    out.update({"estacion_cerca": cerca, "rafaga_70": raf, "lluvia_fuerte": llu})
    out["solo_rayos"] = not (out["crece_radar"] or out["nucleo_55"] or raf or llu)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--estaciones", required=True)
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    tormentas = cargar_tormentas()
    est = Estaciones(Path(a.estaciones))
    grupos = {"2σ (10 rayos/min)": [], "2σ (3 rayos/min)": [], "duplica (3 rayos/min)": [],
              "base: >= 3 rayos/min sin salto": []}
    for serie in tormentas.values():
        ultimo_salto = {}
        for i, (t, s) in enumerate(serie):
            tasas = s.get("rayos_tasas_2min")
            if (s.get("rayos_cobertura_min") or 0) < 9 or not tasas:
                continue
            actual = tasa(tasas)
            previa = None
            if i > 0 and abs((t - serie[i - 1][0]).total_seconds() / 60.0 - 10.0) <= 3:
                previa = tasa(serie[i - 1][1].get("rayos_tasas_2min"))
            reglas = {
                "2σ (10 rayos/min)": bool(s.get("rayos_salto")),
                "2σ (3 rayos/min)": salto_2sigma(tasas, 3.0),
                "duplica (3 rayos/min)": (actual is not None and previa is not None and actual >= 3.0
                                          and previa >= 1.0 and actual >= 2.0 * previa),
            }
            hubo = any(reglas.values())
            reglas["base: >= 3 rayos/min sin salto"] = (not hubo and actual is not None and actual >= 3.0)
            for nombre, si in reglas.items():
                # Un salto cada 30 min por tormenta (los seguidos son el mismo).
                if si and (nombre not in ultimo_salto or (t - ultimo_salto[nombre]).total_seconds() / 60.0 > 30):
                    ultimo_salto[nombre] = t
                    grupos[nombre].append({"t": t.isoformat(), "track": s["track_id"], "dbz": s.get("dbz_max"),
                                           "tasa": actual, **resultado(serie, i, est)})
    salida = {}
    for nombre, casos in grupos.items():
        n = len(casos)
        con_radar = [c for c in casos if c["radar_sigue"]]
        con_est = [c for c in casos if c["estacion_cerca"]]
        pct = lambda xs, k: round(100 * sum(1 for c in xs if c[k]) / len(xs)) if xs else None
        salida[nombre] = {
            "saltos": n, "seguidos_por_el_radar": len(con_radar),
            "crece_radar_pct": pct(con_radar, "crece_radar"), "nucleo_55_pct": pct(con_radar, "nucleo_55"),
            "con_estacion_cerca": len(con_est), "rafaga_70_pct": pct(con_est, "rafaga_70"),
            "lluvia_fuerte_pct": pct(con_est, "lluvia_fuerte"),
            "solo_rayos_pct_con_estacion": pct(con_est, "solo_rayos"),
            "solo_rayos_pct_radar": pct(con_radar, "solo_rayos"),
        }
        print(f"{nombre:34s} {json.dumps(salida[nombre], ensure_ascii=False)}")
    if a.json:
        Path(a.json).write_text(json.dumps({"resumen": salida, "casos": grupos}, ensure_ascii=False, indent=1),
                                encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
