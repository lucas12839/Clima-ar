#!/usr/bin/env python3
"""Banco de pruebas de ClimaAR (bloque 8 del plan, 30/11/2026).

Vuelve a pasar días guardados del radar por la detección y el seguimiento
(procesador_radar.py + seguimiento_temporal.py, los mismos de producción) y
mide cada versión con los mismos números:

  - tormentas reales detectadas y perdidas;
  - falsas alarmas (ecos sin nube encima);
  - error de posición a 10, 20 y 30 min (movimiento de cada tormenta);
  - minutos de anticipación de la llegada a cada localidad.

Qué es "real" y qué es "falso" no lo decide el radar: sale del satélite
GOES-19 guardado por la cadena para cada tormenta (data/goes19/historial):
  - real: rayos, o tope de nube a -20 °C o más frío;
  - falso: tope más tibio que -5 °C y sin rayos (cielo despejado o nube baja:
    no puede haber un eco de tormenta). Así se vieron los ecos de la noche
    del 25 al 26/11 (topes de +3 a +10 °C con ecos de hasta 73 dBZ);
  - dudoso: lo del medio (no se cuenta ni para bien ni para mal).
Cada celda de la versión probada toma la etiqueta de la tormenta guardada más
cercana en la misma imagen (a 12 km o menos); si no hay ninguna, "sin dato".

Uso:
  python herramientas/banco_pruebas.py                  # esta copia contra main
  python herramientas/banco_pruebas.py --contra REF     # contra otra rama o commit
  python herramientas/banco_pruebas.py --solo           # solo esta copia
  python herramientas/banco_pruebas.py --casos noche_26_11,tormentas_28_11 --salida x.json

Nunca toca el repositorio: cada versión corre en una carpeta temporal.
Regla (CLAUDE.md, plan de trabajo): ningún cambio de detección o seguimiento
se une a main sin mostrar estos números contra la versión anterior.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
CASOS_ARCHIVO = RAIZ / "herramientas" / "banco_pruebas_casos.json"
HISTORIAL_GOES = RAIZ / "data" / "goes19" / "historial"
HISTORICO = RAIZ / "data" / "radar" / "historico"
LOCALIDADES = RAIZ / "config" / "localidades.json"

RADAR_LAT, RADAR_LON, RADIO_KM, PX = -38.7342, -62.1654, 240.0, 512
KM_LAT = 110.574
KM_LON = 111.320 * math.cos(math.radians(RADAR_LAT))
KM_PX = RADIO_KM / ((PX - 1) / 2.0)

TOPE_REAL_C = -20.0
TOPE_FALSO_C = -5.0
UNION_KM = 12.0
REAL_DBZ_MIN = 29.73           # tormentas reales que hay que detectar
HORIZONTES = (10, 20, 30)
ANTICIPACION_MAX_MIN = 60
LLEGADA_TOLERANCIA_MIN = 20
ATRASO_SIMULADO_MIN = 7       # como reproducir_frames.py: el reloj, 7 min después del radar

PASOS = ("scripts/procesador_radar.py", "seguimiento_temporal.py")
ESTADO = ("data/radar/seguimiento/estado.json", ".climaar/estado_rma10.json",
          "data/radar/seguimiento/seguimiento_temporal.json")


# ---------------------------------------------------------------- utilidades

def pixel_a_latlon(x: float, y: float) -> tuple[float, float]:
    c = (PX - 1) / 2.0
    return (RADAR_LAT + (c - y) / c * RADIO_KM / KM_LAT,
            RADAR_LON + (x - c) / c * RADIO_KM / KM_LON)


def dist_km(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot((a[0] - b[0]) * KM_LAT, (a[1] - b[1]) * KM_LON)


def stamp(dt: datetime) -> str:
    return dt.strftime("%Y%m%d%H%M%S")


def de_stamp(s: str) -> datetime:
    return datetime.strptime(s, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)


def mediana(v: list[float]) -> float | None:
    return round(statistics.median(v), 1) if v else None


# ---------------------------------------------------------------- satélite

def etiqueta(t: dict) -> str:
    rayos = t.get("rayos_10min") or 0
    c13 = t.get("c13_min_c")
    if rayos > 0 or (c13 is not None and c13 <= TOPE_REAL_C):
        return "real"
    if c13 is not None and c13 > TOPE_FALSO_C and t.get("c13_estado", "ok") == "ok":
        return "falso"
    return "dudoso"


def cargar_satelite(dias: set[str]) -> dict[str, list[dict]]:
    """frame (AAAAMMDDhhmmss) -> tormentas guardadas con su etiqueta."""
    salida: dict[str, list[dict]] = {}
    for dia in sorted(dias):
        base = HISTORIAL_GOES / f"{dia[:4]}-{dia[4:6]}-{dia[6:8]}.jsonl"
        for p in (base, base.with_suffix(".jsonl.gz")):
            if not p.exists():
                continue
            abrir = gzip.open if p.suffix == ".gz" else open
            with abrir(p, "rt", encoding="utf-8") as fh:
                for linea in fh:
                    try:
                        d = json.loads(linea)
                        f = stamp(datetime.fromisoformat(d["frame_radar_utc"].replace("Z", "+00:00")))
                    except (ValueError, KeyError):
                        continue
                    salida[f] = [{"lat": t["lat"], "lon": t["lon"], "dbz": t.get("dbz_max"),
                                  "etiqueta": etiqueta(t)} for t in d.get("tormentas") or []
                                 if t.get("lat") is not None]
    return salida


# ---------------------------------------------------------------- correr una versión

def _preparar_copia(codigo: Path, destino: Path) -> None:
    def ignorar(carpeta, nombres):
        rel = Path(carpeta).relative_to(codigo)
        fuera = {".git", "__pycache__", "node_modules"}
        if rel == Path("data/radar"):
            fuera |= {"historico"}
        if rel == Path("data"):
            fuera |= {"goes19", "ia", "meteorologia", "sazb", "eventos_severos"}
        return [n for n in nombres if n in fuera]

    shutil.copytree(codigo, destino, ignore=ignorar, symlinks=True)
    (destino / "data/radar/historico").mkdir(parents=True, exist_ok=True)


class Satelite:
    """Canal 13 y rayos GLM de un día (herramientas/historial_goes.py), para que
    el procesador tenga en la prueba lo mismo que en producción."""

    def __init__(self, carpeta: Path | None):
        self.dias: dict[str, dict] = {}
        self.carpeta = carpeta

    def _dia(self, dia: str):
        if dia not in self.dias:
            import numpy as np
            p = self.carpeta / f"goes_{dia}.npz" if self.carpeta else None
            if p is None or not p.exists():
                self.dias[dia] = None
            else:
                z = np.load(p, allow_pickle=False)
                self.dias[dia] = {
                    "inicio": [datetime.fromisoformat(str(t).replace("Z", "+00:00")) for t in z["c13_inicio"]],
                    "valores": z["c13_valores"], "lat": z["lat"], "lon": z["lon"],
                    "glm_fin": [datetime.fromisoformat(str(t).replace("Z", "+00:00")) for t in z["glm_fin"]],
                    "glm_lat": z["glm_lat"], "glm_lon": z["glm_lon"],
                }
        return self.dias[dia]

    def preparar(self, dt: datetime, copia: Path, tmp: Path) -> bool:
        """Deja el canal 13 (archivo temporal) y los rayos (rayos_mapa.json) de esa hora."""
        import numpy as np
        d = self._dia(stamp(dt)[:8])
        (tmp / "climaar_c13_radar.npz").unlink(missing_ok=True)
        if not d or not d["inicio"]:
            return False
        # Como goes19/c13_radar.py: el barrido más cercano a la hora del radar.
        i = min(range(len(d["inicio"])), key=lambda k: abs((d["inicio"][k] - dt).total_seconds()))
        if abs((d["inicio"][i] - dt).total_seconds()) > 12 * 60:
            return False
        np.savez_compressed(tmp / "climaar_c13_radar.npz", lat=d["lat"], lon=d["lon"],
                            temp_c=np.asarray(d["valores"][i], np.float32),
                            hora=np.array(d["inicio"][i].isoformat()))
        desde, hasta = dt - timedelta(minutes=60), dt + timedelta(minutes=10)
        rayos = [[round(float(la), 4), round(float(lo), 4), int(f.timestamp())]
                 for f, la, lo in zip(d["glm_fin"], d["glm_lat"], d["glm_lon"]) if desde <= f <= hasta]
        destino = copia / "data/goes19/rayos_mapa.json"
        destino.parent.mkdir(parents=True, exist_ok=True)
        destino.write_text(json.dumps({"actualizado_utc": hasta.isoformat(), "minutos": 70, "rayos": rayos}),
                           encoding="utf-8")
        return True


def correr_caso(codigo: str, caso: dict, trabajo: str, goes: str | None = None) -> dict:
    """Pasa las imágenes del caso, en orden, por la versión de `codigo`."""
    codigo, trabajo = Path(codigo), Path(trabajo)
    copia = trabajo / caso["nombre"]
    if copia.exists():
        shutil.rmtree(copia)
    _preparar_copia(codigo, copia)
    tmp = copia / "tmp_satelite"
    tmp.mkdir()
    sat = Satelite(Path(goes) if goes else None)
    con_satelite = 0
    for f in ESTADO:
        (copia / f).unlink(missing_ok=True)
    desde, hasta = de_stamp(caso["desde"]), de_stamp(caso["hasta"])
    frames = sorted(p for p in HISTORICO.glob("*.png") if desde <= de_stamp(p.stem) <= hasta)
    hist = copia / "data/radar/historico"
    registros, errores = [], []
    for path in frames:
        dt = de_stamp(path.stem)
        # Las anteriores (para el control temporal del procesador) y la actual.
        for previo in sorted(HISTORICO.glob("*.png")):
            p_dt = de_stamp(previo.stem)
            if dt - timedelta(minutes=70) <= p_dt <= dt and not (hist / previo.name).exists():
                os.symlink(previo, hist / previo.name)
        shutil.copyfile(path, copia / "data/radar/actual.png")
        (copia / "data/radar/radar_timestamp.txt").write_text(dt.isoformat(), encoding="utf-8")
        con_satelite += sat.preparar(dt, copia, tmp)
        env = dict(os.environ, CLIMAAR_AHORA_UTC=(dt + timedelta(minutes=ATRASO_SIMULADO_MIN)).isoformat(),
                   PYTHONDONTWRITEBYTECODE="1", TMPDIR=str(tmp))
        fallo = None
        for paso in PASOS:
            r = subprocess.run([sys.executable, paso], cwd=copia, capture_output=True, text=True, env=env)
            if r.returncode != 0:
                fallo = f"{paso}: {(r.stdout + r.stderr)[-300:]}"
                break
        if fallo:
            errores.append({"frame": path.stem, "error": fallo})
            continue
        res = json.loads((copia / "data/radar/resultado_procesamiento.json").read_text(encoding="utf-8"))
        mapa = _lo_que_tapa_el_mapa(copia, path)
        est = json.loads((copia / "data/radar/seguimiento/estado.json").read_text(encoding="utf-8"))
        celdas = []
        for n in res.get("nucleos") or []:
            if n.get("estado") == "ECO_ESTATICO":
                continue
            lat, lon = pixel_a_latlon(n["x"], n["y"])
            celdas.append({"lat": lat, "lon": lon, "intensidad": n.get("intensidad"),
                           "dbz": ((n.get("dbz") or {}).get("max")), "pixeles": n.get("pixeles"),
                           "dudoso": bool(n.get("eco_dudoso"))})
        tracks = []
        for t in est.get("tracks") or []:
            if not t.get("presente_en_ultimo_frame"):
                continue
            tracks.append({"id": t.get("track_id"), "x": t.get("x"), "y": t.get("y"),
                           "vx": t.get("velocidad_x_pixeles_min"), "vy": t.get("velocidad_y_pixeles_min"),
                           "intensidad": t.get("intensidad")})
        registros.append({"frame": path.stem, "celdas": celdas, "tracks": tracks, "mapa": mapa})
    shutil.rmtree(copia, ignore_errors=True)
    return {"caso": caso["nombre"], "frames": len(frames), "registros": registros, "errores": errores,
            "con_satelite": con_satelite}


def _lo_que_tapa_el_mapa(copia: Path, png: Path) -> dict | None:
    """Píxeles de 35 dBZ o más que el mapa de la gente no muestra, con su lugar.

    Si la versión guarda lo que descarta (data/radar/ecos_descartados.json) se
    usa eso; si no, la máscara fija de antes (config/clutter_rma10.png)."""
    import numpy as np
    from PIL import Image
    try:
        sys.path.insert(0, str(copia))
        with Image.open(png) as im:
            im.load()
            idx = np.asarray(im, dtype=np.int16)
            tr = im.info.get("transparency")
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        from decodificador_rma10_dbz import indices_a_dbz   # escala corregida 01/12/2026
        dbz = np.nan_to_num(indices_a_dbz(idx, tr), nan=-99.0)
        fuerte = (idx >= 64) & (idx != tr) & (dbz >= 26.19)   # 35 de la escala vieja
        tapa = None
        desc = copia / "data/radar/ecos_descartados.json"
        if desc.exists():
            import base64
            import zlib
            datos = json.loads(desc.read_text(encoding="utf-8"))
            texto = (datos.get("frames") or {}).get(png.stem)
            if texto:
                bits = np.unpackbits(np.frombuffer(zlib.decompress(base64.b64decode(texto)), np.uint8))
                tapa = bits[:PX * PX].reshape(PX, PX).astype(bool)
                if png.stem in (datos.get("sin_satelite") or []):
                    with Image.open(copia / "config/clutter_rma10.png") as m:
                        tapa = tapa | (np.asarray(m.convert("L")) > 127)
        if tapa is None:
            with Image.open(copia / "config/clutter_rma10.png") as m:
                tapa = np.asarray(m.convert("L")) > 127
        ys, xs = np.nonzero(fuerte & tapa)
        ys2, xs2 = np.nonzero(fuerte & ~tapa)
        return {"tapados": [pixel_a_latlon(x, y) for y, x in zip(ys[::2], xs[::2])],
                "visibles": [pixel_a_latlon(x, y) for y, x in zip(ys2[::4], xs2[::4])]}
    except Exception:  # noqa: BLE001
        return None


def correr_version(codigo: Path, casos: list[dict], procesos: int, goes: str | None = None) -> dict[str, dict]:
    trabajo = Path(tempfile.mkdtemp(prefix="banco_"))
    try:
        with ProcessPoolExecutor(max_workers=procesos) as ex:
            futuros = {c["nombre"]: ex.submit(correr_caso, str(codigo), c, str(trabajo), goes) for c in casos}
            return {n: f.result() for n, f in futuros.items()}
    finally:
        shutil.rmtree(trabajo, ignore_errors=True)


# ---------------------------------------------------------------- medir

def _etiquetar(celda: dict, sat: list[dict] | None) -> str:
    if not sat:
        return "sin_dato"
    cerca = min(sat, key=lambda t: dist_km((celda["lat"], celda["lon"]), (t["lat"], t["lon"])))
    if dist_km((celda["lat"], celda["lon"]), (cerca["lat"], cerca["lon"])) > UNION_KM:
        return "sin_dato"
    return cerca["etiqueta"]


def medir_seguimiento(regs: list[dict]) -> dict:
    """Cuántas veces una tormenta cambia de número o salta (plan 2, bloque 4).

    Entre imágenes seguidas (5 a 20 min), para cada tormenta presente:
    - número cambiado: deja de aparecer y aparece un número NUEVO a 20 km o
      menos de donde tenía que estar (su posición movida con su movimiento);
    - salto: sigue con su número pero se movió más rápido que 120 km/h
      (dejó de ser la misma tormenta o su centro saltó de una celda a otra).
    """
    pasos = cambiados = saltos = 0
    vistos: set = set()
    for a, b in zip(regs, regs[1:]):
        gap = (de_stamp(b["frame"]) - de_stamp(a["frame"])).total_seconds() / 60.0
        ta = {t["id"]: t for t in a["tracks"]}
        tb = {t["id"]: t for t in b["tracks"]}
        vistos |= set(ta)
        if not 5.0 <= gap <= 20.0:
            continue
        nuevos = [t for k, t in tb.items() if k not in vistos]
        for k, t in ta.items():
            pasos += 1
            if k in tb:
                saltos += math.hypot(tb[k]["x"] - t["x"], tb[k]["y"] - t["y"]) * KM_PX > 120.0 * gap / 60.0
                continue
            px, py = t["x"] + (t["vx"] or 0.0) * gap, t["y"] + (t["vy"] or 0.0) * gap
            cambiados += any(math.hypot(n["x"] - px, n["y"] - py) * KM_PX <= 20.0 for n in nuevos)
    return {"pasos": pasos, "numero_cambiado": cambiados, "saltos": saltos}


def medir(corrida: dict, caso: dict, satelite: dict[str, list[dict]], localidades: list[dict]) -> dict:
    regs = corrida["registros"]
    # 1. Falsas alarmas: celdas de lluvia fuerte (nivel 5-6 del radar, ~46 dBZ
    # o más) y todas las celdas, según el satélite.
    cuenta = defaultdict(int)
    cuenta_fuertes = defaultdict(int)
    dudosas = defaultdict(int)
    frames_con_falsa_fuerte = 0
    for r in regs:
        sat = satelite.get(r["frame"])
        hubo = False
        for c in r["celdas"]:
            e = _etiquetar(c, sat)
            cuenta[e] += 1
            if c.get("dudoso"):
                dudosas[e] += 1
            if (c.get("intensidad") or 0) >= 5:
                cuenta_fuertes[e] += 1
                hubo = hubo or e == "falso"
        frames_con_falsa_fuerte += hubo
    # 1b. El mapa de la gente: ecos de 35 dBZ o más tapados junto a tormentas
    # reales (no debería haber) y visibles junto a ecos falsos (tampoco).
    tapados_reales = visibles_falsos = 0
    for r in regs:
        sat = satelite.get(r["frame"]) or []
        m = r.get("mapa") or {}
        reales = [(t["lat"], t["lon"]) for t in sat if t["etiqueta"] == "real"]
        falsos = [(t["lat"], t["lon"]) for t in sat if t["etiqueta"] == "falso"]
        tapados_reales += 2 * sum(1 for p in m.get("tapados") or []
                                  if any(dist_km(p, q) <= UNION_KM for q in reales))
        visibles_falsos += 4 * sum(1 for p in m.get("visibles") or []
                                   if any(dist_km(p, q) <= UNION_KM for q in falsos)
                                   and not any(dist_km(p, q) <= UNION_KM for q in reales))
    # 2. Detección: tormentas reales guardadas (>= 40 dBZ) con una celda de
    # esta versión a 12 km o menos en la misma imagen.
    reales = detectadas = 0
    perdidas, falsas_fuertes = [], []
    for r in regs:
        for t in satelite.get(r["frame"]) or []:
            if t["etiqueta"] != "real" or (t.get("dbz") or 0) < REAL_DBZ_MIN:
                continue
            reales += 1
            vista = any(dist_km((c["lat"], c["lon"]), (t["lat"], t["lon"])) <= UNION_KM
                        for c in r["celdas"])
            detectadas += vista
            if not vista:
                perdidas.append([r["frame"], round(t["lat"], 3), round(t["lon"], 3), t.get("dbz")])
        for c in r["celdas"]:
            if (c.get("intensidad") or 0) >= 5 and _etiquetar(c, satelite.get(r["frame"])) == "falso":
                falsas_fuertes.append([r["frame"], round(c["lat"], 3), round(c["lon"], 3), c.get("dbz")])
    # 3. Error de posición: dónde decía el movimiento de cada tormenta que iba
    # a estar y dónde estuvo esa misma tormenta (mismo número).
    por_frame = {r["frame"]: {t["id"]: t for t in r["tracks"]} for r in regs}
    errores = {h: [] for h in HORIZONTES}
    for r in regs:
        dt = de_stamp(r["frame"])
        for t in r["tracks"]:
            if t["vx"] is None or t["vy"] is None:
                continue
            for h in HORIZONTES:
                futuro = por_frame.get(stamp(dt + timedelta(minutes=h)), {}).get(t["id"])
                if futuro is None:
                    continue
                px, py = t["x"] + t["vx"] * h, t["y"] + t["vy"] * h
                errores[h].append(math.hypot(px - futuro["x"], py - futuro["y"]) * KM_PX)
    # 4. Anticipación: llegada de una tormenta real (satélite) a cada localidad
    # y cuántos minutos antes la predijo el movimiento de alguna celda.
    anticip, llegadas, avisadas = [], 0, 0
    frames = [r["frame"] for r in regs]
    for loc in localidades:
        radio = loc["radio_km"] + 3.0
        ultima = None
        for f in frames:
            dt = de_stamp(f)
            reales_cerca = [t for t in satelite.get(f) or [] if t["etiqueta"] == "real"
                            and (t.get("dbz") or 0) >= REAL_DBZ_MIN
                            and dist_km((loc["lat"], loc["lon"]), (t["lat"], t["lon"])) <= radio]
            if not reales_cerca:
                continue
            if ultima is not None and (dt - ultima) <= timedelta(minutes=30):
                ultima = dt
                continue
            ultima = dt
            llegadas += 1
            mejor = None
            for f0 in frames:
                t0 = de_stamp(f0)
                if not (dt - timedelta(minutes=ANTICIPACION_MAX_MIN) <= t0 < dt):
                    continue
                for t in por_frame[f0].values():
                    if t["vx"] is None or t["vy"] is None:
                        continue
                    for m in range(0, ANTICIPACION_MAX_MIN + 1, 5):
                        la, lo = pixel_a_latlon(t["x"] + t["vx"] * m, t["y"] + t["vy"] * m)
                        if dist_km((la, lo), (loc["lat"], loc["lon"])) <= radio:
                            llegada_prevista = t0 + timedelta(minutes=m)
                            if abs((llegada_prevista - dt).total_seconds()) <= LLEGADA_TOLERANCIA_MIN * 60:
                                mejor = max(mejor or 0, (dt - t0).total_seconds() / 60.0)
                            break
                if mejor is not None and mejor >= ANTICIPACION_MAX_MIN - 10:
                    break
            if mejor is not None and mejor > 0:
                avisadas += 1
                anticip.append(mejor)
    return {
        "caso": caso["nombre"], "tipo": caso.get("tipo"), "frames": corrida["frames"],
        "imagenes_con_satelite": corrida.get("con_satelite", 0),
        "celdas_con_menos_peso": dict(dudosas),
        "frames_corridos": len(regs), "errores": len(corrida["errores"]),
        "celdas": dict(cuenta), "celdas_fuertes": dict(cuenta_fuertes),
        "frames_con_falsa_fuerte": frames_con_falsa_fuerte,
        "mapa_eco_real_tapado_px": tapados_reales,
        "mapa_eco_falso_visible_px": visibles_falsos,
        "reales": reales, "reales_detectadas": detectadas,
        "deteccion_pct": round(100.0 * detectadas / reales, 1) if reales else None,
        "error_posicion_km": {str(h): {"mediana": mediana(v), "muestras": len(v)} for h, v in errores.items()},
        "llegadas": llegadas, "llegadas_avisadas": avisadas,
        "seguimiento": medir_seguimiento(regs),
        "anticipacion_min": {"mediana": mediana(anticip), "muestras": len(anticip)},
        "primer_error": corrida["errores"][0] if corrida["errores"] else None,
        "perdidas": perdidas[:200],
        "falsas_fuertes": falsas_fuertes[:200],
    }


def totales(medidas: list[dict]) -> dict:
    def suma(clave, sub):
        return sum((m.get(clave) or {}).get(sub, 0) for m in medidas)
    reales = sum(m["reales"] for m in medidas)
    det = sum(m["reales_detectadas"] for m in medidas)
    fuertes_falsas = suma("celdas_fuertes", "falso")
    return {
        "frames": sum(m["frames_corridos"] for m in medidas),
        "errores": sum(m["errores"] for m in medidas),
        "deteccion_pct": round(100.0 * det / reales, 1) if reales else None,
        "reales": reales,
        "celdas_falsas": suma("celdas", "falso"),
        "celdas_fuertes_falsas": fuertes_falsas,
        "celdas_reales": suma("celdas", "real"),
        "frames_con_falsa_fuerte": sum(m["frames_con_falsa_fuerte"] for m in medidas),
        "mapa_eco_real_tapado_px": sum(m["mapa_eco_real_tapado_px"] for m in medidas),
        "mapa_eco_falso_visible_px": sum(m["mapa_eco_falso_visible_px"] for m in medidas),
        "llegadas": sum(m["llegadas"] for m in medidas),
        "llegadas_avisadas": sum(m["llegadas_avisadas"] for m in medidas),
        "seguimiento_pasos": suma("seguimiento", "pasos"),
        "numero_cambiado": suma("seguimiento", "numero_cambiado"),
        "saltos_de_centro": suma("seguimiento", "saltos"),
    }


# ---------------------------------------------------------------- informe

def _fila(nombre, a, b=None, mejor="alto"):
    if b is None:
        return f"  {nombre:<38} {a!s:>10}"
    signo = ""
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and a != b:
        mejora = (a > b) if mejor == "alto" else (a < b)
        signo = "  mejor" if mejora else "  PEOR"
    return f"  {nombre:<38} {b!s:>10} -> {a!s:<10}{signo}"


def informe(nueva: dict, vieja: dict | None) -> str:
    lineas = []
    for caso in nueva["casos"]:
        m = nueva["casos"][caso]
        v = vieja["casos"].get(caso) if vieja else None
        g = lambda d, *k: (lambda x: x)(  # noqa: E731
            __import__("functools").reduce(lambda acc, kk: (acc or {}).get(kk), k, d) if d else None)
        lineas.append(f"\n{caso} ({m['tipo']}, {m['frames_corridos']} imágenes"
                      + (f", {m['imagenes_con_satelite']} con satélite" if m.get("imagenes_con_satelite") else ", sin satélite")
                      + (f", {m['errores']} con error" if m["errores"] else "") + ")")
        filas = [
            ("tormentas reales detectadas (%)", "deteccion_pct", "alto"),
            ("celdas falsas (sin nube encima)", ("celdas", "falso"), "bajo"),
            ("celdas fuertes falsas", ("celdas_fuertes", "falso"), "bajo"),
            ("imágenes con alguna fuerte falsa", "frames_con_falsa_fuerte", "bajo"),
            ("celdas reales", ("celdas", "real"), "alto"),
            ("mapa: píxeles de eco real tapados", "mapa_eco_real_tapado_px", "bajo"),
            ("mapa: píxeles de eco falso visibles", "mapa_eco_falso_visible_px", "bajo"),
            ("error de posición a 10 min (km)", ("error_posicion_km", "10", "mediana"), "bajo"),
            ("error de posición a 30 min (km)", ("error_posicion_km", "30", "mediana"), "bajo"),
            ("tormentas que cambian de número", ("seguimiento", "numero_cambiado"), "bajo"),
            ("saltos de más de 120 km/h", ("seguimiento", "saltos"), "bajo"),
            ("llegadas avisadas", "llegadas_avisadas", "alto"),
            ("anticipación (min, mediana)", ("anticipacion_min", "mediana"), "alto"),
        ]
        for nombre, clave, mejor in filas:
            k = clave if isinstance(clave, tuple) else (clave,)
            a = g(m, *k)
            if a is None and k[0] in ("celdas", "celdas_fuertes"):
                a = 0
            b = g(v, *k) if v else None
            if b is None and v and k[0] in ("celdas", "celdas_fuertes"):
                b = 0
            lineas.append(_fila(nombre, a, b if v else None, mejor))
        if v:
            # Lo que esta versión pierde y la anterior veía (para revisar a mano).
            antes = {(x[0], x[1], x[2]) for x in v.get("perdidas") or []}
            nuevas = [x for x in m.get("perdidas") or [] if (x[0], x[1], x[2]) not in antes]
            for x in nuevas[:10]:
                lineas.append(f"    PERDIDA nueva: imagen {x[0]}, {x[1]}, {x[2]}, {x[3]} dBZ")
            antes_f = {(x[0], x[1], x[2]) for x in v.get("falsas_fuertes") or []}
            for x in [x for x in m.get("falsas_fuertes") or [] if (x[0], x[1], x[2]) not in antes_f][:10]:
                lineas.append(f"    FALSA nueva: imagen {x[0]}, {x[1]}, {x[2]}, {x[3]} dBZ")
    t = nueva["totales"]
    tv = vieja["totales"] if vieja else None
    lineas.append("\nTOTAL")
    for nombre, k, mejor in [("tormentas reales detectadas (%)", "deteccion_pct", "alto"),
                             ("celdas falsas", "celdas_falsas", "bajo"),
                             ("celdas fuertes falsas", "celdas_fuertes_falsas", "bajo"),
                             ("imágenes con alguna fuerte falsa", "frames_con_falsa_fuerte", "bajo"),
                             ("mapa: píxeles de eco real tapados", "mapa_eco_real_tapado_px", "bajo"),
                             ("mapa: píxeles de eco falso visibles", "mapa_eco_falso_visible_px", "bajo"),
                             ("tormentas que cambian de número", "numero_cambiado", "bajo"),
                             ("saltos de más de 120 km/h", "saltos_de_centro", "bajo"),
                             ("llegadas avisadas", "llegadas_avisadas", "alto")]:
        lineas.append(_fila(nombre, t.get(k), tv.get(k) if tv else None, mejor) if tv else _fila(nombre, t.get(k)))
    return "\n".join(lineas)


def evaluar(codigo: Path, casos: list[dict], procesos: int, goes: str | None = None) -> dict:
    dias = {c["desde"][:8] for c in casos} | {c["hasta"][:8] for c in casos}
    satelite = cargar_satelite(dias)
    locs = json.loads(LOCALIDADES.read_text(encoding="utf-8"))["localidades"]
    corridas = correr_version(codigo, casos, procesos, goes)
    medidas = {c["nombre"]: medir(corridas[c["nombre"]], c, satelite, locs) for c in casos}
    return {"codigo": str(codigo), "casos": medidas, "totales": totales(list(medidas.values()))}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--contra", default="origin/main", help="rama o commit a comparar (por defecto main)")
    ap.add_argument("--solo", action="store_true", help="medir solo esta copia")
    ap.add_argument("--casos", default=None, help="nombres separados por coma (por defecto todos)")
    ap.add_argument("--procesos", type=int, default=max(1, min(8, (os.cpu_count() or 2))))
    ap.add_argument("--salida", default=None)
    ap.add_argument("--goes", default=None,
                    help="carpeta con goes_AAAAMMDD.npz (herramientas/historial_goes.py): el procesador "
                         "tiene el satélite y los rayos de cada imagen, como en producción")
    a = ap.parse_args(argv)

    casos = json.loads(CASOS_ARCHIVO.read_text(encoding="utf-8"))["casos"]
    if a.casos:
        pedidos = set(a.casos.split(","))
        casos = [c for c in casos if c["nombre"] in pedidos]
    nueva = evaluar(RAIZ, casos, a.procesos, a.goes)
    vieja = None
    if not a.solo:
        arbol = Path(tempfile.mkdtemp(prefix="banco_ref_"))
        try:
            subprocess.run(["git", "-C", str(RAIZ), "worktree", "add", "--detach", str(arbol), a.contra],
                           check=True, capture_output=True, text=True)
            vieja = evaluar(arbol, casos, a.procesos, a.goes)
        finally:
            subprocess.run(["git", "-C", str(RAIZ), "worktree", "remove", "--force", str(arbol)],
                           capture_output=True, text=True)
            shutil.rmtree(arbol, ignore_errors=True)
    print(("Esta versión" if vieja is None else f"{a.contra} -> esta versión") + ":")
    print(informe(nueva, vieja))
    if a.salida:
        Path(a.salida).parent.mkdir(parents=True, exist_ok=True)
        Path(a.salida).write_text(json.dumps({"nueva": nueva, "anterior": vieja}, ensure_ascii=False, indent=1),
                                  encoding="utf-8")
    return 1 if nueva["totales"]["errores"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
