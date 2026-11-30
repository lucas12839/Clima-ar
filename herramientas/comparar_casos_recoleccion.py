#!/usr/bin/env python3
"""Compara casos con lluvia/tormenta MEDIDA con lo que vio su radar (bloque 4).

Solo LEE las imágenes del recolector (/var/lib/climaar-recoleccion). No escribe
nada ahí ni en el proyecto. No es parte de producción (rama analisis-recoleccion).

Para cada caso confirmado (lugar, ventana horaria y lo que se midió en tierra)
calcula con las imágenes crudas de SINARAME de ESE radar:

  - lluvia estimada por el radar en el lugar (mm, fórmula Marshall-Palmer
    Z = 200 R^1.6, con tope en 55 dBZ para que el granizo no infle la lluvia)
  - dBZ máximo sobre el lugar y minutos con >= 45 / 50 / 55 dBZ
  - la celda que pasó por el lugar en su momento más intenso: área >= 40 y
    >= 50 dBZ, si es alargada (línea organizada) y cuántos frames seguidos
    tuvo núcleo >= 50 dBZ cerca (persistencia)
  - distancia al radar y a qué altura pasa el haz ahí (lejos se ve más débil)

Cuidados por radar (cada uno tiene su terreno y sus ecos fijos):
  - se quitan los ecos fijos con la máscara de ESE radar (mascara_ecos_fijos.png)
    y además lo que tiene eco en más del 20 % de las imágenes (terreno);
  - nunca se mezcla la geografía de un radar con otro: cada caso usa solo su radar;
  - los primeros 5 km alrededor del radar no se usan.

Uso en el VPS (por SSH):
  /opt/Clima-ar/.venv-ia/bin/python /tmp/comparar.py
  (opcional) --casos otro.json  --destino /var/lib/climaar-recoleccion
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from PIL import Image

RADIO_KM = 240.0
CENTRO_EXCLUIDO_KM = 5.0
RADIO_PUNTO_KM = 3.0        # zona que representa a un pluviómetro
RADIO_ZONA_KM = 10.0        # zona del lugar (para el máximo y la celda)
TOPE_LLUVIA_DBZ = 55.0      # arriba de esto suele haber granizo: no suma más lluvia
MAX_HUECO_MIN = 20.0        # un frame representa como mucho 20 min de lluvia

# Ubicación de cada radar. RMA1 es la oficial (INVAP); las demás son la del
# pueblo donde está el radar (error de unos pocos km, se avisa en la salida).
RADARES = {
    "RMA1": ("Córdoba", -31.4413, -64.1919, True),
    "RMA4": ("Resistencia", -27.4497, -59.0561, False),
    "RMA3": ("Las Lomitas", -24.7100, -60.5900, False),
    "RMA13": ("Las Lajitas", -24.7300, -64.2500, False),
    "RMA16": ("Tostado", -29.2330, -61.7670, False),
}

# Casos con mediciones en tierra (búsqueda del 30/11/2026). Hora argentina.
# Donde hay dato del SMN, manda el SMN (decisión de Lucas, 30/11).
# "mm" = lluvia medida en esa ventana; "tipo": lluvia_fuerte | sin_lluvia | severa.
CASOS = [
    {"id": "resistencia-24-11", "radar": "RMA4", "lugar": "Resistencia", "lat": -27.4514, "lon": -58.9867,
     "desde": "2026-11-23 09:00", "hasta": "2026-11-24 09:00", "mm": 57, "tipo": "lluvia_fuerte",
     "fuente": "SMN y CEDEI Chaco (dato oficial; la policía informó 20 mm hasta las 7). Ventana de 9 a 9"},
    {"id": "cerrito-24-11", "radar": "RMA4", "lugar": "Isla del Cerrito", "lat": -27.2930, "lon": -58.6170,
     "desde": "2026-11-23 20:00", "hasta": "2026-11-24 07:00", "mm": 32, "tipo": "lluvia_fuerte",
     "fuente": "Policía del Chaco, hasta las 7"},
    {"id": "vilelas-24-11", "radar": "RMA4", "lugar": "Puerto Vilelas", "lat": -27.5140, "lon": -58.9380,
     "desde": "2026-11-23 20:00", "hasta": "2026-11-24 07:00", "mm": 27, "tipo": "lluvia_fuerte",
     "fuente": "Policía del Chaco, hasta las 7"},
    {"id": "pampaindio-24-11", "radar": "RMA4", "lugar": "Pampa del Indio", "lat": -26.0500, "lon": -59.9400,
     "desde": "2026-11-23 20:00", "hasta": "2026-11-24 07:00", "mm": 35, "tipo": "lluvia_fuerte",
     "fuente": "Policía del Chaco, hasta las 7"},
    {"id": "villaangela-24-11", "radar": "RMA4", "lugar": "Villa Ángela", "lat": -27.5730, "lon": -60.7150,
     "desde": "2026-11-23 20:00", "hasta": "2026-11-24 07:00", "mm": 4, "tipo": "sin_lluvia",
     "fuente": "Policía del Chaco, hasta las 7"},
    {"id": "saenzpena-24-11", "radar": "RMA4", "lugar": "Sáenz Peña", "lat": -26.7850, "lon": -60.4390,
     "desde": "2026-11-23 20:00", "hasta": "2026-11-24 07:00", "mm": 0, "tipo": "sin_lluvia",
     "fuente": "Noticiero 9: 'casi no tuvieron precipitaciones'"},
    {"id": "sanmartin-24-11", "radar": "RMA4", "lugar": "General San Martín (Chaco)", "lat": -26.5370, "lon": -59.3420,
     "desde": "2026-11-24 07:00", "hasta": "2026-11-25 07:00", "mm": 96, "tipo": "lluvia_fuerte",
     "fuente": "Pórtico Noticias, martes 24/11"},
    {"id": "latigra-24-11", "radar": "RMA4", "lugar": "La Tigra", "lat": -27.1080, "lon": -60.5880,
     "desde": "2026-11-24 07:00", "hasta": "2026-11-25 07:00", "mm": 78, "tipo": "lluvia_fuerte",
     "fuente": "Pórtico Noticias, martes 24/11"},
    {"id": "solari-24-11", "radar": "RMA4", "lugar": "Capitán Solari", "lat": -26.8030, "lon": -59.5600,
     "desde": "2026-11-24 07:00", "hasta": "2026-11-25 07:00", "mm": 70, "tipo": "lluvia_fuerte",
     "fuente": "Pórtico Noticias, martes 24/11"},
    {"id": "formosa-27-11", "radar": "RMA4", "lugar": "Formosa (capital)", "lat": -26.1850, "lon": -58.1750,
     "desde": "2026-11-27 07:00", "hasta": "2026-11-27 13:00", "mm": 125, "tipo": "lluvia_fuerte",
     "fuente": "Policía de Formosa, 7 a 13 h (134 mm de 7 a 17 h)"},
]


# ---------- lectura de imágenes (misma paleta que Bahía, se valida) ----------
ANCLAS = {64: (57, 113, 163), 88: (40, 151, 198), 104: (77, 225, 51), 136: (225, 228, 57),
          167: (203, 0, 27), 191: (234, 0, 234), 207: (255, 255, 255)}


def _tabla_dbz() -> np.ndarray:
    i = np.arange(256, dtype=np.float32)
    d = -15.0 + (i - 64) / (207 - 64) * 90.0
    d[i <= 64] = -15.0
    d[i >= 207] = 75.0
    return d


TABLA = _tabla_dbz()


def leer_dbz(ruta: Path) -> np.ndarray:
    with Image.open(ruta) as img:
        if img.mode != "P":
            raise ValueError("modo")
        pal = img.getpalette() or []
        for k, rgb in ANCLAS.items():
            if tuple(pal[k * 3:k * 3 + 3]) != rgb:
                raise ValueError("paleta distinta")
        transp = img.info.get("transparency")
        idx = np.asarray(img)
    dbz = TABLA[idx].copy()
    if isinstance(transp, int):
        dbz[idx == transp] = np.nan
    dbz[dbz <= -15.0] = np.nan
    return dbz


# ---------- geometría (radar en el centro, 240 km al borde) ----------
def latlon_a_px(lat0, lon0, lat, lon, ancho, alto):
    r = 6371.0
    p0, p1 = math.radians(lat0), math.radians(lat)
    dl = math.radians(lon - lon0)
    dist = 2 * r * math.asin(math.sqrt(math.sin((p1 - p0) / 2) ** 2 + math.cos(p0) * math.cos(p1) * math.sin(dl / 2) ** 2))
    rumbo = math.atan2(math.sin(dl) * math.cos(p1), math.cos(p0) * math.sin(p1) - math.sin(p0) * math.cos(p1) * math.cos(dl))
    este, norte = dist * math.sin(rumbo), dist * math.cos(rumbo)
    cx, cy = (ancho - 1) / 2.0, (alto - 1) / 2.0
    return cx + este / RADIO_KM * cx, cy - norte / RADIO_KM * cy, dist


def altura_haz_km(dist_km, elev_grados=0.5, altura_radar_km=0.1):
    """Altura del centro del haz (tierra de 4/3)."""
    re = 4.0 / 3.0 * 6371.0
    e = math.radians(elev_grados)
    return math.sqrt(dist_km ** 2 + re ** 2 + 2 * dist_km * re * math.sin(e)) - re + altura_radar_km


def lluvia_mm_h(dbz: np.ndarray, tope: float = TOPE_LLUVIA_DBZ) -> np.ndarray:
    d = np.clip(np.nan_to_num(dbz, nan=-99.0), None, tope)
    z = np.power(10.0, d / 10.0)
    r = np.power(z / 200.0, 1.0 / 1.6)
    r[d < 15.0] = 0.0          # menos de 15 dBZ: llovizna o nada, no suma
    return r


def celda_en(dbz, mascara_zona, umbral):
    """Celda continua (>= umbral) que toca la zona del lugar; devuelve su máscara o None."""
    from scipy import ndimage

    bin_ = np.nan_to_num(dbz, nan=-99.0) >= umbral
    et, n = ndimage.label(bin_)
    if n == 0:
        return None
    ids = np.unique(et[mascara_zona & bin_])
    ids = ids[ids > 0]
    if ids.size == 0:
        return None
    return np.isin(et, ids)


def alargamiento(celda):
    """Largo / ancho de la celda (> 3 = línea organizada)."""
    ys, xs = np.nonzero(celda)
    if ys.size < 5:
        return 1.0
    cov = np.cov(np.vstack([xs, ys]).astype(float))
    ev = np.sort(np.linalg.eigvalsh(cov))
    return float(math.sqrt(max(ev[1], 1e-6) / max(ev[0], 1e-6)))


def hora_archivo(p: Path) -> datetime:
    return datetime.strptime(p.stem, "%Y%m%d%H%M%S")


ECO_FIJO_DBZ = 25.0      # el aire claro (insectos, humedad) queda por debajo
MARGEN_SOBRE_FIJO_DB = 10.0
MUESTRA_MEDIANA = 150


def mascara_radar(carpeta: Path, archivos: list[Path], forma):
    """Ecos fijos de ESTE radar, sin tapar lluvia que pasa por encima.

    30/11: la máscara del recolector (cualquier eco en el 65 % de 2 días) tapaba
    el 10 % de la imagen de Resistencia, incluido el aire claro de verano cerca
    del radar, y con eso tapaba lluvia real. Ahora:
      - eco fijo = la MEDIANA del lugar (en toda la semana) es >= 25 dBZ;
      - sobre un eco fijo, lo que supere su valor de siempre en 10 dB o más es
        lluvia de verdad y se usa (no se tapa).
    Devuelve (nivel de eco fijo por píxel en dBZ o nan, ...)."""
    paso = max(1, len(archivos) // MUESTRA_MEDIANA)
    pila = []
    for p in archivos[::paso]:
        try:
            d = leer_dbz(p)
        except Exception:
            continue
        if d.shape != forma:
            continue
        pila.append(np.nan_to_num(d, nan=-20.0).astype(np.int8))
    nivel = np.full(forma, np.nan, dtype=np.float32)
    propia = 0.0
    mpng = carpeta / "mascara_ecos_fijos.png"
    if mpng.exists():
        with Image.open(mpng) as im:
            propia = float((np.asarray(im.convert("L")) > 127).mean())
    if len(pila) >= 20:
        arr = np.stack(pila)
        k = arr.shape[0] // 2
        med = np.partition(arr, k, axis=0)[k].astype(np.float32)
        fijo = med >= ECO_FIJO_DBZ
        nivel[fijo] = med[fijo]
    return nivel, mpng.exists(), len(pila), propia, float(np.isfinite(nivel).mean())


def quitar_fijos(d: np.ndarray, nivel: np.ndarray) -> np.ndarray:
    tapar = np.isfinite(nivel) & ~(np.nan_to_num(d, nan=-99.0) >= nivel + MARGEN_SOBRE_FIJO_DB)
    d[tapar] = np.nan
    return d


def analizar_caso(caso, destino: Path, cache: dict):
    radar = caso["radar"]
    nombre_radar, rlat, rlon, oficial = RADARES[radar]
    carpeta = destino / radar
    desde = datetime.strptime(caso["desde"], "%Y-%m-%d %H:%M")
    hasta = datetime.strptime(caso["hasta"], "%Y-%m-%d %H:%M")
    if radar not in cache:
        todos = sorted(p for p in carpeta.glob("*/*.png") if p.stem.isdigit() and len(p.stem) == 14)
        cache[radar] = {"todos": todos}
    todos = cache[radar]["todos"]
    # Un frame antes del inicio para saber cuánto tiempo representa el primero.
    sel = [p for p in todos if desde - timedelta(minutes=MAX_HUECO_MIN) <= hora_archivo(p) <= hasta]
    if not sel:
        return {"id": caso["id"], "error": f"sin imágenes de {radar} en esa ventana"}
    d0 = None
    for p in sel:
        try:
            d0 = leer_dbz(p)
            break
        except Exception:
            continue
    if d0 is None:
        return {"id": caso["id"], "error": "imágenes ilegibles (¿paleta distinta?)"}
    alto, ancho = d0.shape
    if "mascara" not in cache[radar]:
        (cache[radar]["mascara"], cache[radar]["con_png"], cache[radar]["n_muestra"],
         cache[radar]["pct_propia"], cache[radar]["pct_terreno"]) = mascara_radar(carpeta, todos, d0.shape)
    nivel = cache[radar]["mascara"]
    yy, xx = np.indices(d0.shape)
    cx, cy = (ancho - 1) / 2.0, (alto - 1) / 2.0
    kmpx = RADIO_KM / cx
    centro = np.hypot(yy - cy, xx - cx) * kmpx <= CENTRO_EXCLUIDO_KM
    px, py, dist = latlon_a_px(rlat, rlon, caso["lat"], caso["lon"], ancho, alto)
    if dist > RADIO_KM - 5:
        return {"id": caso["id"], "error": f"fuera del alcance de {radar} ({dist:.0f} km)"}
    dpx = np.hypot(yy - py, xx - px) * kmpx
    punto, zona = dpx <= RADIO_PUNTO_KM, dpx <= RADIO_ZONA_KM
    fijo_en_punto = float((np.isfinite(nivel) | centro)[punto].mean())

    mm, prev, n_ok, malos, cubierto = 0.0, None, 0, 0, 0.0
    mm53 = 0.0
    incrementos = []   # (hora, mm de ese tramo)
    max_punto, min45, min50, min55 = -99.0, 0.0, 0.0, 0.0
    mejor = None   # (dbz max en zona, frame)
    serie50 = []
    for p in sel:
        t = hora_archivo(p)
        try:
            d = leer_dbz(p)
        except Exception:
            malos += 1
            continue
        if d.shape != d0.shape:
            malos += 1
            continue
        d = quitar_fijos(d, nivel)
        d[centro] = np.nan
        if prev is not None and t > desde:
            dt = min((t - max(prev, desde)).total_seconds() / 60.0, MAX_HUECO_MIN)
            r = float(np.nanmean(np.where(punto, lluvia_mm_h(d), np.nan)))
            mm += r * dt / 60.0
            cubierto += dt
            mm53 += float(np.nanmean(np.where(punto, lluvia_mm_h(d, 53.0), np.nan))) * dt / 60.0
            incrementos.append((t, r * dt / 60.0))
            dp = np.nan_to_num(d[punto], nan=-99.0)
            pmax = float(dp.max()) if dp.size else -99.0
            if pmax >= 45:
                min45 += dt
            if pmax >= 50:
                min50 += dt
            if pmax >= 55:
                min55 += dt
            max_punto = max(max_punto, pmax)
            zmax = float(np.nan_to_num(d[zona], nan=-99.0).max())
            if mejor is None or zmax > mejor[0]:
                mejor = (zmax, t, d)
            cerca = np.hypot(yy - py, xx - px) * kmpx <= 20.0
            serie50.append(float(np.nan_to_num(d[cerca], nan=-99.0).max()) >= 50.0)
            n_ok += 1
        prev = t
    res = {"id": caso["id"], "lugar": caso["lugar"], "radar": f"{nombre_radar} ({radar})",
           "dist_km": round(dist), "haz_km": round(altura_haz_km(dist), 1),
           "frames": n_ok, "malos": malos,
           "cobertura": round(100 * cubierto / max((hasta - desde).total_seconds() / 60.0, 1)), "medido_mm": caso["mm"], "radar_mm": round(mm, 1),
           "max_dbz": round(max_punto, 1), "min45": int(min45), "min50": int(min50), "min55": int(min55),
           "tipo": caso["tipo"], "fijo_en_punto": round(fijo_en_punto, 2),
           "radar_oficial": oficial, "mascara_png": cache[radar]["con_png"]}
    # Máximo acumulado en 1, 3 y 6 h (para el corte de "lluvia severa").
    for horas in (1, 3, 6):
        mejor_acum = 0.0
        for i, (t0, _) in enumerate(incrementos):
            acum = sum(v for t, v in incrementos[i:] if t - t0 < timedelta(hours=horas))
            mejor_acum = max(mejor_acum, acum)
        res[f"max_{horas}h_mm"] = round(mejor_acum, 1)
    res["radar_mm_tope53"] = round(mm53, 1)
    # Persistencia del núcleo >= 50 dBZ (frames seguidos, máximo).
    rach, mx = 0, 0
    for v in serie50:
        rach = rach + 1 if v else 0
        mx = max(mx, rach)
    res["nucleo50_frames_seguidos"] = mx
    if mejor is not None and mejor[0] >= 40:
        zmax, t, d = mejor
        c40 = celda_en(d, zona, 40.0)
        c50 = celda_en(d, zona, 50.0)
        res.update({
            "pico_hora": t.strftime("%d/%m %H:%M"), "pico_dbz": round(zmax, 1),
            "celda40_km2": round(float(c40.sum()) * kmpx * kmpx) if c40 is not None else 0,
            "celda50_km2": round(float(c50.sum()) * kmpx * kmpx) if c50 is not None else 0,
            "alargada": round(alargamiento(c40), 1) if c40 is not None else 1.0,
        })
    return res


def imprimir(r):
    if "error" in r:
        print(f"- {r['id']}: {r['error']}")
        return
    cociente = f"{r['radar_mm'] / r['medido_mm']:.2f}" if r["medido_mm"] else "-"
    print(f"- {r['lugar']} [{r['radar']}, {r['dist_km']} km, haz a {r['haz_km']} km]"
          f"{'' if r['radar_oficial'] else ' (posición del radar aprox.)'}")
    print(f"  medido {r['medido_mm']} mm | radar {r['radar_mm']} mm (x{cociente}) | máx {r['max_dbz']} dBZ"
          f" | min >=45/50/55: {r['min45']}/{r['min50']}/{r['min55']} | {r['cobertura']} % del tiempo con radar"
          f"{' (' + str(r['malos']) + ' malos)' if r['malos'] else ''}")
    print(f"  máximo en 1/3/6 h: {r['max_1h_mm']}/{r['max_3h_mm']}/{r['max_6h_mm']} mm | con tope 53 dBZ (producción): {r['radar_mm_tope53']} mm")
    if "pico_hora" in r:
        print(f"  pico {r['pico_hora']} {r['pico_dbz']} dBZ | celda>=40 {r['celda40_km2']} km² | >=50 "
              f"{r['celda50_km2']} km² | largo/ancho {r['alargada']} | núcleo>=50 seguido {r['nucleo50_frames_seguidos']} frames")
    if r["cobertura"] < 80:
        print("  OJO: faltan imágenes en la ventana: la lluvia del radar queda corta")
    if r["fijo_en_punto"] > 0.3:
        print(f"  ({int(r['fijo_en_punto'] * 100)} % del punto con eco fijo: ahí solo cuenta lo que lo supera en 10 dB)")


def main() -> int:
    a = argparse.ArgumentParser()
    a.add_argument("--destino", default="/var/lib/climaar-recoleccion")
    a.add_argument("--casos", default=None, help="JSON con casos (por defecto, los de adentro)")
    a.add_argument("--json", action="store_true", help="salida en JSON (una línea)")
    args = a.parse_args()
    casos = json.loads(Path(args.casos).read_text(encoding="utf-8")) if args.casos else CASOS
    cache: dict = {}
    salida = [analizar_caso(c, Path(args.destino), cache) for c in casos]
    if args.json:
        print(json.dumps(salida, ensure_ascii=False, separators=(",", ":")))
        return 0
    print("== Casos medidos vs. su radar (crudo SINARAME, sin ecos fijos de cada radar)")
    for r in salida:
        imprimir(r)
    for radar, c in cache.items():
        if "mascara" in c:
            print(f"[{radar}] máscara vieja del recolector: {c['pct_propia'] * 100:.1f} % de la imagen (no usada); "
                  f"eco fijo nuevo (mediana >= 25 dBZ): {c['pct_terreno'] * 100:.1f} % ({c['n_muestra']} imágenes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
