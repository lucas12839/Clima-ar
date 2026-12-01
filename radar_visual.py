"""Radar para la gente: imagen limpia y suave del RMA10 para el mapa.

Solo es para mirar. La estructura (detector, seguimiento, nowcast) sigue
usando el PNG crudo de SINARAME sin ningún cambio.

Pasos:
  1. Índice de la paleta RMA10 -> dBZ (misma fórmula que
     scripts/decodificador_rma10_dbz.py, escala corregida el 01/12/2026).
  2. Se sacan los falsos ecos fijos (config/clutter_rma10.png), los ecos
     por debajo de la lluvia débil y los píxeles sueltos.
  3. Se agranda al doble con suavizado leve: los núcleos fuertes no se
     achican ni se corren (el suavizado se aplica al borde, no al máximo).
  4. Se pinta con una escala de colores clásica y transparencia.
"""

from __future__ import annotations

import io
import math
from pathlib import Path

import numpy as np
from PIL import Image

import sys as _sys

_sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))
# Una sola escala para toda la estructura (corregida el 01/12/2026).
from decodificador_rma10_dbz import (  # noqa: E402
    DBZ_MAX, DBZ_MIN, INDICE_ECO_MIN as INDICE_MIN, PALETTE_INDEX_MAX as INDICE_MAX,
    indices_a_dbz,
)

# Anclas de la paleta RMA10 validada (decodificador_rma10_dbz.py).
ANCLAS = {
    64: (57, 113, 163),
    104: (77, 225, 51),
    167: (203, 0, 27),
    207: (255, 255, 255),
}

# Cuadro del mapa: el mismo que usa la estructura para pasar de píxel a
# latitud/longitud (app._pixel_a_latlon, rma10_features: 110,574 km por grado
# de latitud y 111,32 x cos(lat) de longitud, 240 km del radar).
RADAR_LAT = -38.7342
RADAR_LON = -62.1654
RADIO_KM = 240.0
LAT_NORTE = RADAR_LAT + RADIO_KM / 110.574
LAT_SUR = RADAR_LAT - RADIO_KM / 110.574
LON_OESTE = RADAR_LON - RADIO_KM / (111.320 * math.cos(math.radians(RADAR_LAT)))
LON_ESTE = RADAR_LON + RADIO_KM / (111.320 * math.cos(math.radians(RADAR_LAT)))

# 01/12/2026: con la escala de dBZ corregida, los cortes y colores del mapa son
# los mismos píxeles de antes con su valor real (antes 10 / 20 / 27 / 35 / 40 /
# 45 / 50 / 57 / 62 / 68 dBZ): el mapa se ve igual, solo cambian los números.
UMBRAL_VISIBLE_DBZ = 8.5    # desde lluvia débil / llovizna
ESCALA = 2                  # 512 -> 1024 px

# dBZ, (R, G, B, opacidad 0-255)
COLORES = [
    # 01/12/2026: azules más fuertes (pedido de Lucas): la lluvia débil y
    # moderada casi no se veía sobre el mapa oscuro.
    (8.5, (90, 190, 255, 175)),
    (15.6, (20, 120, 255, 215)),
    (20.5, (25, 190, 110, 220)),
    (26.2, (40, 200, 40, 210)),
    (29.7, (255, 230, 40, 220)),
    (33.3, (255, 160, 20, 228)),
    (36.8, (245, 50, 30, 236)),
    (41.8, (190, 20, 60, 240)),
    (45.3, (210, 40, 220, 245)),
    (49.5, (255, 255, 255, 250)),
]


def _paleta_valida(img: Image.Image) -> bool:
    pal = img.getpalette()
    if img.mode != "P" or not pal:
        return False
    for i, rgb in ANCLAS.items():
        if tuple(pal[i * 3:i * 3 + 3]) != rgb:
            return False
    return True


def decodificar(img: Image.Image) -> np.ndarray | None:
    if not _paleta_valida(img):
        return None
    return indices_a_dbz(np.asarray(img, dtype=np.int16), img.info.get("transparency"))


def _mascara_clutter(path: Path | None, shape) -> np.ndarray:
    if path is None or not path.is_file():
        return np.zeros(shape, dtype=bool)
    with Image.open(path) as m:
        mask = np.asarray(m.convert("L")) > 127
    return mask if mask.shape == shape else np.zeros(shape, dtype=bool)


def _vecinos(mask: np.ndarray) -> np.ndarray:
    p = np.pad(mask.astype(np.int8), 1)
    h, w = mask.shape
    total = np.zeros((h, w), dtype=np.int8)
    for dy in range(3):
        for dx in range(3):
            if dy == 1 and dx == 1:
                continue
            total += p[dy:dy + h, dx:dx + w]
    return total


def limpiar(dbz: np.ndarray, clutter: np.ndarray) -> np.ndarray:
    campo = np.nan_to_num(dbz, nan=0.0)
    campo[clutter] = 0.0
    campo[campo < UMBRAL_VISIBLE_DBZ] = 0.0
    eco = campo > 0
    # Píxel suelto (sin ningún vecino con eco): ruido, no lluvia.
    campo[eco & (_vecinos(eco) == 0)] = 0.0
    return campo


def _colorear(campo: np.ndarray) -> np.ndarray:
    xs = np.array([c[0] for c in COLORES], dtype=np.float32)
    rgba = np.zeros(campo.shape + (4,), dtype=np.float32)
    for k in range(4):
        ys = np.array([c[1][k] for c in COLORES], dtype=np.float32)
        rgba[..., k] = np.interp(campo, xs, ys)
    rgba[campo < UMBRAL_VISIBLE_DBZ - 2.0] = 0.0
    # Borde suave entre 8 y 10 dBZ en vez de un corte en escalera.
    borde = (campo >= UMBRAL_VISIBLE_DBZ - 2.0) & (campo < UMBRAL_VISIBLE_DBZ)
    rgba[..., 3][borde] *= (campo[borde] - (UMBRAL_VISIBLE_DBZ - 2.0)) / 2.0
    return np.clip(rgba, 0, 255).astype(np.uint8)


def suavizar(campo: np.ndarray) -> np.ndarray:
    """Agranda y suaviza promediando solo entre píxeles con eco.

    El radar crudo viene salpicado (huecos sin dato entre píxeles con
    lluvia). Un promedio común mezclaría la lluvia con esos huecos y la
    haría desaparecer; acá cada punto toma el promedio de los ecos que
    tiene alrededor, y se muestra solo donde hay suficiente eco cerca.
    """
    import cv2

    h, w = campo.shape
    eco = (campo > 0).astype(np.float32)
    sigma = 1.3
    suma = cv2.GaussianBlur(campo, (0, 0), sigma)
    peso = cv2.GaussianBlur(eco, (0, 0), sigma)
    with np.errstate(invalid="ignore", divide="ignore"):
        prom = np.where(peso > 1e-3, suma / peso, 0.0).astype(np.float32)
    # Cobertura: cuánto eco hay alrededor (0 a 1). Con poca cobertura
    # el borde se desvanece en vez de cortarse en escalera.
    grande = cv2.resize(prom, (w * ESCALA, h * ESCALA), interpolation=cv2.INTER_LINEAR)
    cob = cv2.resize(peso, (w * ESCALA, h * ESCALA), interpolation=cv2.INTER_LINEAR)
    # Los núcleos fuertes conservan su valor máximo real.
    crudo = cv2.resize(campo, (w * ESCALA, h * ESCALA), interpolation=cv2.INTER_NEAREST)
    fuerte = crudo >= 26.2   # 35 en la escala vieja: los mismos píxeles
    grande[fuerte] = np.maximum(grande[fuerte], crudo[fuerte])
    grande[cob < 0.22] = 0.0
    return grande


def _y_mercator(lat):
    return np.log(np.tan(np.pi / 4 + np.radians(lat) / 2))


def filas_mercator(campo: np.ndarray, nearest: bool = False) -> np.ndarray:
    """Pasa las filas de la grilla del radar (lineales en km) a las del mapa.

    El mapa web (Leaflet) estira la imagen en proyección Mercator: con las
    filas lineales en km, todo lo que está entre el borde norte y el sur se
    dibujaba hasta 3,6 km más al sur (en el centro, sobre Bahía Blanca).
    30/11/2026, bloque 10. Cada fila de salida toma la fila del radar que
    está en su misma latitud. Las columnas ya son lineales en longitud.
    """
    import cv2

    h, w = campo.shape[:2]
    yn, ys = _y_mercator(LAT_NORTE), _y_mercator(LAT_SUR)
    y = yn - (yn - ys) * (np.arange(h, dtype=np.float64) + 0.5) / h
    lat = np.degrees(2 * np.arctan(np.exp(y)) - np.pi / 2)
    fila = (LAT_NORTE - lat) / (LAT_NORTE - LAT_SUR) * h - 0.5
    mapa_y = np.repeat(fila[:, None], w, axis=1).astype(np.float32)
    mapa_x = np.repeat(np.arange(w, dtype=np.float32)[None, :], h, axis=0)
    return cv2.remap(campo, mapa_x, mapa_y,
                     cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def imagen_mapa(png: Path, clutter_png: Path | None = None, descartados: np.ndarray | None = None) -> bytes | None:
    """PNG RGBA listo para el mapa, o None si la paleta no es la RMA10.

    `descartados`: lo que la estructura no usó en esa imagen (ecos fijos y
    ecos sin nube encima, procesador_radar.guardar_descartados). Si está, se
    usa en lugar de la máscara fija: así una tormenta real que pasa sobre las
    sierras se ve, y un eco falso que la estructura descartó no (30/11/2026)."""
    with Image.open(png) as img:
        img.load()
        dbz = decodificar(img)
    if dbz is None:
        return None
    if descartados is not None and descartados.shape == dbz.shape:
        quitar = descartados
    else:
        quitar = _mascara_clutter(clutter_png, dbz.shape)
    campo = limpiar(dbz, quitar)
    rgba = _colorear(filas_mercator(suavizar(campo)))
    buf = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, format="PNG", optimize=True)
    return buf.getvalue()
