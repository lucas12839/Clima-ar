"""Satélite para mirar: nubes de GOES-19 (canal 13) sobre el mapa del radar.

Solo es para la vista Meteorólogos. La estructura sigue leyendo el satélite
como siempre; esto no guarda nada ni cambia ningún dato.

El canal 13 mide la temperatura del tope de la nube: cuanto más fría, más
alta y más desarrollada la nube. Se pasa a la grilla del radar (512 x 512,
240 km, con el paralaje corregido, igual que el control de falsos ecos) y se
pinta con la escala infrarroja realzada de uso habitual.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image

RAIZ = Path(__file__).resolve().parent
ESCALA = 2  # 512 -> 1024 px, igual que el radar limpio

# °C, (R, G, B, opacidad). Lo más tibio (suelo o nube baja) casi no se ve.
COLORES = [
    (20.0, (0, 0, 0, 0)),
    (8.0, (120, 120, 120, 40)),
    (0.0, (160, 160, 160, 110)),
    (-15.0, (205, 205, 205, 170)),
    (-30.0, (240, 240, 240, 200)),
    (-35.0, (90, 200, 240, 215)),
    (-45.0, (30, 90, 230, 225)),
    (-55.0, (40, 190, 70, 230)),
    (-62.0, (250, 230, 40, 235)),
    (-70.0, (240, 60, 30, 240)),
    (-78.0, (200, 30, 200, 245)),
    (-90.0, (255, 255, 255, 250)),
]


def _grilla(lat, lon, temp_c) -> np.ndarray:
    scripts = str(RAIZ / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    import corrector_tiempo_real as ct

    return ct.grilla_satelite(lat, lon, temp_c, (512, 512))


def _colorear(temp: np.ndarray) -> np.ndarray:
    xs = np.array([c[0] for c in COLORES][::-1], dtype=np.float32)
    rgba = np.zeros(temp.shape + (4,), dtype=np.float32)
    t = np.where(np.isfinite(temp), temp, 99.0)
    for k in range(4):
        ys = np.array([c[1][k] for c in COLORES][::-1], dtype=np.float32)
        rgba[..., k] = np.interp(t, xs, ys)
    rgba[~np.isfinite(temp)] = 0.0
    return np.clip(rgba, 0, 255).astype(np.uint8)


def grilla_temperatura(lat, lon, temp_c) -> np.ndarray:
    """Temperatura MEDIDA del tope (°C) en la grilla del radar (512 x 512, paralaje corregido)."""
    return _grilla(np.asarray(lat), np.asarray(lon), np.asarray(temp_c, np.float32))


# Lectura de la cruz del mapa (plan 2, 02/12/2026). El canal 13 mide la temperatura del
# tope; con ella sola no se distingue un cirro de un yunque de tormenta (los dos son
# fríos), por eso los nombres dicen "puede ser". Cortes por la física de la nube: el
# hielo aparece bajo -20 °C y por debajo de -40 °C ya no queda agua líquida; una
# tormenta desarrollada en la región tiene topes de -50 °C o menos y las profundas
# pasan los -65 °C (topes que llegan a la tropopausa, ~12 km).
TIPOS_TOPE = [
    (5.0, "despejado o nube muy baja (mide el suelo o un tope bajo)"),
    (-10.0, "nube baja"),
    (-30.0, "nube media"),
    (-50.0, "nube alta: puede ser cirro o una nube que crece"),
    (-65.0, "tope muy frío: puede ser tormenta (cumulonimbo) o cirro espeso"),
    (-999.0, "tope de tormenta profunda (o yunque muy alto)"),
]


def tipo_de_tope(temp_c: float) -> str:
    for corte, nombre in TIPOS_TOPE:
        if temp_c >= corte:
            return nombre
    return TIPOS_TOPE[-1][1]


def leer_punto(grilla: np.ndarray, lat: float, lon: float) -> float | None:
    """Temperatura del tope en un punto (el píxel de la grilla del radar), o None."""
    scripts = str(RAIZ / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    import corrector_tiempo_real as ct

    h, w = grilla.shape
    x, y = ct.a_pixel(lat, lon, w, h)
    xi, yi = int(round(float(x))), int(round(float(y))
    )
    if not (0 <= xi < w and 0 <= yi < h):
        return None
    # Detrás de una nube muy alta la corrección de paralaje deja huecos sin medición: se toma
    # el píxel medido más cercano, hasta 4 píxeles (~4 km, menos que el píxel de GOES de 2 km
    # más la corrección). Más lejos no se inventa: "sin dato".
    for r in range(0, 5):
        ventana = grilla[max(0, yi - r):yi + r + 1, max(0, xi - r):xi + r + 1].astype(np.float32)
        ok = np.isfinite(ventana)
        if ok.any():
            yy, xx = np.nonzero(ok)
            d = (yy + max(0, yi - r) - yi) ** 2 + (xx + max(0, xi - r) - xi) ** 2
            v = float(ventana[yy[np.argmin(d)], xx[np.argmin(d)]])
            return round(v, 1)
    return None


# Modo "Satélite + Radar" (02/12/2026): el radar usa casi todos los colores (celeste a
# violeta y blanco), así que las nubes van en gris y los topes de tormenta se marcan con
# líneas (no con relleno): -50 °C línea fina y -65 °C línea gruesa. Una línea no se confunde
# con un eco del radar, que siempre es una mancha rellena.
GRISES = [
    (20.0, (0, 0, 0, 0)),
    (8.0, (110, 110, 115, 35)),
    (0.0, (150, 150, 155, 95)),
    (-15.0, (190, 190, 195, 140)),
    (-30.0, (215, 215, 220, 165)),
    (-50.0, (235, 235, 240, 180)),
    (-90.0, (250, 250, 252, 190)),
]
CONTORNOS = [(-50.0, (205, 185, 255, 255), 2), (-65.0, (235, 220, 255, 255), 4)]


def _colorear_con(temp: np.ndarray, escala) -> np.ndarray:
    xs = np.array([c[0] for c in escala][::-1], dtype=np.float32)
    rgba = np.zeros(temp.shape + (4,), dtype=np.float32)
    t = np.where(np.isfinite(temp), temp, 99.0)
    for k in range(4):
        ys = np.array([c[1][k] for c in escala][::-1], dtype=np.float32)
        rgba[..., k] = np.interp(t, xs, ys)
    rgba[~np.isfinite(temp)] = 0.0
    return np.clip(rgba, 0, 255).astype(np.uint8)


def _con_contornos(rgba: np.ndarray, temp: np.ndarray) -> np.ndarray:
    import cv2

    t = np.where(np.isfinite(temp), temp, 99.0)
    for corte, color, grosor in CONTORNOS:
        mascara = (t <= corte).astype(np.uint8)
        # Topes de menos de ~4 km de lado no se marcan (ruido de un píxel).
        mascara = cv2.morphologyEx(mascara, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(rgba, contornos, -1, color, grosor, lineType=cv2.LINE_AA)
    return rgba


def imagen_nubes(lat, lon, temp_c, grilla: np.ndarray | None = None, modo: str = "color") -> bytes:
    import cv2

    if grilla is None:
        grilla = grilla_temperatura(lat, lon, temp_c)
    valida = np.isfinite(grilla)
    base = np.where(valida, grilla, 30.0).astype(np.float32)
    grande = cv2.resize(base, (512 * ESCALA, 512 * ESCALA), interpolation=cv2.INTER_LINEAR)
    grande = cv2.GaussianBlur(grande, (0, 0), 1.0)
    mascara = cv2.resize(valida.astype(np.uint8), grande.shape[::-1], interpolation=cv2.INTER_NEAREST)
    # Mismas filas que el radar en el mapa (proyección del mapa web): así
    # una nube y su eco caen en el mismo lugar (30/11/2026, bloque 10).
    import radar_visual

    grande = radar_visual.filas_mercator(grande)
    mascara = radar_visual.filas_mercator(mascara, nearest=True) > 0
    grande[~mascara] = np.nan
    buf = io.BytesIO()
    # 64 colores alcanzan para la escala y la imagen pesa varias veces menos.
    if modo == "gris":
        rgba = _con_contornos(_colorear_con(grande, GRISES), grande)
    else:
        rgba = _colorear(grande)
    img = Image.fromarray(rgba, "RGBA").quantize(64, method=Image.Quantize.FASTOCTREE)
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()
