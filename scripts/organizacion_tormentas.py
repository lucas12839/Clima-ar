#!/usr/bin/env python3
"""Organización de las tormentas en 2D (bloque 3 del plan, 30/11/2026).

Dice si cada celda está sola, si hay varias sueltas o si forman un sistema
organizado. No dice qué tan fuerte es: eso es el bloque 4 (índices por
fenómeno). Solo usa lo que da la imagen plana del radar: posición y tamaño de
cada celda, y los rayos para saber si es tormenta o solo lluvia.

Criterios (de la literatura, no inventados):
  - Sistema: celdas cuyos bordes están a 15 km o menos (una sola cadena).
  - Organizado: el sistema mide 100 km o más de punta a punta. Es la escala
    mesoescalar de un sistema convectivo (Houze 2004: "sistema convectivo de
    mesoescala", lluvia continua de 100 km o más en alguna dirección).
  - Línea: organizado y por lo menos 3 veces más largo que ancho (Parker y
    Johnson 2000 usan líneas de 100 km o más con forma alargada).
  - Aislada: la única celda de su sistema, con menos de 3 sistemas en los 240 km.
  - Dispersas: varias celdas que no forman un sistema de 100 km (en el mismo
    grupo o en 3 o más lugares distintos).

Nombres que ve la gente: "Celda aislada", "Tormentas dispersas", "Tormentas
organizadas", "Línea de tormentas". Si ninguna celda del sistema tiene rayos se
habla de lluvia ("Lluvia aislada", "Lluvias dispersas", "Lluvia organizada",
"Banda de lluvia"): sin rayos no se le dice tormenta (bloque 2).
"""
from __future__ import annotations

import math
from typing import Any

SEPARACION_KM = 15.0
ORGANIZADO_KM = 100.0
# Para que el nombre no se prenda y apague de una imagen a otra (en el banco de
# pruebas el 28/11 oscilaba entre 95 y 116 km): un sistema que ya era organizado
# en la imagen anterior lo sigue siendo mientras mida 80 km o más.
ORGANIZADO_SIGUE_KM = 50.0
CONTINUIDAD_KM = 20.0
# Se miran las 2 imágenes anteriores (~20 min): un sistema organizado no se
# "desarma" por una sola imagen en la que sus celdas quedaron separadas.
IMAGENES_PREVIAS = 2
LINEA_RELACION = 3.0
DISPERSAS_SISTEMAS = 3

NOMBRES = {
    # clave: (con rayos, sin rayos)
    "aislada": ("Celda aislada", "Lluvia aislada"),
    "dispersas": ("Tormentas dispersas", "Lluvias dispersas"),
    "organizadas": ("Tormentas organizadas", "Lluvia organizada"),
    "linea": ("Línea de tormentas", "Banda de lluvia"),
}


def _xy_km(lat: float, lon: float, lat0: float, lon0: float) -> tuple[float, float]:
    """Plano local (km) alrededor de lat0/lon0: suficiente en 240 km."""
    return ((lon - lon0) * 111.32 * math.cos(math.radians(lat0)), (lat - lat0) * 110.57)


def _radio_km(area_km2: Any) -> float:
    try:
        a = float(area_km2)
    except (TypeError, ValueError):
        return 0.0
    return math.sqrt(a / math.pi) if a > 0 and math.isfinite(a) else 0.0


def _medidas(puntos: list[tuple[float, float, float]]) -> tuple[float, float]:
    """(largo, ancho) en km de un sistema: eje principal de los centros, sumando
    el radio de cada celda en las puntas."""
    if len(puntos) == 1:
        d = 2 * puntos[0][2]
        return d, d
    mx = sum(p[0] for p in puntos) / len(puntos)
    my = sum(p[1] for p in puntos) / len(puntos)
    sxx = sum((p[0] - mx) ** 2 for p in puntos)
    syy = sum((p[1] - my) ** 2 for p in puntos)
    sxy = sum((p[0] - mx) * (p[1] - my) for p in puntos)
    ang = 0.5 * math.atan2(2 * sxy, sxx - syy)
    ux, uy = math.cos(ang), math.sin(ang)
    largo_p = [(p[0] - mx) * ux + (p[1] - my) * uy for p in puntos]
    ancho_p = [-(p[0] - mx) * uy + (p[1] - my) * ux for p in puntos]
    largo = max(l + p[2] for l, p in zip(largo_p, puntos)) - min(l - p[2] for l, p in zip(largo_p, puntos))
    ancho = max(a + p[2] for a, p in zip(ancho_p, puntos)) - min(a - p[2] for a, p in zip(ancho_p, puntos))
    return largo, max(ancho, 1.0)


def clasificar(celdas: list[dict[str, Any]], previas: list[list[dict[str, Any]]] | None = None) -> dict[str, Any]:
    """celdas: [{"lat", "lon", "tamano_km2", "rayos_cerca" (int o None)}].
    previas: las celdas de las imágenes anteriores, de la más nueva a la más
    vieja (mismo formato), para la continuidad. Se usan las 2 primeras.

    Devuelve {"por_celda": [ {clave, etiqueta, sistema, ...} en el mismo orden ],
              "sistemas": [...], "resumen": {clave, etiqueta} o None}."""
    validas = [i for i, c in enumerate(celdas)
               if isinstance(c, dict) and c.get("lat") is not None and c.get("lon") is not None]
    por_celda: list[dict[str, Any] | None] = [None] * len(celdas)
    if not validas:
        return {"por_celda": por_celda, "sistemas": [], "resumen": None}
    lat0 = sum(float(celdas[i]["lat"]) for i in validas) / len(validas)
    lon0 = sum(float(celdas[i]["lon"]) for i in validas) / len(validas)
    pts = {i: (*_xy_km(float(celdas[i]["lat"]), float(celdas[i]["lon"]), lat0, lon0),
               _radio_km(celdas[i].get("tamano_km2"))) for i in validas}

    # Sistemas: unión de celdas cuyos bordes están a <= 15 km.
    padre = {i: i for i in validas}

    def raiz(i):
        while padre[i] != i:
            padre[i] = padre[padre[i]]
            i = padre[i]
        return i

    for a_i, a in enumerate(validas):
        for b in validas[a_i + 1:]:
            pa, pb = pts[a], pts[b]
            if math.hypot(pa[0] - pb[0], pa[1] - pb[1]) - pa[2] - pb[2] <= SEPARACION_KM:
                padre[raiz(a)] = raiz(b)
    grupos: dict[int, list[int]] = {}
    for i in validas:
        grupos.setdefault(raiz(i), []).append(i)

    # Celdas de la imagen anterior que estaban en un sistema organizado.
    antes_org: list[tuple[float, float]] = []
    for k, anteriores in enumerate((previas or [])[:IMAGENES_PREVIAS]):
        if not anteriores:
            continue
        prev = clasificar(anteriores, (previas or [])[k + 1:k + 1 + IMAGENES_PREVIAS - 1 - k] or None)
        for c, o in zip(anteriores, prev["por_celda"]):
            if o and o["clave"] in ("organizadas", "linea"):
                antes_org.append(_xy_km(float(c["lat"]), float(c["lon"]), lat0, lon0))

    sistemas = []
    for n, miembros in enumerate(sorted(grupos.values(), key=lambda m: -len(m))):
        largo, ancho = _medidas([pts[i] for i in miembros])
        sigue = largo >= ORGANIZADO_SIGUE_KM and any(
            math.hypot(pts[i][0] - x, pts[i][1] - y) <= CONTINUIDAD_KM for i in miembros for x, y in antes_org)
        con_rayos = any((celdas[i].get("rayos_cerca") or 0) > 0 for i in miembros)
        area = sum(float(celdas[i].get("tamano_km2") or 0) for i in miembros)
        if largo >= ORGANIZADO_KM or sigue:
            clave = "linea" if largo / ancho >= LINEA_RELACION else "organizadas"
        elif len(miembros) >= 2:
            clave = "dispersas"
        else:
            clave = "aislada"
        sistemas.append({"id": n + 1, "miembros": miembros, "celdas": len(miembros),
                         "largo_km": round(largo), "ancho_km": round(ancho),
                         "area_km2": round(area), "con_rayos": con_rayos, "clave": clave})
    # Celdas sueltas en 3 o más lugares: dispersas, no aisladas.
    if len(sistemas) >= DISPERSAS_SISTEMAS:
        for s in sistemas:
            if s["clave"] == "aislada":
                s["clave"] = "dispersas"
    for s in sistemas:
        s["etiqueta"] = NOMBRES[s["clave"]][0 if s["con_rayos"] else 1]
        for i in s["miembros"]:
            por_celda[i] = {"clave": s["clave"], "etiqueta": s["etiqueta"], "sistema": s["id"],
                            "celdas_en_sistema": s["celdas"], "largo_km": s["largo_km"]}

    # Resumen de la región: lo más organizado que hay (con rayos primero).
    orden = ["linea", "organizadas", "dispersas", "aislada"]
    principal = min(sistemas, key=lambda s: (not s["con_rayos"], orden.index(s["clave"]), -s["area_km2"]))
    resumen = {"clave": principal["clave"], "etiqueta": principal["etiqueta"],
               "sistemas": len(sistemas), "celdas": len(validas)}
    for s in sistemas:
        s.pop("miembros")
    return {"por_celda": por_celda, "sistemas": sistemas, "resumen": resumen}
