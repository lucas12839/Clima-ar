#!/usr/bin/env python3
"""Índices por fenómeno para Bahía Blanca (reglas físicas, sin entrenamiento).

Cada fenómeno se evalúa por separado y puede estar o no estar. Escala de 1 a 4,
igual para todos (decisión de Lucas, 23/11/2026): 1 débil (se nota, sin impacto),
2 moderado (molestias), 3 fuerte (precaución, daños menores), 4 severo (peligroso).
El 0 no es un nivel: quiere decir que el fenómeno no está.

  lluvia     escala del SMN (30/11/2026): 1 débil (< 2 mm/h) · 2 moderada (2-15) ·
             3 fuerte (>= 15 mm/h, o 30 mm en 1 h, 50 en 3 h o 70 en 6 h) · 4 severa
             (60 mm en 1 h, 100 en 3 h o 125 en 6 h: riesgo de anegamientos).
             60 mm/h o más en un instante es "torrencial" (detalle, no sube a severa).
  viento     ráfaga 1 débil 30-49 · 2 moderado 50-69 · 3 fuerte 70-89 · 4 severo >= 90 km/h
             (sostenido >= 45 km/h: fuerte). 3 = alerta amarilla del SMN; 4 = estándar
             internacional de tormenta severa.
  granizo    1 posible (>= 50 dBZ) · 2 probable (>= 55) · 3 fuerte (>= 60 con
             tope frío o rayos) · 4 severo (>= 60, tope muy frío Y muchos rayos: >= 2 cm)
             (dBZ reales, escala corregida el 01/12/2026; bloque 7 del plan 2)
  electrica  1 aislada · 2 moderada (0,5-2 rayos/min) · 3 frecuente (>= 2/min) · 4 severa
             (rayos muy frecuentes, >= 10/min, desde el 02/12/2026; antes salto de rayos;
             confirmado por un
             núcleo fuerte en el radar o un tope muy frío)

La calificación general es el nivel más alto y dice de qué fenómeno se trata. El resumen
informa la combinación real ("Viento fuerte, sin lluvia").

Cada fenómeno se informa "ahora" (sobre la ciudad) y "al llegar" (lo que
trae el sistema que se acerca en <= 60 min).

Grado 4 sin confirmación de una estación se informa como "posible severo"
hasta calibrar los cortes con datos de SINARAME (decisión del 19/11/2026).
No es un sistema de avisos: los avisos oficiales son del SMN.
"""
from __future__ import annotations

import math
import re
from typing import Any

import ambiente_severo
from decodificador_rma10_dbz import dbz_para_lluvia  # escala corregida 01/12/2026

# --------------------------------------------------------------------------
# Cortes (revisables). mm/h, km/h, dBZ.
# --------------------------------------------------------------------------
LLUVIA_ECO_DBZ = 12.03            # menos que esto no es lluvia que llegue al suelo
LLUVIA_LLOVIZNA_MM_H = 1.0
# 30/11/2026 (bloque 4, decisión de Lucas): escala del SMN. Intensidad: débil hasta
# 2 mm/h, moderada 2-15, fuerte 15-30, muy fuerte 30-60, torrencial > 60. Acumulados
# para Buenos Aires y La Pampa (alertas del SMN): 40 mm / 12 h, 70 mm / 12 h, 175 mm /
# 24 h. Antes "severa" era 30 mm en 1 h o 3 h y 50 en 6 h: cortes bajados a propósito
# porque el radar filtrado del SMN subestimaba (7/3/2025). El radar crudo de SINARAME
# calcula ~85 % de lo medido (validado con pluviómetros de Chaco y Formosa, 24 y 27/11).
LLUVIA_MODERADA_MM_H = 2.0
LLUVIA_FUERTE_MM_H = 15.0
LLUVIA_SEVERA_MM_H = 60.0        # torrencial (solo como detalle: un instante no es severa)
LLUVIA_DBZ_TOPE = 38.93           # tope de la fórmula de lluvia: 55 dBZ de la escala vieja (con la que se calibró); se revisa al recalibrar con pluviómetros
# Fuerte (3) por acumulado: 30 mm en 1 h (muy fuerte), 50 en 3 h o 70 en 6 h.
LLUVIA_FUERTE_1H_MM = 30.0
LLUVIA_FUERTE_3H_MM = 50.0
LLUVIA_FUERTE_6H_MM = 70.0
# Severa (4): 60 mm en 1 h (torrencial sostenida), 100 en 3 h o 125 en 6 h.
LLUVIA_SEVERA_1H_MM = 60.0
LLUVIA_SEVERA_3H_MM = 100.0
LLUVIA_SEVERA_6H_MM = 125.0
LLUVIA_SIGUE_1H_MM = 5.0         # sigue lloviendo en serio

# Etapa F (23/11/2026): cortes del viento llevados a los del SMN. Su aviso amarillo por
# viento es de ráfagas de ~70 km/h o más, o viento medio de 40-60 km/h; con los cortes
# anteriores (ráfaga 50 = "fuerte") ClimaAR mostraba viento fuerte en toda la región casi
# todas las tardes ventosas de Bahía (20-22/11: ~1 de cada 3 imágenes).
VIENTO_DEBIL_KMH = 30.0          # escala de Lucas (23/11/2026): 30 / 50 / 70 / 90
VIENTO_MODERADO_KMH = 50.0
VIENTO_FUERTE_KMH = 70.0
VIENTO_SEVERO_KMH = 90.0
VIENTO_MEDIO_FUERTE_KMH = 45.0   # viento medio (no ráfaga) que ya es fuerte
# Bloque 7 (01/12/2026): cortes en dBZ reales. Con la escala vieja eran 45 / 50 / 55 / 60
# y quedaron convertidos a 33 / 37 / 40 / 44 reales (los mismos píxeles), que es lluvia
# común: del 20/11 al 01/12 había "granizo posible" en el 63 % de las imágenes con una
# tormenta sobre una localidad y "probable" en el 44 %. Con 50 / 55 / 60 reales (los
# valores usuales de la bibliografía): 5 % y 0 %. Control: Punta Alta 13/11 (granizo
# chico confirmado) llegó a 56,7 dBZ reales: "probable".
LINEA_DBZ = 45.0                  # núcleo fuerte (ambiente favorable a ráfagas)

GRANIZO_POSIBLE_DBZ = 50.0
GRANIZO_PROBABLE_DBZ = 55.0
GRANIZO_SEVERO_DBZ = 60.0
ISOTERMA_CERO_ALTA_M = 4500.0    # granizo chico se derrite antes de llegar

RAYOS_CERCA_KM = 30.0
RAYOS_MODERADOS_MIN = 0.5        # rayos por minuto a <= 30 km
RAYOS_FRECUENTES_MIN = 2.0
# Salto de rayos (bloque 7, 01/12/2026). Antes bastaba pasar de 0 a 1 rayo por minuto a
# <= 30 km: toda tormenta que ENTRABA en los 30 km daba "actividad eléctrica severa"
# (llegada, no salto). Ahora, como el algoritmo de salto de rayos (Schultz y otros, 2009):
# la tormenta ya tenía que estar activa (>= 1 rayo/min en los 10 min previos), duplicar
# la tasa y llegar a >= 3 por minuto. Y "severa" necesita una segunda fuente: núcleo de
# granizo (>= 50 dBZ reales) o tope muy frío (<= -60 °C); sin ella queda en "frecuente".
# Medido del 20/11 al 01/12 (7 localidades, rayos por tormenta guardados del GOES-19):
# antes 48 veces "severa" (10 % de las imágenes con rayos, 7 días), ahora 13 (2,8 %, 4
# días); una de ellas, Bahía Blanca el 30/11 a las 21:10, 50 min antes de la ráfaga de
# 82 km/h medida en Bahía Centro.
#
# 02/12/2026 (pedido de Lucas: "una tormenta eléctrica intensa puede ser solo rayos, o rayos y
# lluvia"): herramientas/medir_salto_rayos.py midió qué vino DESPUÉS de cada salto en las
# tormentas guardadas del 20/11 al 02/12 (la misma tormenta, radar en los 30 min siguientes y
# estaciones a 25 km en la hora siguiente), contra tormentas con >= 3 rayos/min SIN salto:
#   - núcleo nuevo de 55 dBZ: 9 de 31 con salto (29 %) contra 43 de 171 sin salto (25 %);
#   - el radar crece 5 dBZ: 24 % con salto contra 31 % sin salto;
#   - ráfaga de 70 km/h: 1 de 20 con estación cerca (5 %) contra 4 de 75 (5 %);
#   - nada de eso (solo rayos): 38 % con salto contra 42 % sin salto.
# El salto no anticipa nada más que tener muchos rayos: ya no sube el nivel ni dice "puede
# traer granizo o ráfagas". Queda como dato ("aumento brusco de rayos"). "Severa" pasa a ser
# lo que mide el índice: rayos MUY frecuentes (10 o más por minuto a <= 30 km, el umbral de
# tormenta con actividad eléctrica intensa de Schultz y otros; en las tormentas guardadas,
# más rayos que 9 de cada 10 imágenes con rayos), con una segunda fuente (radar o satélite).
RAYOS_MUY_FRECUENTES_MIN = 10.0
RAYOS_SALTO_FACTOR = 2.0         # la tasa se duplica frente a los 10 min previos
RAYOS_SALTO_MIN = 3.0            # ...hasta al menos 3 rayos por minuto
RAYOS_SALTO_PREVIA_MIN = 1.0     # ...en una tormenta que ya tenía >= 1 rayo por minuto

LLEGADA_MAX_MIN = 60.0

# GOES-19 canal 13 (topes de nubes).
TOPE_MUY_FRIO_C = -60.0          # tormenta muy profunda: granizo más probable
TOPE_TORMENTA_C = -50.0          # nube de tormenta
# Sin radar (punto 10, 21/11/2026, herramientas/simular_sin_radar.py, 26 días): "tope <= -50 °C"
# solo acertaba la lluvia moderada 9 de cada 100 veces (88 % falsas). Tope <= -60 °C y al menos
# un rayo a <= 15 km acierta 33 de cada 100 (54 % falsas).
TOPE_LLUVIA_SIN_RADAR_C = -60.0
RAYOS_LLUVIA_SIN_RADAR = 1
# Radar viejo movido (40-90 min): sigue siendo lo mejor para "¿llueve?" (acierto 0,41 a 40 min
# contra 0,08 de las reglas de satélite de antes). Más viejo no está probado.
RADAR_MOVIDO_MAX_MIN = 90.0
ENFRIAMIENTO_RAPIDO_C = 8.0      # °C cada 10 min: la tormenta crece rápido

NOMBRES = {
    "lluvia": "lluvia",
    "viento": "viento",
    "granizo": "granizo",
    "electrica": "tormenta eléctrica",
}

CATEGORIAS = {
    "lluvia": {0: "sin lluvia", 1: "débil", 2: "moderada", 3: "fuerte", 4: "severa"},
    "viento": {0: "sin viento destacable", 1: "débil", 2: "moderado", 3: "fuerte", 4: "severo"},
    "granizo": {0: "sin señal", 1: "posible", 2: "probable", 3: "fuerte", 4: "severo"},
    "electrica": {0: "sin rayos", 1: "aislada", 2: "moderada", 3: "frecuente", 4: "severa"},
}

GENERAL = {0: "Sin fenómenos", 1: "Débil", 2: "Moderada", 3: "Fuerte", 4: "Severa"}


def numero(valor: Any) -> float | None:
    try:
        v = float(valor)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def mm_h_desde_dbz(dbz: float | None) -> float:
    """Marshall-Palmer (Z = 200 R^1.6) con tope de 53 dBZ (granizo)."""
    if dbz is None or dbz < LLUVIA_ECO_DBZ:
        return 0.0
    dbz = min(dbz, LLUVIA_DBZ_TOPE)
    return (10 ** (dbz_para_lluvia(dbz) / 10.0) / 200.0) ** (1 / 1.6)


def _evaluacion(fenomeno: str, grado: int, fuente: str, razones: list[str],
                confirmado: bool, extra: dict | None = None) -> dict[str, Any]:
    categoria = CATEGORIAS[fenomeno].get(grado, "")
    posible = grado == 4 and not confirmado
    salida = {
        "grado": grado,
        "categoria": ("posible " + categoria) if posible else categoria,
        "confirmado": confirmado,
        "en_calibracion": posible,
        "fuente": fuente,
        "razones": razones,
    }
    if extra:
        salida.update(extra)
    return salida


def _mejor(*opciones: dict[str, Any]) -> dict[str, Any]:
    """La evaluación de mayor grado; ante igualdad, la confirmada."""
    return max(opciones, key=lambda e: (e["grado"], e["confirmado"]))


# --------------------------------------------------------------------------
# Lluvia
# --------------------------------------------------------------------------
def grado_lluvia_mm_h(mm_h: float) -> int:
    """Intensidad instantánea. Llega hasta "fuerte": la lluvia severa (la que
    anega) depende de cuánto dura y cuánto acumula, no de un instante."""
    if mm_h <= 0:
        return 0
    if mm_h < LLUVIA_MODERADA_MM_H:
        return 1
    if mm_h < LLUVIA_FUERTE_MM_H:
        return 2
    return 3


def grado_lluvia_acumulada(l1: float, l3: float, l6: float = 0.0) -> tuple[int, str]:
    """(grado por acumulado, texto). 4 con 60 mm en 1 h, 100 en 3 h o 125 en 6 h;
    3 con 30 / 50 / 70. 0 si no llega."""
    texto = f"{l1:.0f} mm en 1 h, {l3:.0f} mm en 3 h" + (f", {l6:.0f} mm en 6 h" if l6 else "")
    if l1 >= LLUVIA_SEVERA_1H_MM or l3 >= LLUVIA_SEVERA_3H_MM or l6 >= LLUVIA_SEVERA_6H_MM:
        return 4, texto + " (riesgo de anegamientos)"
    if l1 >= LLUVIA_FUERTE_1H_MM or l3 >= LLUVIA_FUERTE_3H_MM or l6 >= LLUVIA_FUERTE_6H_MM:
        return 3, texto
    return 0, texto


def lluvia_por_radar(dbz: float | None, *, minutos_intensa: float | None = None,
                     l3: float | None = None, l6: float | None = None,
                     mm_h_area: float | None = None, l1: float | None = None) -> dict[str, Any]:
    """Con mm_h_area (lluvia media sobre la localidad) se usa esa intensidad:
    representa mejor lo que cae que el píxel más intenso."""
    area = numero(mm_h_area)
    mm_h = area if area is not None else mm_h_desde_dbz(dbz)
    grado = grado_lluvia_mm_h(mm_h if mm_h >= 0.1 else 0.0)
    razones = []
    if grado:
        if area is not None:
            razones.append(f"~{mm_h:.1f} mm/h en promedio sobre la zona (radar)")
        else:
            razones.append(f"{dbz:.0f} dBZ en el radar (~{mm_h:.0f} mm/h)" if mm_h >= 1
                           else f"{dbz:.0f} dBZ en el radar (llovizna)")
    l1 = numero(l1) or 0.0
    l3 = numero(l3) or 0.0
    l6 = numero(l6) or 0.0
    extra = {"mm_h": round(mm_h, 1)}
    # minutos_intensa ya no sube el grado (30/11/2026): lo cubren los acumulados.
    sigue = grado >= 2 or l1 >= LLUVIA_SIGUE_1H_MM
    nivel_acum, texto = grado_lluvia_acumulada(l1, l3, l6)
    if nivel_acum:
        texto = "estimado por radar: " + texto
        # El acumulado de 1 h es de la última hora: cuenta siempre. El de 3 y 6 h solo
        # mientras sigue lloviendo (13/11/2026: Punta Alta seguía como "severa" 3 h
        # después de que dejó de llover); si ya paró, se informa aparte.
        if sigue:
            if nivel_acum > grado:
                grado = nivel_acum
                razones.append(texto)
        else:
            extra["acumulado_alto"] = True
            extra["acumulado_razon"] = texto
    if mm_h >= LLUVIA_SEVERA_MM_H:
        extra["detalle"] = "torrencial"
    if grado == 1 and mm_h < LLUVIA_LLOVIZNA_MM_H:
        extra["detalle"] = "llovizna"
    return _evaluacion("lluvia", grado, "radar", razones, False, extra)


def lluvia_por_estaciones(sup: dict[str, Any]) -> dict[str, Any] | None:
    l1 = numero(sup.get("lluvia_1h_mm"))
    l3 = numero(sup.get("lluvia_3h_mm"))
    if l1 is None and l3 is None:
        return None
    l1 = l1 or 0.0
    l3 = l3 or 0.0
    grado = grado_lluvia_mm_h(l1)
    razones = [f"{l1:.1f} mm en la última hora medidos en Bahía Blanca"] if l1 > 0 else []
    nivel_acum, texto = grado_lluvia_acumulada(l1, l3)
    if nivel_acum > grado:
        grado = nivel_acum
        razones.append("medido: " + texto)
    extra = {"mm_1h": round(l1, 1), "mm_3h": round(l3, 1)}
    if grado == 1 and l1 < LLUVIA_LLOVIZNA_MM_H:
        extra["detalle"] = "llovizna"
    return _evaluacion("lluvia", grado, "estaciones", razones, True, extra)


# --------------------------------------------------------------------------
# Viento
# --------------------------------------------------------------------------
SEGUNDA_FUENTE_DBZ = 26.19   # corte de tormenta (escala corregida): el radar confirma el severo


def grado_viento_kmh(kmh: float | None) -> int:
    if kmh is None or kmh < VIENTO_DEBIL_KMH:
        return 0
    if kmh < VIENTO_MODERADO_KMH:
        return 1
    if kmh < VIENTO_FUERTE_KMH:
        return 2
    if kmh < VIENTO_SEVERO_KMH:
        return 3
    return 4


def viento_por_estaciones(sup: dict[str, Any]) -> dict[str, Any] | None:
    rafaga = numero(sup.get("rafaga_max_kmh"))
    medio = numero(sup.get("viento_max_kmh"))
    if rafaga is None and medio is None and not sup.get("frente_de_rafagas"):
        return None
    razones = []
    # 24/11/2026: una ráfaga nunca es menor que el viento medio. Si lo es, la
    # midió otra estación (en Bahía solo la Noroeste mide ráfagas y estaba
    # reparada: 3 km/h con 33 km/h en el Centro). No se usa.
    if rafaga is not None and medio is not None and rafaga < medio:
        rafaga = None
    grado = grado_viento_kmh(rafaga)

    def donde(clave):
        n = sup.get(clave)
        return " en " + str(n).title().replace("Grumbein", "Grünbein").replace("Bahia", "Bahía") if n else ""

    if rafaga is not None and grado:
        razones.append(f"ráfaga de {rafaga:.0f} km/h medida{donde('rafaga_estacion')}")
    if medio is not None:
        g_medio = 3 if medio >= VIENTO_MEDIO_FUERTE_KMH else grado_viento_kmh(medio)
        if g_medio > grado:
            grado = g_medio
            razones.append(f"viento de {medio:.0f} km/h medido{donde('viento_estacion')}")
    confirmado = True
    # "Severo" solo con dos fuentes (plan 2, bloque 7): una ráfaga severa de una sola
    # estación, sin otra que mida viento fuerte, es "posible severo" (01/12/2026: 92 km/h
    # en Centro con 53 en Grünbein y 42 de viento medio en el aeropuerto).
    if grado == 4 and rafaga is not None and rafaga >= VIENTO_SEVERO_KMH and not (sup.get("otras_con_viento_fuerte") or 0):
        confirmado = False
        razones.append("una sola estación lo mide: posible severo")
    if sup.get("frente_de_rafagas") and grado < 3:
        grado = 3
        confirmado = False
        razones.append("frente de ráfagas medido: salto de presión y caída de temperatura en "
                       + ", ".join(sup.get("con_frente_de_rafagas") or ["Bahía Blanca"]))
    extra = {}
    if rafaga is not None:
        extra["rafaga_kmh"] = round(rafaga)
    if medio is not None:
        extra["viento_kmh"] = round(medio)
    return _evaluacion("viento", grado, "estaciones", razones, confirmado, extra)


def viento_por_modelo(amb: dict[str, Any]) -> dict[str, Any] | None:
    """Pronóstico ECMWF para la hora: anticipa el viento aunque no llueva."""
    rafaga = numero(amb.get("wind_gusts_10m"))
    medio = numero(amb.get("wind_speed_10m"))
    if rafaga is None and medio is None:
        return None
    grado = grado_viento_kmh(rafaga)
    if medio is not None and medio >= VIENTO_MEDIO_FUERTE_KMH:
        grado = max(grado, 3)
    # El modelo solo no llega a "severo": anticipa, no mide.
    grado = min(grado, 3)
    razones = []
    if grado:
        razones.append(f"pronóstico del modelo europeo: ráfagas de {rafaga or 0:.0f} km/h")
    return _evaluacion("viento", grado, "modelo", razones, False,
                       {"rafaga_kmh": round(rafaga) if rafaga is not None else None})


def viento_por_arco(arco: dict[str, Any] | None) -> dict[str, Any] | None:
    """Eco en arco (etapa G, docs/ETAPA_G.md): línea de tormentas curvada hacia adelante,
    la firma de viento destructivo que se ve sin Doppler (16/12/2023 en Bahía). Medido con
    46 jornadas severas verificadas de EE. UU.: 6 de cada 10 dieron ráfagas severas
    (>= 93 km/h) en la hora siguiente, contra 1 de cada 10 de una tormenta cualquiera.
    Reemplaza a la "línea rápida" por velocidad, que acertaba 15 % (casi como cualquier
    tormenta). Llega como mucho a "fuerte": "severo" necesita una ráfaga medida."""
    if not arco:
        return None
    d, v = numero(arco.get("distancia_km")), numero(arco.get("velocidad_kmh"))
    donde = "encima" if (d is None or d <= 0.5) else f"a {d:.0f} km"
    razon = (f"eco en arco (línea de tormentas curvada hacia adelante) {donde}"
             + (f", avanzando a {v:.0f} km/h" if v is not None else "")
             + ": ráfagas fuertes posibles (6 de cada 10 dieron ráfagas severas)")
    return _evaluacion("viento", 3, "radar", [razon], False,
                       {"eco_en_arco": True, "velocidad_sistema_kmh": round(v) if v is not None else None})


# --------------------------------------------------------------------------
# Granizo
# --------------------------------------------------------------------------
def ajustar_por_satelite(ev: dict[str, Any], sat: dict[str, Any]) -> dict[str, Any]:
    """Topes muy fríos o enfriándose rápido sobre una tormenta con núcleo
    >= 50 dBZ suben un grado el granizo (nunca lo crean solos)."""
    if not sat or ev["grado"] < 1:
        return ev
    tope = numero(sat.get("min_c_15km"))
    enfr = numero(sat.get("enfriamiento_c_10min"))
    razones = []
    if tope is not None and tope <= TOPE_MUY_FRIO_C:
        razones.append(f"topes de nube muy fríos ({tope:.0f} °C, GOES-19)")
    if enfr is not None and enfr >= ENFRIAMIENTO_RAPIDO_C:
        razones.append(f"topes enfriándose {enfr:.0f} °C en 10 min: la tormenta crece rápido")
    # Solo sube hasta "fuerte": "severo" lo decide confirmar_granizo con todas las señales.
    if not razones or ev["grado"] >= 3:
        return dict(ev, razones=ev["razones"] + razones) if razones else ev
    nuevo = _evaluacion("granizo", min(3, ev["grado"] + 1), ev["fuente"] + "+goes19",
                        ev["razones"] + razones, False)
    return nuevo


def ajustar_por_ambiente(clave: str, ev: dict[str, Any], amb_sev: dict[str, Any],
                         dbz_tormenta: float | None) -> dict[str, Any]:
    """El ambiente no crea fenómenos: dice qué puede dar una tormenta que ya está.
    - viento: tormenta >= 45 dBZ en ambiente favorable -> ráfagas fuertes posibles;
    - granizo: núcleo >= 50 dBZ con CAPE >= 1000 y cizalladura -> un grado más (hasta 3)."""
    if not amb_sev or not (amb_sev.get("favorable_severas") or amb_sev.get("favorable_rafagas_descendentes")):
        return ev
    dbz = numero(dbz_tormenta) or 0.0
    if clave == "viento" and dbz >= LINEA_DBZ and ev["grado"] < 3:
        return _evaluacion("viento", 3, "radar+ambiente", ev["razones"] + [
            f"tormenta de {dbz:.0f} dBZ en un ambiente favorable a ráfagas fuertes"] + amb_sev["razones"][:1],
            False)
    if (clave == "granizo" and 1 <= ev["grado"] < 3 and amb_sev.get("favorable_severas")
            and (numero(amb_sev.get("cape")) or 0) >= ambiente_severo.CAPE_ALTO):
        return _evaluacion("granizo", ev["grado"] + 1, ev["fuente"] + "+ambiente",
                           ev["razones"] + amb_sev["razones"][:1], False)
    return ev


def lluvia_por_satelite(sat: dict[str, Any], rayos: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """Sin radar: nube de tormenta muy fría encima Y con rayos cerca = lluvia probable (no se mide)."""
    tope = numero((sat or {}).get("min_c_15km"))
    cerca = numero((rayos or {}).get("rayos_15km_10min")) or 0
    if tope is None or tope > TOPE_LLUVIA_SIN_RADAR_C or cerca < RAYOS_LLUVIA_SIN_RADAR:
        return None
    return _evaluacion("lluvia", 2, "goes19", [
        f"nube de tormenta encima (topes {tope:.0f} °C) con {cerca:.0f} rayos a menos de 15 km: "
        "lluvia probable, sin radar para medirla"], False, {"estimada": True})


def lluvia_por_radar_movido(movido: dict[str, Any] | None) -> dict[str, Any] | None:
    """Radar viejo (40-90 min) movido con el nowcast hasta ahora: lluvia estimada."""
    if not isinstance(movido, dict):
        return None
    edad = numero(movido.get("edad_min"))
    if edad is None or edad > RADAR_MOVIDO_MAX_MIN:
        return None
    ev = lluvia_por_radar(numero(movido.get("dbz_p75")), mm_h_area=numero(movido.get("mm_h_medio")))
    if not ev["grado"]:
        return None
    ev = dict(ev, fuente="radar_movido", estimada=True)
    ev["razones"] = [f"radar de hace {edad:.0f} min movido hasta ahora: " + ", ".join(ev["razones"])]
    return ev


def granizo_por_radar(dbz: float | None, amb: dict[str, Any]) -> dict[str, Any]:
    dbz = numero(dbz) or 0.0
    if dbz >= GRANIZO_SEVERO_DBZ:
        grado = 3   # el 4 (>= 2 cm) necesita tope muy frío y muchos rayos (confirmar_granizo)
    elif dbz >= GRANIZO_PROBABLE_DBZ:
        grado = 2
    elif dbz >= GRANIZO_POSIBLE_DBZ:
        grado = 1
    else:
        grado = 0
    razones = [f"núcleo de {dbz:.0f} dBZ"] if grado else []
    iso0 = numero(amb.get("freezing_level_height"))
    if grado and iso0 is not None and iso0 >= ISOTERMA_CERO_ALTA_M:
        grado -= 1
        razones.append(f"la isoterma de 0 °C está alta ({iso0:.0f} m): el granizo chico se derrite")
    return _evaluacion("granizo", grado, "radar", razones, False)


def confirmar_granizo(ev: dict[str, Any], sat: dict[str, Any], ev_rayos: dict[str, Any],
                      amb_sev: dict[str, Any]) -> dict[str, Any]:
    """Granizo "probable" o más solo con el radar necesita otra señal, y "severo"
    (>= 2 cm) necesita todas.

    - Severo (4): núcleo >= 60 dBZ con tope muy frío (<= -60 °C) Y rayos frecuentes o en
      salto. El 13/11 Punta Alta tuvo 75 dBZ en el radar crudo y cayó granizo chico: el
      radar solo no alcanza para decir granizo grande.
    - Si el satélite y el ambiente están disponibles y ninguna fuente confirma un
      "probable" o "fuerte" (topes fríos o enfriándose rápido, rayos frecuentes o salto,
      ambiente con energía para tormentas), se baja un grado. Nunca se saca el aviso, y si
      falta un dato no se baja (falla segura). Caso 19/11 23:20: 56 dBZ con CAPE 0, tope
      -37 °C y casi sin rayos mostró "granizo probable"."""
    tope = numero((sat or {}).get("min_c_15km"))
    if tope is None:
        tope = numero((sat or {}).get("p10_c_30km"))
    muchos_rayos = (ev_rayos or {}).get("grado", 0) >= 3
    # El dBZ del núcleo es la primera razón que deja granizo_por_radar.
    m = re.match(r"núcleo de (\d+) dBZ", ev["razones"][0]) if ev["razones"] else None
    nucleo_severo = m is not None and float(m.group(1)) >= GRANIZO_SEVERO_DBZ
    if (ev["grado"] >= 3 and nucleo_severo
            and tope is not None and tope <= TOPE_MUY_FRIO_C and muchos_rayos):
        return _evaluacion("granizo", 4, ev["fuente"] + "+goes19", ev["razones"] + [
            f"tope muy frío ({tope:.0f} °C) y rayos frecuentes: granizo grande posible"], False)
    if ev["grado"] < 2 or ev["fuente"] != "radar":
        return ev   # ya lo confirmó el satélite o el ambiente
    enfr = numero((sat or {}).get("enfriamiento_c_10min"))
    nivel = (amb_sev or {}).get("nivel")
    if tope is None or nivel in (None, "sin_datos"):
        return ev
    confirma = (tope <= TOPE_TORMENTA_C or (enfr is not None and enfr >= ENFRIAMIENTO_RAPIDO_C)
                or muchos_rayos
                or nivel in ("favorable_tormentas", "favorable_severas"))
    if confirma:
        return ev
    return _evaluacion("granizo", ev["grado"] - 1, "radar", ev["razones"] + [
        f"solo lo indica el radar: topes de {tope:.0f} °C, pocos rayos y {amb_sev.get('etiqueta', 'ambiente').lower()}"],
        False)


# --------------------------------------------------------------------------
# Tormenta eléctrica
# --------------------------------------------------------------------------
def electrica(rayos: dict[str, Any]) -> dict[str, Any]:
    """Rayos de GOES-19 (GLM). Con ventana de varios minutos usa la tasa a
    <= 30 km y el salto brusco; si solo hay el último archivo, lo que haya."""
    tasa = numero(rayos.get("tasa_30km_por_min"))
    tasa_previa = numero(rayos.get("tasa_30km_previa_por_min"))
    flashes = numero(rayos.get("flashes")) or 0.0
    cerca = numero(rayos.get("distancia_km"))
    razones = []
    if tasa is None:
        # Solo el último archivo de GLM: rayo cerca = aislada; muchos = frecuente.
        if flashes <= 0 or cerca is None or cerca > RAYOS_CERCA_KM:
            grado = 0
        elif flashes >= 10:
            grado = 3
        elif flashes >= 3:
            grado = 2
        else:
            grado = 1
        if grado:
            razones.append(f"{flashes:.0f} rayos, el más cercano a {cerca:.0f} km")
        return _evaluacion("electrica", grado, "goes19", razones, True)

    if tasa <= 0:
        grado = 0
    elif tasa < RAYOS_MODERADOS_MIN:
        grado = 1
    elif tasa < RAYOS_FRECUENTES_MIN:
        grado = 2
    else:
        grado = 3
    if tasa >= RAYOS_MUY_FRECUENTES_MIN:
        grado = 4
    if grado:
        razones.append(f"{tasa:.1f} rayos por minuto a menos de {RAYOS_CERCA_KM:.0f} km")
    salto = (
        tasa >= RAYOS_SALTO_MIN
        and tasa_previa is not None
        and tasa_previa >= RAYOS_SALTO_PREVIA_MIN
        and tasa >= RAYOS_SALTO_FACTOR * tasa_previa
    )
    if salto:
        # Solo el dato: medido, no anticipa granizo ni ráfagas más que tener muchos rayos.
        razones.append(f"aumento brusco de rayos ({tasa_previa:.1f} → {tasa:.1f} por minuto)")
    return _evaluacion("electrica", grado, "goes19", razones, True,
                       {"tasa_por_min": round(tasa, 2), "salto": bool(salto)})


def confirmar_electrica(ev: dict[str, Any], dbz_nucleo: float | None, sat: dict[str, Any] | None) -> dict[str, Any]:
    """"Severa" (rayos muy frecuentes) necesita una segunda fuente (bloque 7): núcleo fuerte
    en el radar (>= 50 dBZ reales) o tope muy frío en el satélite (<= -60 °C). El detector
    de rayos del satélite a veces marca destellos falsos. Sin ninguna de las dos, queda en
    "frecuente"."""
    if ev.get("grado") != 4:
        return ev
    dbz = numero(dbz_nucleo)
    tope = numero((sat or {}).get("min_c_15km"))
    if tope is None:
        tope = numero((sat or {}).get("p10_c_30km"))
    if dbz is not None and dbz >= GRANIZO_POSIBLE_DBZ:
        return dict(ev, razones=list(ev["razones"]) + [f"núcleo de {dbz:.0f} dBZ en el radar"])
    if tope is not None and tope <= TOPE_MUY_FRIO_C:
        return dict(ev, razones=list(ev["razones"]) + [f"topes de nube muy fríos ({tope:.0f} °C, GOES-19)"])
    extra = {k: v for k, v in ev.items() if k in ("tasa_por_min", "salto")}
    return _evaluacion("electrica", 3, ev["fuente"], list(ev["razones"]) + [
        "sin núcleo fuerte en el radar ni tope muy frío que lo confirme: queda en frecuente"], True, extra)


# --------------------------------------------------------------------------
# Evaluación completa
# --------------------------------------------------------------------------
LLEGADA_PROBABLE = 0.5


def descripcion_llegada(conf: dict[str, Any] | None) -> dict[str, Any] | None:
    """Texto honesto de la llegada según lo que pasó en casos parecidos."""
    if not isinstance(conf, dict) or not conf.get("casos"):
        return None
    casos, llego = int(conf["casos"]), int(conf.get("llego", 0))
    fraccion = llego / casos
    de_cada_10 = round(fraccion * 10)
    texto = f"en casos parecidos llegó {de_cada_10} de cada 10"
    no_llego = casos - llego
    if no_llego and conf.get("se_desvio", 0) >= 0.6 * no_llego:
        texto += "; las demás pasaron al costado"
    elif no_llego and conf.get("se_deshizo", 0) >= 0.6 * no_llego:
        texto += "; las demás se deshicieron antes"
    return {"probable": fraccion >= LLEGADA_PROBABLE, "de_cada_10": de_cada_10,
            "casos": casos, "texto": texto,
            "verbo": "llega" if fraccion >= LLEGADA_PROBABLE else "puede llegar"}


def frase_fenomeno(clave: str, ev: dict[str, Any]) -> str:
    if clave == "lluvia":
        if ev.get("detalle") == "llovizna":
            return "llovizna"
        if ev.get("detalle") == "torrencial" and ev["grado"] == 3:
            return "lluvia fuerte (torrencial)"
        return f"lluvia {ev['categoria']}"
    if clave == "viento":
        return f"viento {ev['categoria']}"
    if clave == "granizo":
        cat = ev["categoria"]
        return "granizo severo posible" if cat == "posible severo" else (
            "granizo severo" if cat == "severo" else f"granizo {cat}")
    if clave == "electrica":
        cat = ev["categoria"]
        return {"aislada": "rayos aislados", "moderada": "rayos seguidos", "frecuente": "rayos frecuentes",
                "severa": "actividad eléctrica severa"}.get(cat, f"tormenta eléctrica {cat}")
    return clave


def resumen(fenomenos: dict[str, dict[str, Any]]) -> str:
    presentes = sorted(
        ((k, v) for k, v in fenomenos.items() if v["grado"] > 0),
        key=lambda kv: (-kv[1]["grado"], list(NOMBRES).index(kv[0])),
    )
    if not presentes:
        if fenomenos["lluvia"].get("acumulado_alto"):
            return "Sin lluvia ahora; lluvia acumulada alta (posibles anegamientos)"
        return "Sin fenómenos"
    partes = [frase_fenomeno(k, v) for k, v in presentes]
    texto = partes[0][0].upper() + partes[0][1:]
    if len(partes) > 1:
        texto += " con " + (", ".join(partes[1:-1]) + " y " if len(partes) > 2 else "") + partes[-1]
    # Lo que NO hay, cuando importa para entender la situación.
    if fenomenos["lluvia"]["grado"] == 0:
        texto += ", sin lluvia"
    if fenomenos["lluvia"].get("acumulado_alto"):
        texto += "; lluvia acumulada alta (posibles anegamientos)"
    return texto


def calificacion(fenomenos: dict[str, dict[str, Any]]) -> dict[str, Any]:
    grado = max(v["grado"] for v in fenomenos.values())
    if grado == 0:
        return {"grado": 0, "etiqueta": GENERAL[0], "por": [], "confirmada": True}
    por = [k for k in NOMBRES if fenomenos[k]["grado"] == grado]
    confirmada = any(fenomenos[k]["confirmado"] for k in por)
    base = GENERAL[grado]
    if grado == 4 and not confirmada:
        base = "Posible severa"
    return {
        "grado": grado,
        "etiqueta": f"{base} ({', '.join(NOMBRES[k] for k in por)})",
        "por": por,
        "confirmada": confirmada,
    }


def evaluar(
    *,
    radar: dict[str, Any] | None = None,
    superficie: dict[str, Any] | None = None,
    rayos: dict[str, Any] | None = None,
    ambiente: dict[str, Any] | None = None,
    satelite: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Devuelve {ahora, al_llegar, fenomenos, resumen, calificacion}.

    radar: dbz_ciudad, dbz_30km, dbz_llegada, eta_llegada_min, velocidad_kmh,
           coherencia, minutos_lluvia_intensa, lluvia_3h_mm, lluvia_6h_mm,
           disponible (bool). Sin radar al día: movido = {dbz_p75, mm_h_medio,
           edad_min} del radar viejo movido hasta ahora (<= 90 min).
           Por localidad además: mm_h_area (lluvia media
           sobre la zona), dbz_pico (núcleo, para granizo), lluvia_1h_mm y
           velocidad_eco_kmh (del eco que llega).
    superficie: resumen de estaciones de Bahía Blanca (senales_superficie).
    rayos: flashes, distancia_km y, si hay ventana, tasa_30km_por_min y
           tasa_30km_previa_por_min.
    ambiente: ECMWF de la hora (wind_gusts_10m, wind_speed_10m,
              freezing_level_height, ...).
    satelite: topes GOES-19 de la zona (min_c_15km, p10_c_30km,
              enfriamiento_c_10min).
    """
    sat = satelite or {}
    amb_sev = ambiente_severo.evaluar(ambiente)
    radar = radar or {}
    sup = superficie or {}
    rayos = rayos or {}
    amb = ambiente or {}
    hay_radar = radar.get("disponible", True) is not False

    est_lluvia = lluvia_por_estaciones(sup)
    est_viento = viento_por_estaciones(sup)
    mod_viento = viento_por_modelo(amb)
    ev_rayos = electrica(rayos)
    nada = {k: _evaluacion(k, 0, "sin_datos", [], False) for k in NOMBRES}

    # ---------------- Ahora (sobre la ciudad) ----------------
    ahora: dict[str, dict[str, Any]] = {}
    if hay_radar:
        dbz_c = numero(radar.get("dbz_ciudad"))
        ahora["lluvia"] = lluvia_por_radar(
            dbz_c,
            minutos_intensa=radar.get("minutos_lluvia_intensa"),
            l3=radar.get("lluvia_3h_mm"),
            l6=radar.get("lluvia_6h_mm"),
            mm_h_area=radar.get("mm_h_area"),
            l1=radar.get("lluvia_1h_mm"),
        )
        pico = numero(radar.get("dbz_pico"))
        dbz_nucleo = pico if pico is not None else dbz_c
        ahora["granizo"] = confirmar_granizo(ajustar_por_ambiente("granizo", ajustar_por_satelite(
            granizo_por_radar(dbz_nucleo, amb), sat), amb_sev, dbz_nucleo), sat, ev_rayos, amb_sev)
        arco = radar.get("arco") or None
        ev_vr = viento_por_arco(arco if arco and (numero(arco.get("minutos")) or 0) <= 0 else None)
    else:
        opciones = [o for o in (lluvia_por_satelite(sat, rayos), lluvia_por_radar_movido(radar.get("movido")))
                    if o is not None]
        ahora["lluvia"] = _mejor(*opciones) if opciones else dict(nada["lluvia"])
        ahora["granizo"] = dict(nada["granizo"])
        ev_vr = None
    if est_lluvia is not None:
        ahora["lluvia"] = _mejor(ahora["lluvia"], est_lluvia)
    # Segunda fuente para el severo de una sola estación: una tormenta sobre la ciudad en
    # el radar (eco de 26,2 dBZ o más, el corte de tormenta), el eco en arco o rayos.
    if (est_viento is not None and est_viento["grado"] == 4 and not est_viento["confirmado"]
            and any("una sola estación" in r for r in est_viento["razones"])):
        dbz_ciudad = numero(radar.get("dbz_ciudad")) if hay_radar else None
        if (dbz_ciudad is not None and dbz_ciudad >= SEGUNDA_FUENTE_DBZ) or ev_vr or ev_rayos["grado"] > 0:
            extra = {k: est_viento[k] for k in ("rafaga_kmh", "viento_kmh") if k in est_viento}
            est_viento = _evaluacion("viento", 4, "estaciones",
                                     [r for r in est_viento["razones"] if "una sola estación" not in r],
                                     True, extra)
    viento_opciones = [o for o in (est_viento, mod_viento, ev_vr) if o is not None]
    ahora["viento"] = _mejor(*viento_opciones) if viento_opciones else dict(nada["viento"])
    if hay_radar:
        ahora["viento"] = ajustar_por_ambiente(
            "viento", ahora["viento"], amb_sev,
            max(numero(radar.get("dbz_pico")) or 0, numero(radar.get("dbz_ciudad")) or 0))
    # Una ráfaga medida baja manda sobre el pronóstico: si la estación mide
    # poco viento y no hay firma de radar, no se informa el del modelo.
    # 24/11/2026: antes solo se agregaba una nota y quedaba el número del
    # modelo (ráfagas de 38 km/h en las 7 localidades con 19 medidos).
    if (est_viento is not None and est_viento["grado"] < ahora["viento"]["grado"]
            and ahora["viento"]["fuente"] == "modelo"):
        pron = numero((mod_viento or {}).get("rafaga_kmh"))
        ahora["viento"] = dict(est_viento, razones=list(est_viento["razones"]) + (
            [f"el modelo europeo pronostica ráfagas de {pron:.0f} km/h, todavía no medidas"] if pron else []))
    ahora["electrica"] = confirmar_electrica(
        ev_rayos, max(numero(radar.get("dbz_pico")) or -99, numero(radar.get("dbz_ciudad")) or -99)
        if hay_radar else None, sat)

    # ---------------- Al llegar (<= 60 min) ----------------
    al_llegar: dict[str, dict[str, Any]] | None = None
    eta = numero(radar.get("eta_llegada_min"))
    dbz_l = numero(radar.get("dbz_llegada"))
    if hay_radar and eta is not None and eta <= LLEGADA_MAX_MIN and dbz_l is not None and dbz_l >= LLUVIA_ECO_DBZ:
        al_llegar = {
            "lluvia": lluvia_por_radar(dbz_l),
            "granizo": confirmar_granizo(ajustar_por_ambiente("granizo", granizo_por_radar(dbz_l, amb),
                                                              amb_sev, dbz_l), sat, ev_rayos, amb_sev),
        }
        arco_l = radar.get("arco") or None
        ev_vl = viento_por_arco(arco_l if arco_l and (numero(arco_l.get("minutos")) or 0) > 0 else None)
        opciones = [o for o in (ev_vl, mod_viento) if o is not None]
        al_llegar["viento"] = ajustar_por_ambiente(
            "viento", _mejor(*opciones) if opciones else dict(nada["viento"]), amb_sev, dbz_l)
        al_llegar["electrica"] = confirmar_electrica(ev_rayos, dbz_l, sat)
        for ev in al_llegar.values():
            ev["minutos"] = round(eta, 1)
    llegada = descripcion_llegada(radar.get("confiabilidad_llegada")) if al_llegar else None
    # Una llegada poco confiable se muestra, pero no sube la calificación:
    # en 30 días de radar la mayoría pasó al costado (13/11/2026).
    cuenta_llegada = bool(al_llegar) and (llegada is None or llegada["probable"])

    # ---------------- Lo más alto de ahora y lo que llega ----------------
    fenomenos = {}
    for k in NOMBRES:
        candidatos = [ahora[k]] + ([al_llegar[k]] if cuenta_llegada else [])
        mejor = _mejor(*candidatos)
        fenomenos[k] = dict(mejor, cuando="al_llegar" if (cuenta_llegada and mejor is al_llegar[k]
                                                           and mejor["grado"] > ahora[k]["grado"])
                            else "ahora")

    return {
        "version": "1.0.0",
        "ahora": ahora,
        "resumen_ahora": resumen(ahora),
        "al_llegar": al_llegar,
        "resumen_al_llegar": resumen(al_llegar) if al_llegar else None,
        "minutos_hasta_llegada": round(eta, 1) if al_llegar else None,
        "llegada": llegada,
        "fenomenos": fenomenos,
        "resumen": resumen(fenomenos),
        "calificacion": calificacion(fenomenos),
        "ambiente": amb_sev,
        "radar_disponible": hay_radar,
    }
