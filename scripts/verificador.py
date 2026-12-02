#!/usr/bin/env python3
"""Verificador único (plan de trabajo 2, bloque 11, 01/12/2026).

Cada herramienta que se ve en la página registra acá qué dijo, dónde y hasta
cuándo, y se controla sola contra lo que pasó. Un solo programa, una sola
regla de "qué pasó" y un solo resumen de aciertos que lee la página.

En cada ciclo:
1. Guarda lo observado (lo único que cuenta como verdad):
   - radar: el dBZ máximo en la zona de cada localidad con 10 km de margen
     (mismo campo limpio y mismas zonas que el pronóstico en capas 5b,
     data/radar/nowcast_capas.json -> observado_radar) y los núcleos de toda la
     región con su posición (data/radar/radar_nowcast.json);
   - estaciones: lluvia de la última hora (solo pluviómetros de adentro de cada
     localidad) y ráfaga máxima (data/ia/estaciones/senales_superficie.json);
   - rayos del satélite en los 240 km (data/goes19/rayos_mapa.json).
   Cada dato se usa solo si es fresco, calculando la edad al usarlo.
2. Registra lo dicho: lo que la página muestra en ese momento (con la hora en
   que se pudo ver, no la del radar). Avisos seguidos de lo mismo en la misma
   localidad (hasta 25 min entre sí) son UN aviso: se cuenta una vez.
3. Resuelve cada aviso cerrado cuando ya llegó el radar de todo su plazo, y
   busca las llegadas que nadie avisó y las tormentas severas que el ambiente
   no anticipó.
4. Escribe el resumen: por herramienta, casos, aciertos, anticipación real y
   un estado ("sin medir" con menos de 30 casos; "posible" con 6 de cada 10 o
   menos; "medido" con más).

Qué se considera que pasó (escrito, con su razón):
- Llegada de lluvia / tormenta: el radar ve 15,6 / 26,2 dBZ (los cortes de
  los avisos, escala corregida) en la zona de la localidad con 10 km de margen,
  entre la imagen del aviso y la hora pronosticada + 20 min. Si llegó antes de
  que el aviso se pudiera ver (anticipación de 0 min o menos) es un aviso TARDE:
  no cuenta como acierto (auditoría de la regla, 01/12/2026).
- Tormenta eléctrica sobre la localidad (en los próximos 30 min): el satélite
  ve rayos a radio + 4 km de la localidad (error de ubicación del GLM) en ese
  plazo.
- Formación: aparece un núcleo NUEVO de 26,2 dBZ o más a 15 km o menos de la
  nube avisada dentro de los 60 min (si ya estaba en la imagen del aviso, no
  se cuenta: no es una tormenta que se forma).
- Ambiente "favorable a tormentas": hay rayos en los 240 km en las 6 h
  siguientes (en ClimaAR "tormenta" es eco con rayos). "Favorable a tormentas
  severas": en las 6 h hay un núcleo de 55 dBZ o más con rayos, o una ráfaga
  de 70 km/h o más medida en una localidad con eco de tormenta encima.
- Viento y lluvia que no salen de una estación (radar, modelo, eco en arco):
  la estación de esa localidad mide en la hora siguiente el nivel dicho o más.
- Rayos "severa": en la hora siguiente la localidad mide ráfaga de 70 km/h o
  más o lluvia fuerte.
- Granizo: no hay una medición automática de granizo; se registra lo dicho y
  queda "sin forma de medir" (no se inventa un acierto).

Escribe solo lo suyo: data/ia/verificador/estado.json, resumen.json y
casos/AAAA-MM.jsonl (un renglón por aviso resuelto). EN PARALELO: no cambia lo
que se ve. Falla segura: nunca corta el ciclo.
"""
from __future__ import annotations

import json
import math
import os
import statistics
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

BASE = Path(__file__).resolve().parents[1]
for _p in (BASE, BASE / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

VERSION = "1.0.0"
DATA = BASE / "data"
CAPAS = DATA / "radar" / "nowcast_capas.json"
RADAR_NOWCAST = DATA / "radar" / "radar_nowcast.json"
SUPERFICIE = DATA / "ia" / "estaciones" / "senales_superficie.json"
RAYOS = DATA / "goes19" / "rayos_mapa.json"
FINAL = DATA / "ia" / "resultado_final.json"
PREDICCION = DATA / "ia" / "prediccion_localidad.json"
FORMACION = DATA / "ia" / "formacion_tormentas.json"
ALARMA = DATA / "ia" / "estaciones" / "alarma_llegada.json"
CALOR = DATA / "ia" / "calor.json"
CARPETA = DATA / "ia" / "verificador"
ESTADO = CARPETA / "estado.json"
RESUMEN = CARPETA / "resumen.json"
CASOS = CARPETA / "casos"
LOCALIDADES = BASE / "config" / "localidades.json"

# Cortes (los mismos de los avisos; escala de dBZ corregida el 01/12/2026).
UMBRAL_LLUVIA = 15.57
UMBRAL_TORMENTA = 26.19
NUCLEO_SEVERO_DBZ = 55.0
RAFAGA_SEVERA_KMH = 70.0
FORMACION_RADIO_KM = 15.0      # el centro del núcleo nuevo, cerca de la nube avisada
FORMACION_PLAZO_MIN = 60.0     # la verificación estricta del aviso (bloque 5/8)
AMBIENTE_PLAZO_MIN = 360.0
FENOMENO_PLAZO_MIN = 60.0
SOBRE_PLAZO_MIN = 30.0         # "sobre la localidad en los próximos 30 min"
SOBRE_MARGEN_KM = 4.0          # error de ubicación de los rayos del GLM (igual que celdas_localidad)
TOLERANCIA_LLEGADA_MIN = 20.0
RAYOS_SEVERA_KM = 30.0          # misma distancia que el índice de tormenta eléctrica
RAYOS_SIGUEN_10MIN = 20         # 2 rayos por minuto ("frecuente")
AGRUPAR_MIN = 25.0             # avisos seguidos de lo mismo = un aviso
HUECO_RADAR_MAX_MIN = 30.0     # imágenes más separadas: no se sabe qué pasó
SECO_ANTES_MIN = 60.0          # una llegada nueva: sin eco la hora anterior
SIN_RADAR_RESOLVER_MIN = 180.0  # sin radar de su plazo después de esto: sin datos
OBS_HORAS = 8.0                # cuánto de lo observado se guarda
RECIENTES_HORAS = 8.0          # avisos resueltos que se guardan para las omisiones
CASOS_MIN = 30                 # con menos casos: "sin medir"
ACIERTO_POSIBLE_MAX = 60.0     # con 6 de cada 10 o menos: "posible"
ANTICIPACIONES_MAX = 500
EDAD_RADAR_MAX_MIN = 40.0
EDAD_ESTACIONES_MAX_MIN = 20.0
EDAD_RAYOS_MAX_MIN = 20.0
EDAD_SALIDA_MAX_MIN = 25.0     # lo que se ve tiene que ser de este ciclo

# Herramienta -> lo que se muestra de ella (para el resumen de la página).
HERRAMIENTAS: dict[str, dict[str, str]] = {
    "llegada_tormenta": {"nombre": "Aviso de llegada de tormenta",
                         "que_se_controla": "que la tormenta llegue a 10 km o menos de la localidad antes de la hora dicha + 20 min"},
    "llegada_lluvia": {"nombre": "Aviso de llegada de lluvia",
                       "que_se_controla": "que la lluvia llegue a 10 km o menos de la localidad antes de la hora dicha + 20 min"},
    "frase_tormenta": {"nombre": "Frase \"¿se acerca algo?\" (tormenta)",
                       "que_se_controla": "que la tormenta llegue antes de la hora dicha + 20 min"},
    "frase_lluvia": {"nombre": "Frase \"¿se acerca algo?\" (lluvia)",
                     "que_se_controla": "que la lluvia llegue antes de la hora dicha + 20 min"},
    "frase_posible_tormenta": {"nombre": "Frase \"Posible tormenta acercándose, sin confirmar\"",
                               "que_se_controla": "que la tormenta llegue antes de la hora dicha + 20 min"},
    "sobre_localidad": {"nombre": "Tormenta eléctrica sobre la localidad",
                        "que_se_controla": "que haya rayos sobre la localidad (radio + 4 km) en los 30 min siguientes"},
    "ya_llega": {"nombre": "\"Ya llega\" por estaciones",
                 "que_se_controla": "que la lluvia o tormenta llegue antes de la hora dicha + 20 min"},
    "formacion_posible": {"nombre": "Posible tormenta formándose",
                          "que_se_controla": "que aparezca un eco de tormenta nuevo a 15 km o menos de la nube en 60 min"},
    "formacion_se_forma": {"nombre": "Se está formando una tormenta",
                           "que_se_controla": "que aparezca un eco de tormenta nuevo a 15 km o menos de la nube en 60 min"},
    "ambiente_tormentas": {"nombre": "Ambiente favorable a tormentas",
                           "que_se_controla": "que haya rayos en los 240 km en las 6 h siguientes"},
    "ambiente_severas": {"nombre": "Ambiente favorable a tormentas severas",
                         "que_se_controla": "que haya un núcleo de 55 dBZ con rayos o una ráfaga de 70 km/h con tormenta en las 6 h siguientes"},
    "viento": {"nombre": "Nivel de viento (sin estación que lo mida)",
               "que_se_controla": "que la estación de la localidad mida ese nivel o más en la hora siguiente"},
    "lluvia_radar": {"nombre": "Nivel de lluvia por radar",
                     "que_se_controla": "que el pluviómetro de la localidad mida ese nivel o más en la hora siguiente"},
    # 02/12/2026: "severa" son rayos muy frecuentes (ya no el salto). Se controla que la actividad
    # eléctrica siga (que no sea un destello falso del satélite) y se guarda qué vino después en
    # la localidad: ráfaga de 70 km/h, lluvia fuerte o solo rayos (pedido de Lucas).
    "rayos_severa": {"nombre": "Rayos \"severa\" (muy frecuentes)",
                     "que_se_controla": "que sigan cayendo rayos frecuentes (2 o más por minuto) a 30 km de la "
                                        "localidad en la hora siguiente; aparte se cuenta qué vino después "
                                        "(ráfaga de 70 km/h, lluvia fuerte o solo rayos)"},
    "granizo": {"nombre": "Nivel de granizo",
                "que_se_controla": "no hay medición automática de granizo"},
    "calor": {"nombre": "Advertencia por calor (con días pronosticados)",
              "que_se_controla": "que el aeropuerto mida la máxima (y la mínima, si es ola de calor) sobre el "
                                 "umbral del SMN en cada día pronosticado"},
}
LLEGADAS = {"llegada_tormenta", "llegada_lluvia", "frase_tormenta", "frase_lluvia", "frase_posible_tormenta",
            "ya_llega"}


# ------------------------------------------------------------
# utilidades
# ------------------------------------------------------------

def iso(dt: datetime | None) -> str | None:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") if dt else None


def parse(t: Any) -> datetime | None:
    if not isinstance(t, str) or not t.strip():
        return None
    try:
        dt = datetime.fromisoformat(t.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt.astimezone(timezone.utc) if dt.tzinfo else None


def num(v: Any) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def leer(path: Path) -> dict:
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def edad(t: Any, ahora: datetime) -> float | None:
    dt = parse(t)
    return None if dt is None else (ahora - dt).total_seconds() / 60.0


def fresco(t: Any, ahora: datetime, maximo: float) -> bool:
    e = edad(t, ahora)
    return e is not None and -5.0 <= e <= maximo


def km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 6371.0 * 2 * math.asin(math.sqrt(min(1.0, a)))


def guardar_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as h:
        json.dump(data, h, ensure_ascii=False, separators=(",", ":"))
    os.replace(tmp, path)


def grado_viento(kmh: float | None) -> int:
    from indices_fenomenos import grado_viento_kmh
    return grado_viento_kmh(kmh)


def grado_lluvia(mm_1h: float | None) -> int:
    from indices_fenomenos import grado_lluvia_mm_h
    return grado_lluvia_mm_h(mm_1h or 0.0) if mm_1h is not None else 0


# ------------------------------------------------------------
# 1. lo observado
# ------------------------------------------------------------

def nucleos_region(radar: dict) -> list[list[float]]:
    """[lat, lon, dBZ] de cada núcleo georreferenciado de la imagen."""
    nc = radar.get("nowcast") if isinstance(radar.get("nowcast"), dict) else {}
    salida = []
    for n in nc.get("nucleos_georreferenciados") or []:
        if not isinstance(n, dict):
            continue
        g = n.get("georreferencia") or {}
        la, lo = num(g.get("latitud")), num(g.get("longitud"))
        dbz = max([x for x in (num(n.get("dbz")), num(n.get("dbz_max"))) if x is not None], default=None)
        if None not in (la, lo, dbz):
            salida.append([round(la, 4), round(lo, 4), round(dbz, 1)])
    return salida


def rayos_10min(rayos: dict, ahora: datetime) -> int | None:
    if not fresco(rayos.get("actualizado_utc"), ahora, EDAD_RAYOS_MAX_MIN):
        return None
    t0 = ahora.timestamp() - 600.0
    total = 0
    for r in rayos.get("rayos") or []:
        if isinstance(r, (list, tuple)) and len(r) >= 3:
            t = num(r[2])
            if t is not None and t0 <= t <= ahora.timestamp() + 60:
                total += int(num(r[3]) or 1) if len(r) > 3 else 1
    return total


def zonas_localidades() -> dict[str, tuple[float, float, float]]:
    """(lat, lon, radio_km) de cada localidad (config/localidades.json)."""
    salida = {}
    for loc in leer(LOCALIDADES).get("localidades") or []:
        la, lo = num(loc.get("lat")), num(loc.get("lon"))
        if loc.get("id") and None not in (la, lo):
            salida[loc["id"]] = (la, lo, num(loc.get("radio_km")) or 4.0)
    return salida


def rayos_por_localidad(rayos: dict, ahora: datetime, zonas: dict,
                        radio_fijo_km: float | None = None) -> dict[str, int] | None:
    """Rayos de los últimos 10 min a radio + 4 km de cada localidad, o a `radio_fijo_km`
    (None: datos viejos)."""
    if not fresco(rayos.get("actualizado_utc"), ahora, EDAD_RAYOS_MAX_MIN):
        return None
    t0 = ahora.timestamp() - 600.0
    salida = {k: 0 for k in zonas}
    for r in rayos.get("rayos") or []:
        if not isinstance(r, (list, tuple)) or len(r) < 3:
            continue
        la, lo, t = num(r[0]), num(r[1]), num(r[2])
        if None in (la, lo, t) or not t0 <= t <= ahora.timestamp() + 60:
            continue
        for k, (zla, zlo, radio) in zonas.items():
            if km(la, lo, zla, zlo) <= (radio_fijo_km if radio_fijo_km is not None else radio + SOBRE_MARGEN_KM):
                salida[k] += int(num(r[3]) or 1) if len(r) > 3 else 1
    return salida


def observar(ahora: datetime, capas: dict, radar: dict, sup: dict, rayos: dict) -> dict:
    obs: dict[str, Any] = {"t": iso(ahora)}
    o = capas.get("observado_radar") if isinstance(capas.get("observado_radar"), dict) else {}
    rt = o.get("radar_utc")
    if rt and fresco(rt, ahora, EDAD_RADAR_MAX_MIN + 30.0):
        obs["radar_utc"] = rt
        obs["r10"] = {k: num(v) for k, v in (o.get("hasta_10km") or {}).items() if num(v) is not None}
        nc = radar.get("nowcast") if isinstance(radar.get("nowcast"), dict) else {}
        # Los núcleos solo si son de la misma imagen (si no, no se sabe de cuándo son).
        if str(radar.get("actualizado") or nc.get("radar_timestamp") or "")[:16] == str(rt)[:16]:
            obs["nucleos"] = nucleos_region(radar)
    if fresco(sup.get("generado_utc"), ahora, EDAD_ESTACIONES_MAX_MIN):
        est = {}
        for k, v in (sup.get("localidades") or {}).items():
            if not isinstance(v, dict):
                continue
            item = {}
            if num(v.get("lluvia_1h_mm")) is not None:
                item["mm1h"] = num(v.get("lluvia_1h_mm"))
            if num(v.get("rafaga_max_kmh")) is not None:
                item["raf"] = num(v.get("rafaga_max_kmh"))
            if item:
                est[k] = item
        obs["est"] = est
    n = rayos_10min(rayos, ahora)
    if n is not None:
        obs["rayos_10min"] = n
    zonas = zonas_localidades()
    rl = rayos_por_localidad(rayos, ahora, zonas)
    if rl is not None:
        obs["rayos_loc"] = rl
    r30 = rayos_por_localidad(rayos, ahora, zonas, RAYOS_SEVERA_KM)
    if r30 is not None:
        obs["rayos_30"] = r30
    return obs


def agregar_obs(estado: dict, obs: dict, ahora: datetime) -> bool:
    """Guarda lo observado; una imagen de radar se guarda una sola vez. Devuelve True si
    la imagen de radar es nueva."""
    lista = estado.setdefault("obs", [])
    nueva = bool(obs.get("radar_utc")) and all(o.get("radar_utc") != obs["radar_utc"] for o in lista)
    if not nueva and obs.get("radar_utc"):
        obs = {k: v for k, v in obs.items() if k not in ("radar_utc", "r10", "nucleos")}
    lista.append(obs)
    limite = ahora - timedelta(hours=OBS_HORAS)
    estado["obs"] = [o for o in lista if (parse(o.get("t")) or ahora) >= limite]
    return nueva


def serie_radar(estado: dict) -> list[tuple[datetime, dict]]:
    salida = sorted(((parse(o["radar_utc"]), o) for o in estado.get("obs") or [] if o.get("radar_utc")),
                    key=lambda x: x[0])
    return [(t, o) for t, o in salida if t is not None]


# ------------------------------------------------------------
# 2. lo dicho (lo que la página muestra en este ciclo)
# ------------------------------------------------------------

def herramienta_de_fenomeno(clave: str, f: dict) -> str | None:
    """Qué herramienta del verificador controla un nivel de fenómeno que se ve. Lo que mide
    una estación es una medición, no un pronóstico: no se verifica."""
    g = int(num((f or {}).get("grado")) or 0)
    fuente = str((f or {}).get("fuente") or "")
    if g <= 0:
        return None
    if clave == "viento" and "estaciones" not in fuente:
        return "viento"
    if clave == "lluvia" and "estaciones" not in fuente:
        return "lluvia_radar"
    if clave == "electrica" and g >= 4:
        return "rayos_severa"
    if clave == "granizo":
        return "granizo"
    return None


def dichos(ahora: datetime, final: dict, pred: dict, form: dict, alarma: dict,
           calor: dict | None = None) -> list[dict]:
    salida: list[dict] = []
    # Advertencia por calor con días pronosticados (scripts/calor.py): se controla con el
    # aeropuerto cuando terminan esos días (la máxima se mide hasta las 21 h).
    calor = calor or {}
    if (fresco(calor.get("generado_utc"), ahora, EDAD_SALIDA_MAX_MIN)
            and str(calor.get("estado") or "").startswith("posible_") and calor.get("dias_pronosticados")):
        ultimo = max(calor["dias_pronosticados"])
        fin = datetime.fromisoformat(ultimo + "T21:30:00-03:00").astimezone(timezone.utc)
        salida.append({"h": "calor", "loc": "bahia_blanca", "clave": (calor.get("dias") or [{}])[0].get("fecha", ""),
                       "hasta": iso(fin),
                       "dice": {"estado": calor["estado"], "dias_pronosticados": calor["dias_pronosticados"],
                                "con_minima": calor["estado"].endswith("ola_de_calor")}})
    tipo = final.get("tipo_tiempo") if isinstance(final.get("tipo_tiempo"), dict) else {}
    if fresco(final.get("actualizado_utc"), ahora, EDAD_SALIDA_MAX_MIN):
        for loc, v in (tipo.get("localidades") or {}).items():
            if not isinstance(v, dict):
                continue
            av = v.get("aviso_llegada")
            m = num((av or {}).get("minutos_desde_ahora"))
            if isinstance(av, dict) and av.get("tipo") in ("tormenta", "lluvia") and m is not None:
                salida.append({"h": f"llegada_{av['tipo']}", "loc": loc,
                               "hasta": iso(ahora + timedelta(minutes=m + TOLERANCIA_LLEGADA_MIN)),
                               "dice": {"min": round(m, 1), "clase": av.get("clase")}})
            sobre = v.get("sobre_la_localidad")
            if isinstance(sobre, dict):
                salida.append({"h": "sobre_localidad", "loc": loc,
                               "hasta": iso(ahora + timedelta(minutes=SOBRE_PLAZO_MIN)),
                               "dice": {"min": num(sobre.get("minutos")), "probabilidad": num(sobre.get("probabilidad"))}})
            for clave, f in (v.get("fenomenos") or {}).items():
                if not isinstance(f, dict):
                    continue
                g = int(num(f.get("grado")) or 0)
                if g <= 0 or f.get("cuando") not in (None, "ahora"):
                    continue
                fuente = str(f.get("fuente") or "")
                h = herramienta_de_fenomeno(clave, f)
                if h:
                    salida.append({"h": h, "loc": loc, "clave": str(g),
                                   "hasta": iso(ahora + timedelta(minutes=FENOMENO_PLAZO_MIN)),
                                   "dice": {"grado": g, "fuente": fuente}})
        amb = tipo.get("ambiente") if isinstance(tipo.get("ambiente"), dict) else {}
        nivel = amb.get("nivel")
        # Bloque 12: el ambiente se muestra como favorable solo con algo visto en el radar o el
        # satélite ("confirmado"); el modelo solo no es un aviso.
        if nivel in ("favorable_tormentas", "favorable_severas") and amb.get("confirmado", True):
            h = "ambiente_severas" if nivel == "favorable_severas" else "ambiente_tormentas"
            salida.append({"h": h, "loc": "region",
                           "hasta": iso(ahora + timedelta(minutes=AMBIENTE_PLAZO_MIN)),
                           "dice": {"cape": amb.get("cape"), "cizalladura_kmh": amb.get("cizalladura_850_500_kmh")}})
    if fresco(pred.get("generado_utc"), ahora, EDAD_SALIDA_MAX_MIN):
        for loc, v in (pred.get("localidades") or {}).items():
            if not isinstance(v, dict):
                continue
            e = v.get("estado")
            tipo_f = ("tormenta" if e in ("tormenta", "tormenta_llegando") else "lluvia" if e == "lluvia"
                      else "posible_tormenta" if e == "tormenta_sin_confirmar" else None)
            lleg = parse(v.get("llegada_utc"))
            if tipo_f and lleg is not None:
                salida.append({"h": f"frase_{tipo_f}", "loc": loc,
                               "hasta": iso(max(lleg, ahora) + timedelta(minutes=TOLERANCIA_LLEGADA_MIN)),
                               "dice": {"llegada_utc": iso(lleg)}})
    if fresco(form.get("generado_utc"), ahora, EDAD_SALIDA_MAX_MIN):
        segs = form.get("seguimiento") if isinstance(form.get("seguimiento"), list) else \
            ((form.get("entrada") or {}).get("seguimiento") or [])
        puntos = {s.get("id"): s for s in segs if isinstance(s, dict)}
        for loc, v in (form.get("localidades") or {}).items():
            g = int(num((v or {}).get("grado")) or 0)
            if g not in (2, 3):   # lo que se ve en la página (app.py, FORMACION_TEXTOS)
                continue
            pts = []
            for sid in (v.get("seguimientos") or []):
                s = puntos.get(sid) or {}
                la, lo = num(s.get("latitud")), num(s.get("longitud"))
                if la is not None and lo is not None:
                    pts.append([round(la, 4), round(lo, 4)])
            salida.append({"h": "formacion_se_forma" if g == 3 else "formacion_posible", "loc": loc,
                           "hasta": iso(ahora + timedelta(minutes=FORMACION_PLAZO_MIN)),
                           "dice": {"grado": g, "puntos": pts[:5], "nube_km": num(v.get("nube_mas_cercana_km"))}})
    if fresco(alarma.get("generado_utc"), ahora, EDAD_SALIDA_MAX_MIN):
        for loc, v in (alarma.get("localidades") or {}).items():
            m = num((v or {}).get("minutos"))
            if (v or {}).get("estado") == "ya_llega" and m is not None:
                salida.append({"h": "ya_llega", "loc": loc,
                               "hasta": iso(ahora + timedelta(minutes=m + TOLERANCIA_LLEGADA_MIN)),
                               "dice": {"min": m}})
    return salida


def registrar(estado: dict, nuevos: list[dict], ahora: datetime, radar_utc: str | None) -> None:
    """Junta cada dicho con el aviso abierto de lo mismo (un aviso = avisos seguidos)."""
    abiertos = estado.setdefault("abiertos", {})
    for d in nuevos:
        clave = f"{d['h']}|{d['loc']}|{d.get('clave', '')}"
        ep = abiertos.get(clave)
        if ep is None and d["h"] == "calor":
            # La advertencia por calor dura días: un corte del ciclo no la parte en dos avisos.
            for i, c in enumerate(estado.get("cerrados") or []):
                if f"{c['h']}|{c['loc']}|{c.get('clave', '')}" == clave:
                    ep = abiertos[clave] = estado["cerrados"].pop(i)
                    break
        if ep and (d["h"] == "calor" or (ahora - parse(ep["ultimo"])).total_seconds() / 60.0 <= AGRUPAR_MIN):
            ep["ultimo"] = iso(ahora)
            if d["h"] == "calor":
                ep["dice"]["dias_pronosticados"] = sorted(set(ep["dice"].get("dias_pronosticados") or [])
                                                          | set(d["dice"].get("dias_pronosticados") or []))
            ep["hasta"] = max(ep["hasta"], d["hasta"])
            ep["veces"] = ep.get("veces", 1) + 1
            if d["h"].startswith("formacion"):
                ep["dice"]["puntos"] = (ep["dice"].get("puntos") or []) + [p for p in d["dice"].get("puntos") or []
                                                                         if p not in (ep["dice"].get("puntos") or [])][:5]
            continue
        if ep:
            cerrar(estado, clave)
        abiertos[clave] = {"h": d["h"], "loc": d["loc"], "clave": d.get("clave", ""),
                           "desde": iso(ahora), "ultimo": iso(ahora),
                           "radar_desde": radar_utc, "hasta": d["hasta"], "dice": d["dice"], "veces": 1}
    # Lo que ya no se muestra queda cerrado (espera su plazo para resolverse).
    for clave in [c for c, ep in abiertos.items() if (ahora - parse(ep["ultimo"])).total_seconds() / 60.0 > AGRUPAR_MIN]:
        cerrar(estado, clave)


def cerrar(estado: dict, clave: str) -> None:
    ep = estado.get("abiertos", {}).pop(clave, None)
    if ep:
        estado.setdefault("cerrados", []).append(ep)


# ------------------------------------------------------------
# 3. resolver
# ------------------------------------------------------------

def _ventana(serie: list[tuple[datetime, dict]], desde: datetime, hasta: datetime) -> list[tuple[datetime, dict]]:
    return [(t, o) for t, o in serie if desde <= t <= hasta]


def _cubierta(ventana: list[tuple[datetime, dict]], desde: datetime, hasta: datetime) -> bool:
    """La ventana tiene imágenes de radar sin huecos de más de 30 min."""
    if not ventana:
        return False
    tiempos = [desde] + [t for t, _ in ventana] + [hasta]
    return all((b - a).total_seconds() / 60.0 <= HUECO_RADAR_MAX_MIN for a, b in zip(tiempos, tiempos[1:]))


def resolver_llegada(ep: dict, serie: list[tuple[datetime, dict]]) -> dict:
    umbral = UMBRAL_TORMENTA if ep["h"].endswith("tormenta") else UMBRAL_LLUVIA
    desde = parse(ep.get("radar_desde")) or parse(ep["desde"]) - timedelta(minutes=20)
    hasta = parse(ep["hasta"])
    ventana = _ventana(serie, desde, hasta)
    for t, o in ventana:
        if (o.get("r10") or {}).get(ep["loc"], 0.0) >= umbral:
            ant = round((t - parse(ep["desde"])).total_seconds() / 60.0, 1)
            # Llegó antes de que el aviso se pudiera ver: aviso tarde, no es un acierto.
            return {"resultado": "cumplido" if ant > 0 else "tarde", "llego_utc": iso(t), "anticipacion_min": ant}
    if not _cubierta(ventana, desde, hasta):
        return {"resultado": "sin_datos"}
    return {"resultado": "no_cumplido"}


def resolver_formacion(ep: dict, serie: list[tuple[datetime, dict]]) -> dict:
    """Eco de tormenta NUEVO cerca de la nube: se busca desde 10 min antes de que el aviso se
    viera (la imagen del satélite que lo dio) hasta 60 min después. Si en la imagen de radar
    del aviso ya había tormenta ahí, no es una que se forma y no se cuenta."""
    radar0 = parse(ep.get("radar_desde"))
    desde = parse(ep["desde"]) - timedelta(minutes=10)
    hasta = parse(ep["hasta"])
    pts = ep["dice"].get("puntos") or []
    if not pts:
        return {"resultado": "sin_datos"}

    def cerca(o):
        return next((dbz for la, lo, dbz in o.get("nucleos") or [] if dbz >= UMBRAL_TORMENTA
                     and any(km(la, lo, p[0], p[1]) <= FORMACION_RADIO_KM for p in pts)), None)

    inicial = next((o for t, o in serie if radar0 is not None and t == radar0 and "nucleos" in o), None)
    if inicial is not None and cerca(inicial) is not None:
        return {"resultado": "ya_estaba"}
    ventana = [(t, o) for t, o in _ventana(serie, desde, hasta) if "nucleos" in o]
    for t, o in ventana:
        dbz = cerca(o)
        if dbz is not None:
            return {"resultado": "cumplido", "eco_utc": iso(t), "dbz": dbz,
                    "anticipacion_min": round((t - parse(ep["desde"])).total_seconds() / 60.0, 1)}
    if not _cubierta(ventana, desde, hasta):
        return {"resultado": "sin_datos"}
    return {"resultado": "no_cumplido"}


def severa_observada(o: dict) -> bool:
    con_rayos = (o.get("rayos_10min") or 0) > 0
    if con_rayos and any(n[2] >= NUCLEO_SEVERO_DBZ for n in o.get("nucleos") or []):
        return True
    r10 = o.get("r10") or {}
    return any((e.get("raf") or 0) >= RAFAGA_SEVERA_KMH and r10.get(loc, 0.0) >= UMBRAL_TORMENTA
               for loc, e in (o.get("est") or {}).items())


def resolver_ambiente(ep: dict, obs: list[dict]) -> dict:
    desde, hasta = parse(ep["desde"]), parse(ep["hasta"])
    lista = [o for o in obs if desde <= (parse(o.get("t")) or desde) <= hasta]
    con_rayos = [o for o in lista if o.get("rayos_10min") is not None]
    if ep["h"] == "ambiente_tormentas":
        hubo = any(o["rayos_10min"] > 0 for o in con_rayos)
    else:
        hubo = any(severa_observada(o) for o in lista)
    if hubo:
        return {"resultado": "cumplido"}
    # Sin rayos ni radar de buena parte del plazo no se puede decir que no pasó.
    if len(con_rayos) < 0.5 * AMBIENTE_PLAZO_MIN / 10.0:
        return {"resultado": "sin_datos"}
    return {"resultado": "no_cumplido"}


def resolver_sobre(ep: dict, obs: list[dict]) -> dict:
    """Rayos sobre la localidad (radio + 4 km) entre que el aviso se vio y su plazo."""
    desde, hasta = parse(ep["desde"]), parse(ep["hasta"])
    lista = [o["rayos_loc"] for o in obs if "rayos_loc" in o
             and desde <= (parse(o.get("t")) or desde) <= hasta + timedelta(minutes=10)]
    if any((r or {}).get(ep["loc"], 0) > 0 for r in lista):
        return {"resultado": "cumplido"}
    if len(lista) < 2:
        return {"resultado": "sin_datos"}
    return {"resultado": "no_cumplido"}


def resolver_calor(ep: dict, historial=None) -> dict:
    """Cada día pronosticado, contra el parte del aeropuerto (scripts/calor.py)."""
    import calor as cal

    medidos = cal.dias_medidos(cal.leer_medido(historial or cal.HISTORIAL), datetime.now(timezone.utc).date())
    con_min = bool(ep["dice"].get("con_minima"))
    dias = []
    for f in ep["dice"].get("dias_pronosticados") or []:
        m = medidos.get(datetime.fromisoformat(f).date()) or {}
        if m.get("tmax") is None or (con_min and m.get("tmin") is None):
            return {"resultado": "sin_datos"}
        ok = m["tmax"] >= cal.UMBRAL_TMAX and (not con_min or m["tmin"] >= cal.UMBRAL_TMIN)
        dias.append({"fecha": f, "tmax": m["tmax"], "tmin": m.get("tmin"), "cumple": ok})
    if not dias:
        return {"resultado": "sin_datos"}
    return {"resultado": "cumplido" if all(d["cumple"] for d in dias) else "no_cumplido", "dias": dias}


def resolver_estacion(ep: dict, obs: list[dict]) -> dict:
    """Viento, lluvia por radar y rayos "severa", contra la estación de la localidad."""
    desde, hasta = parse(ep["desde"]), parse(ep["hasta"])
    lista = [(o.get("est") or {}).get(ep["loc"]) for o in obs if desde <= (parse(o.get("t")) or desde) <= hasta]
    lista = [e for e in lista if e]
    g = int(ep["dice"].get("grado") or 0)
    if ep["h"] == "viento":
        rafs = [e["raf"] for e in lista if "raf" in e]
        if not rafs:
            return {"resultado": "sin_datos"}
        medido = grado_viento(max(rafs))
        return {"resultado": "cumplido" if medido >= g else "no_cumplido", "medido_grado": medido,
                "rafaga_max_kmh": max(rafs)}
    if ep["h"] == "lluvia_radar":
        mms = [e["mm1h"] for e in lista if "mm1h" in e]
        if not mms:
            return {"resultado": "sin_datos"}
        medido = grado_lluvia(max(mms))
        return {"resultado": "cumplido" if medido >= g else "no_cumplido", "medido_grado": medido,
                "mm_1h_max": max(mms)}
    if ep["h"] == "rayos_severa":
        rafs = [e["raf"] for e in lista if "raf" in e]
        mms = [e["mm1h"] for e in lista if "mm1h" in e]
        raf_fuerte = bool(rafs) and max(rafs) >= RAFAGA_SEVERA_KMH
        lluvia_fuerte = bool(mms) and grado_lluvia(max(mms)) >= 3
        despues = ("sin_estacion" if not rafs and not mms else
                   "rafaga_y_lluvia_fuerte" if raf_fuerte and lluvia_fuerte else
                   "rafaga" if raf_fuerte else "lluvia_fuerte" if lluvia_fuerte else "solo_rayos")
        # ¿Siguieron los rayos frecuentes? (desde 10 min después de que se vio, para no contar
        # los mismos rayos que lo hicieron "severa").
        r30 = [(o.get("rayos_30") or {}).get(ep["loc"]) for o in obs if "rayos_30" in o
               and desde + timedelta(minutes=10) <= (parse(o.get("t")) or desde) <= hasta]
        r30 = [x for x in r30 if x is not None]
        base = {"despues": despues, "rafaga_max_kmh": max(rafs) if rafs else None,
                "mm_1h_max": max(mms) if mms else None}
        if len(r30) < 2:
            return {"resultado": "sin_datos", **base}
        return {"resultado": "cumplido" if max(r30) >= RAYOS_SIGUEN_10MIN else "no_cumplido",
                "rayos_30km_10min_max": max(r30), **base}
    return {"resultado": "sin_forma_de_medir"}


def resolver(estado: dict, ahora: datetime) -> list[dict]:
    """Resuelve los avisos cerrados cuyo plazo ya está cubierto por el radar (o ya pasó
    demasiado sin radar)."""
    serie = serie_radar(estado)
    ultimo_radar = serie[-1][0] if serie else None
    obs = estado.get("obs") or []
    hechos, quedan = [], []
    for ep in estado.get("cerrados") or []:
        hasta = parse(ep.get("hasta"))
        if hasta is None:
            continue
        h = ep["h"]
        por_radar = h in LLEGADAS or h.startswith("formacion")
        listo = ((ultimo_radar is not None and ultimo_radar >= hasta) if por_radar
                 else ahora >= hasta + timedelta(minutes=10) if h == "sobre_localidad" else ahora >= hasta)
        vencido = (ahora - hasta).total_seconds() / 60.0 > SIN_RADAR_RESOLVER_MIN
        if not listo and not vencido:
            quedan.append(ep)
            continue
        if h in LLEGADAS:
            res = resolver_llegada(ep, serie)
        elif h.startswith("formacion"):
            res = resolver_formacion(ep, serie)
        elif h.startswith("ambiente"):
            res = resolver_ambiente(ep, obs)
        elif h == "sobre_localidad":
            res = resolver_sobre(ep, obs)
        elif h == "calor":
            res = resolver_calor(ep)
        else:
            res = resolver_estacion(ep, obs)
        hechos.append({**ep, **res, "resuelto_utc": iso(ahora)})
    estado["cerrados"] = quedan
    return hechos


def omisiones(estado: dict, ahora: datetime) -> list[dict]:
    """Llegadas a cada localidad que pasaron (vistas en una imagen nueva) y tormentas severas
    en la región: ¿alguien lo avisó antes?"""
    serie = serie_radar(estado)
    if not serie:
        return []
    t_ult, o_ult = serie[-1]
    if estado.get("ultima_imagen_omisiones") == o_ult.get("radar_utc"):
        return []
    estado["ultima_imagen_omisiones"] = o_ult.get("radar_utc")
    avisos = (list((estado.get("abiertos") or {}).values()) + list(estado.get("cerrados") or [])
              + list(estado.get("recientes") or []))
    salida = []
    previas = [(t, o) for t, o in serie[:-1] if (t_ult - t).total_seconds() / 60.0 <= SECO_ANTES_MIN + 1]
    continuas = _cubierta(previas, t_ult - timedelta(minutes=SECO_ANTES_MIN), t_ult)
    for loc, dbz in (o_ult.get("r10") or {}).items():
        for tipo, umbral in (("tormenta", UMBRAL_TORMENTA), ("lluvia", UMBRAL_LLUVIA)):
            if dbz < umbral or not continuas or any((o.get("r10") or {}).get(loc, 0.0) >= umbral for _, o in previas):
                continue
            hs = {"tormenta": ("llegada_tormenta",), "lluvia": ("llegada_lluvia", "llegada_tormenta")}[tipo]
            previos = [a for a in avisos if a["h"] in hs and a["loc"] == loc and parse(a["desde"]) <= t_ult
                       and (t_ult - parse(a["ultimo"])).total_seconds() / 60.0 <= 120.0]
            primero = min((parse(a["desde"]) for a in previos), default=None)
            salida.append({"h": f"llegada_{tipo}", "tipo_caso": "llegada", "loc": loc, "llego_utc": iso(t_ult),
                           "avisada": primero is not None,
                           "anticipacion_min": round((t_ult - primero).total_seconds() / 60.0, 1) if primero else None})
    if severa_observada(o_ult):
        ult = parse(estado.get("ultima_severa_utc"))
        if ult is None or (t_ult - ult).total_seconds() / 60.0 > AMBIENTE_PLAZO_MIN:
            estado["ultima_severa_utc"] = iso(t_ult)
            previos = [a for a in avisos if a["h"] == "ambiente_severas"
                       and (t_ult - parse(a["desde"])).total_seconds() / 60.0 <= AMBIENTE_PLAZO_MIN]
            salida.append({"h": "ambiente_severas", "tipo_caso": "severa", "loc": "region", "llego_utc": iso(t_ult),
                           "avisada": bool(previos)})
    return salida


# ------------------------------------------------------------
# 4. acumulado y resumen
# ------------------------------------------------------------

def acumular(estado: dict, hechos: list[dict], omis: list[dict], ahora: datetime) -> None:
    acc = estado.setdefault("acumulado", {})
    for c in hechos:
        a = acc.setdefault(c["h"], {})
        a[c["resultado"]] = a.get(c["resultado"], 0) + 1
        if c.get("despues"):
            d = a.setdefault("despues", {})
            d[c["despues"]] = d.get(c["despues"], 0) + 1
        if c["resultado"] == "cumplido" and c.get("anticipacion_min") is not None:
            lista = a.setdefault("anticipaciones", [])
            lista.append(c["anticipacion_min"])
            del lista[:-ANTICIPACIONES_MAX]
    for c in omis:
        a = acc.setdefault(c["h"], {})
        k = "pasaron_avisadas" if c["avisada"] else "pasaron_sin_aviso"
        a[k] = a.get(k, 0) + 1
        if c.get("anticipacion_min") is not None:
            lista = a.setdefault("anticipacion_llegadas", [])
            lista.append(c["anticipacion_min"])
            del lista[:-ANTICIPACIONES_MAX]
    limite = ahora - timedelta(hours=RECIENTES_HORAS)
    estado["recientes"] = [c for c in (estado.get("recientes") or []) + hechos
                           if (parse(c.get("hasta")) or limite) >= limite][-400:]


def _mediana(xs: list[float]) -> float | None:
    return round(statistics.median(xs), 1) if xs else None


def resumen(estado: dict, ahora: datetime) -> dict:
    herramientas = {}
    for h, info in HERRAMIENTAS.items():
        a = (estado.get("acumulado") or {}).get(h) or {}
        cumplidos, no, tarde = a.get("cumplido", 0), a.get("no_cumplido", 0), a.get("tarde", 0)
        casos = cumplidos + no + tarde
        pct = round(100.0 * cumplidos / casos, 1) if casos else None
        if h == "granizo":
            estado_h = "sin forma de medir"
        elif casos < CASOS_MIN:
            estado_h = "sin medir"
        elif pct is not None and pct <= ACIERTO_POSIBLE_MAX:
            estado_h = "posible"
        else:
            estado_h = "medido"
        item = {**info, "estado": estado_h, "casos": casos, "cumplidos": cumplidos, "no_cumplidos": no,
                "sin_datos": a.get("sin_datos", 0) + a.get("sin_forma_de_medir", 0),
                "acierto_pct": pct, "de_cada_10": int(round(pct / 10.0)) if pct is not None else None}
        ants = [x for x in a.get("anticipaciones") or [] if x > 0]
        if h in LLEGADAS or h.startswith("llegada") or h.startswith("formacion"):
            item["anticipacion_mediana_min"] = _mediana(ants)
            item["cumplidos_tarde"] = tarde
        if a.get("despues"):
            item["despues"] = dict(a["despues"])   # qué vino después (rayos "severa")
        pas_av, pas_sin = a.get("pasaron_avisadas", 0), a.get("pasaron_sin_aviso", 0)
        if pas_av + pas_sin:
            item["pasaron"] = pas_av + pas_sin
            item["pasaron_avisadas_pct"] = round(100.0 * pas_av / (pas_av + pas_sin), 1)
            lleg = [x for x in a.get("anticipacion_llegadas") or [] if x > 0]
            if lleg:
                item["anticipacion_llegadas_mediana_min"] = _mediana(lleg)
        herramientas[h] = item
    return {
        "version": VERSION,
        "generado_utc": iso(ahora),
        "desde_utc": estado.get("desde_utc"),
        "reglas": {
            "casos_minimos": CASOS_MIN,
            "posible_si_acierto_hasta_pct": ACIERTO_POSIBLE_MAX,
            "anticipacion": "desde que el aviso se pudo ver en la página hasta que el radar lo vio llegar",
            "un_aviso": f"avisos seguidos de lo mismo en la misma localidad (hasta {AGRUPAR_MIN:.0f} min entre sí) cuentan una vez",
        },
        "herramientas": herramientas,
        "abiertos": len(estado.get("abiertos") or {}),
        "esperando_plazo": len(estado.get("cerrados") or []),
    }


def guardar_casos(hechos: list[dict], omis: list[dict], carpeta: Path = CASOS) -> None:
    if not hechos and not omis:
        return
    carpeta.mkdir(parents=True, exist_ok=True)
    for c in hechos + omis:
        mes = (c.get("resuelto_utc") or c.get("llego_utc") or iso(datetime.now(timezone.utc)))[:7]
        with (carpeta / f"{mes}.jsonl").open("a", encoding="utf-8") as h:
            h.write(json.dumps(c, ensure_ascii=False, separators=(",", ":")) + "\n")


# ------------------------------------------------------------
# ciclo
# ------------------------------------------------------------

# Cuando cambia la regla de un aviso, su cuenta empieza de cero: no se mezclan aciertos de
# reglas distintas. 02/12/2026 (plan 2, bloque 8): los grados del aviso de formación ahora
# usan el índice de elevación corregido con la estación (antes, el del GFS).
REGLAS_HERRAMIENTAS = {"formacion_posible": "indice_corregido_2026-12-02",
                       "formacion_se_forma": "indice_corregido_2026-12-02",
                       "rayos_severa": "muy_frecuentes_2026-12-02"}


def reiniciar_reglas_nuevas(estado: dict) -> list[str]:
    reglas = estado.setdefault("reglas_herramientas", {})
    reiniciadas = []
    for h, regla in REGLAS_HERRAMIENTAS.items():
        if reglas.get(h) == regla:
            continue
        (estado.get("acumulado") or {}).pop(h, None)
        if isinstance(estado.get("abiertos"), dict):
            estado["abiertos"] = {k: v for k, v in estado["abiertos"].items() if (v or {}).get("h") != h}
        if isinstance(estado.get("cerrados"), list):
            estado["cerrados"] = [c for c in estado["cerrados"] if (c or {}).get("h") != h]
        reglas[h] = regla
        reiniciadas.append(h)
    return reiniciadas


def ciclo(ahora: datetime, entradas: dict[str, dict], estado: dict) -> tuple[dict, dict, list[dict], list[dict]]:
    estado.setdefault("version", VERSION)
    estado.setdefault("desde_utc", iso(ahora))
    reiniciar_reglas_nuevas(estado)
    obs = observar(ahora, entradas["capas"], entradas["radar"], entradas["sup"], entradas["rayos"])
    agregar_obs(estado, obs, ahora)
    registrar(estado, dichos(ahora, entradas["final"], entradas["pred"], entradas["form"], entradas["alarma"],
                             entradas.get("calor")),
              ahora, obs.get("radar_utc") or (entradas["capas"].get("observado_radar") or {}).get("radar_utc"))
    hechos = resolver(estado, ahora)
    omis = omisiones(estado, ahora)
    acumular(estado, hechos, omis, ahora)
    estado["actualizado_utc"] = iso(ahora)
    return estado, resumen(estado, ahora), hechos, omis


def main() -> int:
    try:
        ahora = datetime.now(timezone.utc)
        entradas = {"capas": leer(CAPAS), "radar": leer(RADAR_NOWCAST), "sup": leer(SUPERFICIE),
                    "rayos": leer(RAYOS), "final": leer(FINAL), "pred": leer(PREDICCION),
                    "form": leer(FORMACION), "alarma": leer(ALARMA), "calor": leer(CALOR)}
        estado, res, hechos, omis = ciclo(ahora, entradas, leer(ESTADO))
        guardar_casos(hechos, omis)
        guardar_json(ESTADO, estado)
        guardar_json(RESUMEN, res)
        medidas = {h: v["estado"] for h, v in res["herramientas"].items() if v["casos"]}
        print(f"Verificador: {len(estado.get('abiertos') or {})} avisos abiertos, "
              f"{len(estado.get('cerrados') or [])} esperando su plazo, {len(hechos)} resueltos, "
              f"{len(omis)} llegadas o severas revisadas. {medidas or 'Todavía sin casos.'}")
    except Exception as exc:  # nunca corta el ciclo
        print(f"AVISO: verificador no disponible: {type(exc).__name__}: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
