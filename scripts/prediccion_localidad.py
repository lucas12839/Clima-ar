#!/usr/bin/env python3
"""Bloque 9 (30/11/2026): predicción siempre a la vista, "¿se acerca algo?".

Antes la página solo decía algo cuando una tormenta iba hacia una localidad;
si no se acercaba nada no decía nada y no se sabía si ClimaAR estaba mirando.
Este programa deja, para cada localidad, una frase que siempre está:

  - "Nada se acerca en las próximas 2 horas"
  - "Lluvia acercándose desde el oeste, llegaría en ~50 min"
  - "Tormenta llega en ~40 min, desde el oeste"           (solo confirmada)
  - "Posible tormenta acercándose desde el oeste, sin confirmar"

Cómo se calcula: desde cada localidad se camina hacia atrás con el
movimiento del radar (el mismo del nowcast en capas) cada 5 min hasta 2 h.
El primer lugar de ese camino con eco de lluvia (>= 15,6 dBZ) o de tormenta
(>= 26,2 dBZ, escala corregida el 01/12/2026) es lo que llega, y el tiempo del camino es la hora de llegada
(descontando el atraso del radar).

"Tormenta llega en ~X min" sale solo con la llegada confirmada, con la misma
regla de dos fuentes de las advertencias: radar al día (<= 30 min) y una
segunda fuente sobre la tormenta (rayos a <= 15 km, tope de nube de -35 °C o
más frío, o la alarma de estaciones aguas arriba SOLO si el verificador único ya
la midió con 30 casos y más de 6 de cada 10 aciertos: hoy acierta 1 de cada 4 y
no confirma nada). Y solo con anticipación: si llega en menos de
ANTICIPACION_MIN, el aviso llegó tarde y se cuenta como fallo.

El acierto que muestra la página sale del verificador único
(scripts/verificador.py); el conteo propio de este programa solo ajusta la hora
(corrimiento y margen) y recién con 30 casos.

Se corrige sola: cada predicción se guarda y, cuando pasan las 2 h, se compara
con las imágenes de radar que llegaron. Con ese error se ajustan solos el
corrimiento y el margen de la hora de llegada y la confianza de cada tipo.
Las reglas de confirmación no se tocan nunca.

Escribe solo data/ia/prediccion_localidad.json. Nunca corta el ciclo.
"""
from __future__ import annotations

import json
import math
import os
import statistics
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import corrector_tiempo_real as ct  # noqa: E402
import localidades_radar as lr  # noqa: E402
import nowcast_capas as capas  # noqa: E402
import nowcast_capas_nucleo as nc  # noqa: E402
import nowcast_flujo_optico as nf  # noqa: E402

# Al cambiar de versión se reinicia lo acumulado (las reglas cambiaron).
VERSION = "prediccion-vista-1.0"
SALIDA = ROOT / "data" / "ia" / "prediccion_localidad.json"
GOES = ROOT / "data" / "goes19" / "goes19_state.json"
ALARMA = ROOT / "data" / "ia" / "estaciones" / "alarma_llegada.json"
VERIFICADOR = ROOT / "data" / "ia" / "verificador" / "resumen.json"

HORIZONTE_MIN = 120
PASO_MIN = 5
MARGEN_ZONA_KM = 5.0          # además del radio de la localidad
UMBRAL_LLUVIA = nf.UMBRAL_ECO_DBZ          # 15,6 dBZ (20 en la escala vieja)
UMBRAL_TORMENTA = nf.UMBRAL_TORMENTA_DBZ   # 26,2 dBZ (35 en la escala vieja)
ECOS_MIN_PIXELES = 30         # menos que esto: no hay nada que pueda llegar
EDAD_CONFIRMAR_MAX_MIN = 30.0  # "radar al día" para confirmar una tormenta
EDAD_PREDECIR_MAX_MIN = 60.0   # más viejo: no se predice nada
# Anticipación mínima. Valor inicial: se revisa con lo acumulado
# ("anticipacion" en el resumen) y con herramientas/verificar_prediccion_vista.py.
ANTICIPACION_MIN = 10.0
# Segunda fuente (la misma idea de las advertencias del PR #122).
RAYOS_KM = 15.0
TOPE_FRIO_C = -35.0
SATELITE_RADIO_KM = 10.0
ALARMA_EDAD_MAX_MIN = 15.0
# Corrección sola de la hora de llegada.
MARGEN_MIN_MIN = 10
MARGEN_MAX_MIN = 30
CORRIMIENTO_MAX_MIN = 15
# Auditoría de la regla (01/12/2026): la misma regla que todo ClimaAR, 30 casos.
CASOS_MIN_AJUSTE = 30
CASOS_MIN_CONFIANZA = 30
ERRORES_MAX = 40
IMAGENES_MIN_VERIF = 8        # de las ~10-12 imágenes de 2 h
PENDIENTES_MAX = 400
OBSERVADO_HORAS = 3
TIPOS = ("tormenta", "lluvia", "tormenta_sin_confirmar", "nada")

DIRECCIONES = ("el norte", "el noreste", "el este", "el sureste", "el sur", "el suroeste", "el oeste",
               "el noroeste")


# ------------------------------------------------------------
# utilidades
# ------------------------------------------------------------

def parse_utc(texto: Any) -> datetime | None:
    if not texto:
        return None
    t = str(texto).strip()
    try:
        if t.isdigit() and len(t) == 14:
            return datetime.strptime(t, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
        d = datetime.fromisoformat(t.replace("Z", "+00:00"))
        return d if d.tzinfo else d.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def iso(v: datetime | None) -> str | None:
    return v.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") if v else None


def leer(path: Path) -> dict:
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def direccion_desde(dx_px: float, dy_px: float) -> str | None:
    """Punto cardinal DESDE donde viene (la y de la imagen crece hacia el sur)."""
    if math.hypot(dx_px, dy_px) < 1e-6:
        return None
    rumbo = (math.degrees(math.atan2(dx_px, -dy_px)) + 360.0) % 360.0
    return DIRECCIONES[int(((rumbo + 22.5) % 360.0) // 45.0)]


def pico_en_disco(campo: np.ndarray, x: float, y: float, r_px: float) -> float:
    h, w = campo.shape
    x0, x1 = max(0, int(x - r_px)), min(w, int(x + r_px) + 1)
    y0, y1 = max(0, int(y - r_px)), min(h, int(y + r_px) + 1)
    if x0 >= x1 or y0 >= y1:
        return 0.0
    yy, xx = np.mgrid[y0:y1, x0:x1]
    dentro = (xx - x) ** 2 + (yy - y) ** 2 <= r_px ** 2
    sub = campo[y0:y1, x0:x1][dentro]
    sub = sub[np.isfinite(sub)]
    return float(sub.max()) if sub.size else 0.0


# ------------------------------------------------------------
# camino hacia atrás y llegada
# ------------------------------------------------------------

def trazar(campo: np.ndarray, u: np.ndarray | None, v: np.ndarray | None, x: float, y: float,
           r_px: float, horizonte: int = HORIZONTE_MIN, paso: int = PASO_MIN) -> list[dict[str, float]]:
    """Desde la localidad hacia atrás con el movimiento (px/min): en cada paso t,
    el lugar donde está HOY (hora del radar) lo que llega en t minutos y el eco
    más fuerte en un disco de radio r_px alrededor."""
    h, w = campo.shape
    puntos = []
    px, py = float(x), float(y)
    for t in range(0, horizonte + 1, paso):
        if not (0 <= px < w and 0 <= py < h):
            break
        puntos.append({"t": float(t), "x": px, "y": py, "pico": pico_en_disco(campo, px, py, r_px)})
        if u is None or v is None:
            break
        ix, iy = min(w - 1, max(0, int(round(px)))), min(h - 1, max(0, int(round(py))))
        px -= float(u[iy, ix]) * paso
        py -= float(v[iy, ix]) * paso
    return puntos


def primera(puntos: list[dict[str, float]], umbral: float) -> dict[str, float] | None:
    for p in puntos:
        if p["pico"] >= umbral:
            return p
    return None


def posicion_ahora(puntos: list[dict[str, float]], t_llegada: float, edad: float) -> tuple[float, float]:
    """Dónde está ahora (no a la hora del radar) lo que llega en t_llegada."""
    objetivo = max(0.0, t_llegada - edad)
    mejor = min(puntos, key=lambda p: abs(p["t"] - objetivo))
    return mejor["x"], mejor["y"]


def segunda_fuente(x: float, y: float, km_px: float, rayos_px: list[tuple[float, float]],
                   satelite: np.ndarray | None, alarma_activa: bool) -> list[str]:
    fuentes = []
    r2 = (RAYOS_KM / km_px) ** 2
    if any((rx - x) ** 2 + (ry - y) ** 2 <= r2 for rx, ry in rayos_px):
        fuentes.append("rayos")
    if satelite is not None:
        temp = -pico_en_disco(-np.asarray(satelite, dtype=float), x, y, SATELITE_RADIO_KM / km_px)
        if np.isfinite(temp) and temp <= TOPE_FRIO_C and temp != 0.0:
            fuentes.append("satélite")
    if alarma_activa:
        fuentes.append("estaciones")
    return fuentes


def _redondo(minutos: float) -> int:
    return int(max(5, 5 * round(minutos / 5.0)))


def predecir(nombre: str, puntos: list[dict[str, float]], edad: float, km_px: float,
             rayos_px: list[tuple[float, float]], satelite: np.ndarray | None, alarma_activa: bool,
             ajuste: dict[str, dict[str, Any]], hay_movimiento: bool, ahora: datetime,
             radar_dt: datetime) -> dict[str, Any]:
    """La frase de una localidad y lo que se guarda para verificarla."""
    base = {"radar_utc": iso(radar_dt), "edad_radar_min": round(edad, 1)}
    if edad > EDAD_PREDECIR_MAX_MIN:
        return {**base, "estado": "sin_radar", "texto": "Sin imagen de radar reciente: no se puede asegurar qué se acerca"}
    if not puntos:
        return {**base, "estado": "nada", "texto": "Nada se acerca en las próximas 2 horas"}
    llegada_t = primera(puntos, UMBRAL_TORMENTA)
    llegada_l = primera(puntos, UMBRAL_LLUVIA)
    x0, y0 = puntos[0]["x"], puntos[0]["y"]

    def encima(p):
        return p is not None and p["t"] - edad <= 0

    # 01/12/2026: con el radar atrasado, "en este momento" es una cuenta (dónde
    # estaría ahora lo que se vio hace N min), no algo visto: se dice así.
    def ahora_txt(que: str) -> str:
        if edad <= EDAD_CONFIRMAR_MAX_MIN:
            return f"{que} sobre {nombre} en este momento"
        return f"{que} sobre {nombre} según el radar de hace {int(round(edad))} min"

    if encima(llegada_t):
        return {**base, "estado": "encima_tormenta", "texto": ahora_txt("Tormenta")}
    if encima(llegada_l) and llegada_t is None:
        return {**base, "estado": "encima_lluvia", "texto": ahora_txt("Lluvia")}
    if not hay_movimiento and llegada_l is None:
        # Sin movimiento medido solo se mira la localidad: si hay ecos lejos no se sabe hacia dónde van.
        return {**base, "estado": "sin_movimiento",
                "texto": "Hay lluvia en la región, pero todavía no se pudo medir hacia dónde va"}

    def armar(tipo: str, p: dict[str, float]) -> dict[str, Any]:
        desde = direccion_desde(p["x"] - x0, p["y"] - y0)
        aj = ajuste.get(tipo) or {}
        minutos = p["t"] - edad + float(aj.get("corrimiento_min") or 0.0)
        # Sin 30 casos el margen no está medido: no se muestra (auditoría 01/12/2026).
        margen = int(aj["margen_min"]) if aj.get("margen_min") is not None else None
        return {**base, "tipo": tipo, "desde": desde,
                "minutos": round(max(0.0, minutos), 1),
                "llegada_utc": iso(radar_dt + timedelta(minutes=p["t"] + float(aj.get("corrimiento_min") or 0.0))),
                "llegada_radar_utc": iso(radar_dt + timedelta(minutes=p["t"])),
                "margen_min": margen, "confianza_pct": aj.get("confianza_pct"),
                "dbz": round(p["pico"], 1)}

    if llegada_t is not None:
        r = armar("tormenta", llegada_t)
        xa, ya = posicion_ahora(puntos, llegada_t["t"], edad)
        fuentes = segunda_fuente(xa, ya, km_px, rayos_px, satelite, alarma_activa)
        r["fuentes"] = ["radar"] + fuentes
        desde = f" desde {r['desde']}" if r["desde"] else ""
        if edad <= EDAD_CONFIRMAR_MAX_MIN and fuentes:
            r["confirmada"] = True
            if r["minutos"] < ANTICIPACION_MIN:
                r.update(estado="tormenta_llegando", texto=f"Tormenta llegando a {nombre}{desde}")
            else:
                r.update(estado="tormenta",
                         texto=f"Tormenta llega en ~{_redondo(r['minutos'])} min{(',' + desde) if desde else ''}")
            return r
        r.update(estado="tormenta_sin_confirmar", confirmada=False,
                 texto=f"Posible tormenta acercándose{desde}, sin confirmar")
        return r
    if llegada_l is not None:
        r = armar("lluvia", llegada_l)
        desde = f" desde {r['desde']}" if r["desde"] else ""
        cuando = f", llegaría en ~{_redondo(r['minutos'])} min" if edad <= EDAD_CONFIRMAR_MAX_MIN else ""
        r.update(estado="lluvia", texto=f"Lluvia acercándose{desde}{cuando}")
        return r
    return {**base, "estado": "nada", "texto": "Nada se acerca en las próximas 2 horas"}


# ------------------------------------------------------------
# verificación y corrección sola
# ------------------------------------------------------------

def tipo_verificable(pred: dict[str, Any]) -> str | None:
    e = pred.get("estado")
    if e in ("tormenta", "tormenta_llegando"):
        return "tormenta"
    if e in ("lluvia", "tormenta_sin_confirmar", "nada"):
        return e
    return None   # encima, sin radar, sin movimiento: no son una predicción


def registrar(pendientes: list[dict], predicciones: dict[str, dict], emitido: datetime) -> list[dict]:
    """Una predicción por localidad y por imagen de radar (los refrescos no duplican)."""
    vistos = {(p.get("loc"), p.get("radar_utc")) for p in pendientes}
    for loc, pred in predicciones.items():
        tipo = tipo_verificable(pred)
        if tipo is None or (loc, pred.get("radar_utc")) in vistos:
            continue
        pendientes.append({"loc": loc, "tipo": tipo, "estado": pred.get("estado"),
                           "radar_utc": pred.get("radar_utc"), "emitido_utc": iso(emitido),
                           "llegada_radar_utc": pred.get("llegada_radar_utc")})
    return pendientes[-PENDIENTES_MAX:]


def _vacio() -> dict[str, Any]:
    return {"aciertos": 0, "falsas_alarmas": 0, "sin_aviso": 0, "tarde": 0, "errores_min": [],
            "anticipacion_min": []}


def verificar(pendientes: list[dict], observado: dict[str, dict[str, float]], acumulado: dict,
              ultima_radar: datetime) -> tuple[list[dict], dict, list[dict]]:
    """Cierra las predicciones cuyas 2 h ya pasaron. Llegó = alguna imagen de la ventana
    con eco >= umbral sobre la localidad (tormenta 35 dBZ; lluvia y "nada" 20 dBZ)."""
    quedan, hechas = [], []
    obs = sorted(((parse_utc(t), v) for t, v in observado.items()), key=lambda x: x[0] or ultima_radar)
    for p in pendientes:
        r = parse_utc(p.get("radar_utc"))
        if r is None:
            continue
        fin = r + timedelta(minutes=HORIZONTE_MIN)
        if ultima_radar < fin:
            quedan.append(p)
            continue
        ventana = [(t, v) for t, v in obs if t is not None and r < t <= fin]
        if len(ventana) < IMAGENES_MIN_VERIF:
            continue   # faltan imágenes: no se cuenta ni para bien ni para mal
        umbral = UMBRAL_TORMENTA if p["tipo"] in ("tormenta", "tormenta_sin_confirmar") else UMBRAL_LLUVIA
        llego = next((t for t, v in ventana if float(v.get(p["loc"], 0.0)) >= umbral), None)
        a = acumulado.setdefault(p["tipo"], _vacio())
        res = {"loc": p["loc"], "tipo": p["tipo"], "radar_utc": p["radar_utc"], "llego_utc": iso(llego)}
        if p["tipo"] == "nada":
            if llego is None:
                a["aciertos"] += 1
            else:
                a["sin_aviso"] += 1
        elif llego is None:
            a["falsas_alarmas"] += 1
        else:
            a["aciertos"] += 1
            esperado = parse_utc(p.get("llegada_radar_utc"))
            if esperado is not None:
                err = round((llego - esperado).total_seconds() / 60.0, 1)
                a["errores_min"] = (a["errores_min"] + [err])[-ERRORES_MAX:]
                res["error_min"] = err
            emitido = parse_utc(p.get("emitido_utc"))
            if emitido is not None:
                ant = round((llego - emitido).total_seconds() / 60.0, 1)
                a["anticipacion_min"] = (a["anticipacion_min"] + [ant])[-ERRORES_MAX:]
                if p["tipo"] == "tormenta" and ant < ANTICIPACION_MIN:
                    a["tarde"] += 1
        hechas.append(res)
    return quedan, acumulado, hechas


def ajustar(acumulado: dict) -> dict[str, dict[str, Any]]:
    """Corrimiento (mediana del error) y margen (80 % de los errores) de la hora de
    llegada, y confianza (aciertos / avisos). Solo con casos suficientes."""
    salida = {}
    for tipo in ("tormenta", "lluvia", "tormenta_sin_confirmar"):
        a = acumulado.get(tipo) or _vacio()
        errs = list(a.get("errores_min") or [])
        aj: dict[str, Any] = {"casos_hora": len(errs), "corrimiento_min": 0.0, "margen_min": None,
                              "confianza_pct": None}
        if len(errs) >= CASOS_MIN_AJUSTE:
            corr = float(statistics.median(errs))
            corr = max(-CORRIMIENTO_MAX_MIN, min(CORRIMIENTO_MAX_MIN, corr))
            resto = sorted(abs(e - corr) for e in errs)
            p80 = resto[min(len(resto) - 1, int(math.ceil(0.8 * len(resto))) - 1)]
            aj["corrimiento_min"] = round(corr, 1)
            aj["margen_min"] = int(max(MARGEN_MIN_MIN, min(MARGEN_MAX_MIN, 5 * math.ceil(p80 / 5.0))))
        avisos = a["aciertos"] + a["falsas_alarmas"]
        if avisos >= CASOS_MIN_CONFIANZA:
            # La que llegó antes de ANTICIPACION_MIN es un aviso tarde: se cuenta como fallo
            # (como dice la regla escrita arriba). Antes sumaba como acierto: 70 % en vez de 41 %.
            aj["confianza_pct"] = round(100.0 * (a["aciertos"] - a.get("tarde", 0)) / avisos)
        salida[tipo] = aj
    return salida


def resumen(acumulado: dict) -> dict[str, Any]:
    salida = {}
    for tipo in TIPOS:
        a = acumulado.get(tipo) or _vacio()
        avisos = a["aciertos"] + a["falsas_alarmas"]
        ant = a.get("anticipacion_min") or []
        errs = a.get("errores_min") or []
        salida[tipo] = {
            "aciertos": a["aciertos"], "a_tiempo": a["aciertos"] - a.get("tarde", 0),
            "falsas_alarmas": a["falsas_alarmas"],
            "sin_aviso": a["sin_aviso"], "tarde": a["tarde"],
            "falsas_alarmas_pct": round(100.0 * a["falsas_alarmas"] / avisos, 1) if avisos else None,
            "error_mediano_min": round(statistics.median(errs), 1) if errs else None,
            "anticipacion_mediana_min": round(statistics.median(ant), 1) if ant else None,
        }
    return salida


# ------------------------------------------------------------
# lo observado (para verificar)
# ------------------------------------------------------------

def observar(observado: dict, radar_dt: datetime, campo_actual: np.ndarray,
             zonas: dict[str, tuple[float, float, float]]) -> dict:
    """Pico sobre cada localidad en cada imagen de radar. La actual va limpia con el
    satélite; las del histórico que faltan (ciclos salteados), solo sin ecos fijos."""
    obs = dict(observado)
    obs[iso(radar_dt)] = {k: round(pico_en_disco(campo_actual, x, y, r), 1) for k, (x, y, r) in zonas.items()}
    limite = radar_dt - timedelta(hours=OBSERVADO_HORAS)
    for p in sorted(nf.HISTORICO.glob("20*.png")):
        t = nf.timestamp_de_nombre(p)
        if t is None or t <= limite or t >= radar_dt or iso(t) in obs:
            continue
        d = nf.cargar_dbz(p)
        if d is None or d.shape != campo_actual.shape:
            continue
        c = nc.campo_limpio(d, nc.cargar_clutter_total(d.shape))
        obs[iso(t)] = {k: round(pico_en_disco(c, x, y, r), 1) for k, (x, y, r) in zonas.items()}
    return {t: v for t, v in obs.items() if (parse_utc(t) or limite) > limite}


# ------------------------------------------------------------
# ciclo
# ------------------------------------------------------------

def alarmas_activas(ahora: datetime) -> dict[str, bool]:
    a = leer(ALARMA)
    gen = parse_utc(a.get("generado_utc"))
    if gen is None or (ahora - gen).total_seconds() / 60.0 > ALARMA_EDAD_MAX_MIN:
        return {}
    # Plan 2, bloque 12: "ya llega" por estaciones confirma la frase solo cuando el verificador
    # único midió que acierta (más de 6 de cada 10 con 30 casos o más). Hasta ahí es un
    # pronóstico sin medir (25 % con 24 casos en noviembre). "llegó" es una medición: cuenta.
    ya_llega_medido = ((leer(VERIFICADOR).get("herramientas") or {}).get("ya_llega") or {}).get("estado") == "medido"
    return {k: (v or {}).get("estado") == "llego" or ((v or {}).get("estado") == "ya_llega" and ya_llega_medido)
            for k, v in (a.get("localidades") or {}).items()}


def calcular(ahora: datetime | None = None) -> dict[str, Any]:
    ahora = ahora or datetime.now(timezone.utc)
    previo = leer(SALIDA)
    mismo = previo.get("version") == VERSION
    estado = {"pendientes": (previo.get("pendientes") or []) if mismo else [],
              "acumulado": (previo.get("acumulado") or {}) if mismo else {},
              "acumulado_desde_utc": previo.get("acumulado_desde_utc") if mismo else iso(ahora),
              "observado": previo.get("observado") or {}}
    base = {"version": VERSION, "generado_utc": iso(ahora), "horizonte_min": HORIZONTE_MIN,
            "reglas": {"confirmar_edad_radar_max_min": EDAD_CONFIRMAR_MAX_MIN, "rayos_km": RAYOS_KM,
                       "tope_frio_c": TOPE_FRIO_C, "anticipacion_min": ANTICIPACION_MIN,
                       "umbral_lluvia_dbz": UMBRAL_LLUVIA, "umbral_tormenta_dbz": UMBRAL_TORMENTA}}
    radar_ts = nf.TIMESTAMP_FILE.read_text(encoding="utf-8").strip() if nf.TIMESTAMP_FILE.exists() else None
    radar_dt = parse_utc(radar_ts)
    actual = nf.cargar_dbz(nf.ACTUAL) if (radar_dt and nf.ACTUAL.exists()) else None
    lista = lr.cargar_localidades()
    if actual is None:
        return {**base, "disponible": False, "motivo": "SIN_RADAR_ACTUAL",
                "localidades": {l["id"]: {"estado": "sin_radar",
                                          "texto": "Sin imagen de radar: no se puede asegurar qué se acerca"}
                                for l in lista},
                "ajuste": ajustar(estado["acumulado"]), "resumen": resumen(estado["acumulado"]), **estado}
    edad = max(0.0, (ahora - radar_dt).total_seconds() / 60.0)
    shape = actual.shape
    h, w = shape
    km_px = nf.km_por_pixel(w)
    cfg = {**capas.CONFIG_DEFECTO, **capas.leer_json(capas.CONFIG)}
    clutter = nc.cargar_clutter_total(shape)
    goes = leer(GOES)
    datos = capas.datos_corrector(goes, ahora, shape)
    campo = nc.campo_limpio(actual, clutter)
    if datos.get("satelite") is not None:
        campo = ct.quitar_ecos_sin_nube(campo, datos["satelite"])

    zonas = {}
    for loc in lista:
        x, y = nf.latlon_to_pixel(loc["lat"], loc["lon"], w, h)
        zonas[loc["id"]] = (x, y, float(loc.get("radio_km", 4.0)) / km_px)

    # Verificación con lo que ya llegó (antes de predecir de nuevo).
    try:
        estado["observado"] = observar(estado["observado"], radar_dt, campo, zonas)
        estado["pendientes"], estado["acumulado"], hechas = verificar(
            estado["pendientes"], estado["observado"], estado["acumulado"], radar_dt)
    except Exception as exc:
        hechas = []
        estado["error_verificacion"] = f"{type(exc).__name__}: {str(exc)[:120]}"
    ajuste = ajustar(estado["acumulado"])

    hay_ecos = int((campo >= UMBRAL_LLUVIA).sum()) >= ECOS_MIN_PIXELES
    flujo = capas.movimiento(radar_dt, campo, actual, clutter, cfg) if hay_ecos else None
    u, v = (flujo["u"], flujo["v"]) if flujo else (None, None)
    rayos_px = [nf.latlon_to_pixel(la, lo, w, h) for la, lo in zip(datos.get("rayos_lat") or [],
                                                                     datos.get("rayos_lon") or [])]
    alarmas = alarmas_activas(ahora)
    predicciones = {}
    for loc in lista:
        x, y, r = zonas[loc["id"]]
        if hay_ecos:
            puntos = trazar(campo, u, v, x, y, r + MARGEN_ZONA_KM / km_px)
        else:
            puntos = []
        predicciones[loc["id"]] = predecir(
            loc["nombre"], puntos, edad, km_px, rayos_px, datos.get("satelite"),
            alarmas.get(loc["id"], False), ajuste, flujo is not None or not hay_ecos, ahora, radar_dt)
    estado["pendientes"] = registrar(estado["pendientes"], predicciones, ahora)
    return {
        **base, "disponible": True, "motivo": None, "radar_timestamp": radar_ts,
        "edad_radar_min": round(edad, 1),
        "movimiento": None if flujo is None else {k: flujo[k] for k in ("velocidad_kmh", "direccion_hacia_grados")},
        "fuentes": {"rayos": len(rayos_px), "satelite": datos.get("satelite") is not None,
                    "estaciones_con_alarma": sorted(k for k, a in alarmas.items() if a)},
        "localidades": predicciones,
        "ajuste": ajuste,
        "resumen": resumen(estado["acumulado"]),
        "ultimas_verificadas": hechas[-20:],
        **estado,
    }


def main() -> int:
    try:
        salida = calcular()
    except Exception as exc:   # nunca corta el ciclo
        previo = leer(SALIDA)
        salida = {"version": VERSION, "disponible": False, "generado_utc": iso(datetime.now(timezone.utc)),
                  "motivo": f"{type(exc).__name__}: {exc}"[:200], "localidades": {},
                  "pendientes": previo.get("pendientes") or [], "acumulado": previo.get("acumulado") or {},
                  "acumulado_desde_utc": previo.get("acumulado_desde_utc"),
                  "observado": previo.get("observado") or {}, "ajuste": previo.get("ajuste") or {},
                  "resumen": previo.get("resumen") or {}}
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    tmp = SALIDA.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(salida, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, SALIDA)
    locs = salida.get("localidades") or {}
    print(f"Predicción a la vista: disponible={salida.get('disponible')} " +
          " | ".join(f"{k}: {v.get('texto')}" for k, v in locs.items()) + f" {salida.get('motivo') or ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
