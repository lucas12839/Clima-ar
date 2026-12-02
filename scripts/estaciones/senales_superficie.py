#!/usr/bin/env python3
"""Señales de superficie de las estaciones (física, sin entrenamiento).

Lee las observaciones frescas de BCP y SMN (las que ya publican los
colectores), guarda un historial de 6 h por estación y calcula:

- lluvia medida en 1 h y 3 h (diferencias del acumulado diario de BCP),
- viento y ráfaga máximos,
- salto de presión y caída de temperatura en 30 min: la firma del frente de
  ráfagas de una tormenta (aire frío que baja y se expande),

para la zona de Bahía Blanca (estaciones a <=20 km) y para la región.

Salida: data/ia/estaciones/senales_superficie.json
"""
from __future__ import annotations

import json
import math
import os
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

try:
    from . import frescura
    from . import validacion_estaciones as val
except ImportError:  # ejecutado como script
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import frescura
    import validacion_estaciones as val

BASE = Path(__file__).resolve().parents[2]
EST = BASE / "data/ia/estaciones"
BCP = EST / "observaciones/bcp_actual.json"
SMN = EST / "observaciones/smn_synop_actual.json"
CWOP = EST / "observaciones/cwop_actual.json"
CWOP_CONFIG = BASE / "config/estaciones_cwop.json"
CATALOGO = EST / "catalogo_estaciones.json"
HISTORIAL = EST / "historial_superficie.json"
SALIDA = EST / "senales_superficie.json"

BAHIA_LAT, BAHIA_LON = -38.7196, -62.2724
# 20 km (antes 25): la estación nueva de Punta Alta (21/11/2026) está a 24,8 km y
# su lluvia no tiene que mezclarse con la de Bahía (13/11: 70 mm en Punta Alta, poco
# en Bahía). Las estaciones de Bahía de siempre están a menos de 15 km.
RADIO_BAHIA_KM = 20.0
HISTORIAL_HORAS = 6
VENTANA_SALTO_MIN = 30.0
SALTO_PRESION_HPA = 2.0
CAIDA_TEMPERATURA_C = 4.0


def parse_utc(texto: Any) -> datetime | None:
    if not texto:
        return None
    try:
        dt = datetime.fromisoformat(str(texto).replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def numero(valor: Any) -> float | None:
    try:
        v = float(valor)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def distancia_km(lat1, lon1, lat2, lon2) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def leer(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def escribir(path: Path, datos) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(datos, handle, ensure_ascii=False, indent=1)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def coordenadas() -> dict[str, tuple[float, float]]:
    cat = leer(CATALOGO)
    salida = {}
    for s in cat.get("stations", []):
        lat = numero(s.get("lat", s.get("latitude")))
        lon = numero(s.get("lon", s.get("longitude")))
        if s.get("name") and lat is not None and lon is not None:
            salida[s["name"]] = (lat, lon)
    for e in leer(CWOP_CONFIG).get("estaciones", []):
        if e.get("nombre") and e.get("lat") is not None:
            salida[e["nombre"]] = (float(e["lat"]), float(e["lon"]))
    return salida


_RUMBOS = {
    "norte": 0, "nornoreste": 22.5, "nornordeste": 22.5, "noreste": 45, "nordeste": 45,
    "estenoreste": 67.5, "estenordeste": 67.5, "este": 90, "estesudeste": 112.5, "sudeste": 135,
    "sudsudeste": 157.5, "sur": 180, "sudsudoeste": 202.5, "sudoeste": 225, "oestesudoeste": 247.5,
    "oeste": 270, "oestenoroeste": 292.5, "noroeste": 315, "nornoroeste": 337.5,
}


def rumbo_grados(valor: Any) -> float | None:
    """Dirección del viento en grados (la BCP la da en palabras)."""
    n = numero(valor)
    if n is not None:
        return n
    return _RUMBOS.get(str(valor or "").strip().lower().replace(" ", "")) if valor else None


def _smn_valor(variables: dict, nombre: str) -> float | None:
    lista = variables.get(nombre) or []
    return numero(lista[0].get("value")) if lista and isinstance(lista[0], dict) else None


def humedad_desde_rocio(temp: float | None, rocio: float | None) -> float | None:
    """Humedad relativa (%) con la fórmula de Magnus (error < 0,5 % entre -40 y 50 °C)."""
    if temp is None or rocio is None or rocio > temp + 0.5:
        return None
    a, b = 17.625, 243.04
    hr = 100.0 * math.exp(a * rocio / (b + rocio) - a * temp / (b + temp))
    return round(min(100.0, hr), 1)


def observaciones_frescas(ahora: datetime | None = None) -> list[dict[str, Any]]:
    """Normaliza BCP, SMN y CWOP a {nombre, red, utc, temp, lluvia_dia, viento, rafaga, presion}.

    La edad se calcula AHORA con la hora de la medición y el límite de su red
    (frescura.py): la marca "valida" del colector puede ser de horas atrás
    (la escucha CWOP no corre en cada ciclo)."""
    ahora = ahora or datetime.now(timezone.utc)
    obs = []
    for s in leer(BCP).get("stations", []):
        if s.get("estado") != "valida":
            continue
        v = s.get("variables") or {}
        obs.append({
            "nombre": s.get("nombre"), "red": "bcp", "utc": s.get("observation_time"),
            "temp": numero(v.get("temperatura_c")),
            "lluvia_dia": numero(v.get("precipitacion_dia_mm")),
            "viento": numero(v.get("viento_kmh")),
            "rafaga": numero(v.get("rafaga_15min_kmh")),
            "presion": numero(v.get("presion_hpa")),
            "humedad": numero(v.get("humedad_relativa_pct")),
            "dir": rumbo_grados(v.get("direccion_viento")),
        })
    for s in leer(SMN).get("stations", []):
        if s.get("estado") != "valida":
            continue
        v = s.get("variables") or {}
        viento = _smn_valor(v, "wind_speed")
        rafaga = _smn_valor(v, "maximum_wind_gust_speed") or _smn_valor(v, "wind_gust")
        temp = _smn_valor(v, "air_temperature")
        humedad = _smn_valor(v, "relative_humidity")
        if humedad is None:
            # 01/12/2026: el parte del SMN trae el punto de rocío, no la humedad.
            humedad = humedad_desde_rocio(temp, _smn_valor(v, "dewpoint_temperature"))
        direccion = _smn_valor(v, "wind_from_direction")
        if direccion is None:
            direccion = _smn_valor(v, "wind_direction")  # nombre que usa el SMN
        obs.append({
            "nombre": s.get("nombre"), "red": "smn", "utc": s.get("observation_time"),
            "temp": temp,
            "lluvia_dia": None,
            "viento": viento * 3.6 if viento is not None else None,
            "rafaga": rafaga * 3.6 if rafaga is not None else None,
            "presion": _smn_valor(v, "non_coordinate_pressure"),
            "humedad": humedad,
            "dir": direccion,
        })
    # Red CWOP (estaciones ciudadanas validadas, config/estaciones_cwop.json).
    for s in leer(CWOP).get("stations", []):
        if s.get("estado") != "valida":
            continue
        v = s.get("variables") or {}
        obs.append({
            "nombre": s.get("nombre"), "red": "cwop", "utc": s.get("observation_time"),
            "temp": numero(v.get("temperatura_c")),
            "lluvia_dia": numero(v.get("precipitacion_dia_mm")),
            "viento": numero(v.get("viento_kmh")),
            "rafaga": numero(v.get("rafaga_15min_kmh")),
            "presion": numero(v.get("presion_hpa")),
            "humedad": numero(v.get("humedad_relativa_pct")),
            "dir": numero(v.get("direccion_viento_grados")),
            "lluvia_1h_directa": numero(v.get("lluvia_1h_mm")),
        })
    return [o for o in obs if o["nombre"] and parse_utc(o["utc"])
            and frescura.es_fresca(o["utc"], o["red"], ahora)]


def actualizar_historial(obs: list[dict], ahora: datetime, path: Path = HISTORIAL) -> dict[str, list[dict]]:
    historial = leer(path) if path.exists() else {}
    if not isinstance(historial, dict):
        historial = {}
    for o in obs:
        serie = historial.setdefault(o["nombre"], [])
        if not any(r.get("utc") == o["utc"] for r in serie):
            serie.append({k: o[k] for k in ("utc", "temp", "lluvia_dia", "viento", "rafaga", "presion")})
    limite = ahora - timedelta(hours=HISTORIAL_HORAS)
    for nombre in list(historial):
        serie = [r for r in historial[nombre] if (parse_utc(r.get("utc")) or limite) > limite]
        serie.sort(key=lambda r: r["utc"])
        if serie:
            historial[nombre] = serie
        else:
            del historial[nombre]
    escribir(path, historial)
    return historial


def lluvia_en(serie: list[dict], ahora: datetime, horas: float) -> float | None:
    """Lluvia medida en la ventana a partir del acumulado diario (se reinicia a medianoche local)."""
    puntos = [(parse_utc(r["utc"]), r.get("lluvia_dia")) for r in serie if r.get("lluvia_dia") is not None]
    puntos = [(t, v) for t, v in puntos if t is not None and t >= ahora - timedelta(hours=horas)]
    if len(puntos) < 2:
        return None
    total = 0.0
    ref_t, ref_v = puntos[0]
    local = timezone(timedelta(hours=-3))
    for t, v in puntos[1:]:
        if v >= ref_v:
            total += v - ref_v
        elif t.astimezone(local).date() != ref_t.astimezone(local).date():
            total += v  # reinicio diario (medianoche local): cuenta lo nuevo
        else:
            continue    # bajada sin cruzar la medianoche = lectura errónea (La Vitícola 21/11 02:47)
        ref_t, ref_v = t, v
    return round(max(total, 0.0), 1)


def lluvia_hoy(serie: list[dict], ahora: datetime) -> float | None:
    """Acumulado del día (desde la medianoche local) según la última lectura de hoy."""
    local = timezone(timedelta(hours=-3))
    hoy = ahora.astimezone(local).date()
    for r in reversed(serie):
        t = parse_utc(r.get("utc"))
        if t is None or r.get("lluvia_dia") is None:
            continue
        if t.astimezone(local).date() != hoy:
            return 0.0 if t >= ahora - timedelta(hours=3) else None
        return round(max(0.0, float(r["lluvia_dia"])), 1)
    return None


def cambio_en(serie: list[dict], campo: str, ahora: datetime, minutos: float) -> float | None:
    """Cambio del campo entre la observación más vieja dentro de la ventana y la última."""
    puntos = [(parse_utc(r["utc"]), r.get(campo)) for r in serie if r.get(campo) is not None]
    puntos = [(t, v) for t, v in puntos if t is not None and t >= ahora - timedelta(minutes=minutos)]
    if len(puntos) < 2:
        return None
    return round(puntos[-1][1] - puntos[0][1], 1)


def resumen_estacion(nombre: str, serie: list[dict], ahora: datetime, coords) -> dict[str, Any]:
    ultima = serie[-1]
    lat, lon = coords.get(nombre, (None, None))
    salto_p = cambio_en(serie, "presion", ahora, VENTANA_SALTO_MIN)
    cambio_t = cambio_en(serie, "temp", ahora, VENTANA_SALTO_MIN)
    return {
        "nombre": nombre,
        "utc": ultima["utc"],
        "lat": lat,
        "lon": lon,
        "distancia_bahia_km": round(distancia_km(lat, lon, BAHIA_LAT, BAHIA_LON), 1) if lat is not None else None,
        "temperatura_c": ultima.get("temp"),
        "viento_kmh": ultima.get("viento"),
        "rafaga_kmh": ultima.get("rafaga"),
        "presion_hpa": ultima.get("presion"),
        "lluvia_1h_mm": lluvia_en(serie, ahora, 1),
        "lluvia_3h_mm": lluvia_en(serie, ahora, 3),
        # 30/11/2026: lo que marca el pluviómetro desde la medianoche (hora local).
        "lluvia_hoy_mm": lluvia_hoy(serie, ahora),
        "salto_presion_30min_hpa": salto_p,
        "cambio_temperatura_30min_c": cambio_t,
        "frente_de_rafagas": bool(
            salto_p is not None and cambio_t is not None
            and salto_p >= SALTO_PRESION_HPA and cambio_t <= -CAIDA_TEMPERATURA_C
        ),
    }


def _es_cwop(e: dict) -> bool:
    return "(CWOP)" in str(e.get("nombre") or "").upper()


def resumir(estaciones: list[dict]) -> dict[str, Any]:
    def maximo(campo, sin_cwop=False):
        vals = [e[campo] for e in estaciones
                if e.get(campo) is not None and not (sin_cwop and _es_cwop(e))]
        return max(vals) if vals else None

    def quien(campo):
        con = [e for e in estaciones if e.get(campo) is not None and not _es_cwop(e)]
        return max(con, key=lambda e: e[campo])["nombre"] if con else None

    return {
        "estaciones": len(estaciones),
        "lluvia_1h_mm": maximo("lluvia_1h_mm"),
        "lluvia_3h_mm": maximo("lluvia_3h_mm"),
        "lluvia_hoy_mm": maximo("lluvia_hoy_mm"),
        "lluvia_hoy_estacion": (
            max((e for e in estaciones if e.get("lluvia_hoy_mm") is not None),
                key=lambda e: e["lluvia_hoy_mm"])["nombre"]
            if any(e.get("lluvia_hoy_mm") is not None for e in estaciones) else None
        ),
        # 24/11/2026: el viento de las estaciones de aficionados (CWOP) no
        # entra al índice: Bahía Noroeste midió 3 km/h con 33 en el Centro
        # (reparada). Con lo medido mandando sobre el modelo, una estación
        # reparada bajaría el nivel de viento por error.
        "viento_max_kmh": maximo("viento_kmh", sin_cwop=True),
        "rafaga_max_kmh": maximo("rafaga_kmh", sin_cwop=True),
        # Qué estación lo midió (para decirlo bien: antes decía "Bahía Blanca"
        # aunque fuera de Sierra de la Ventana).
        "viento_estacion": quien("viento_kmh"),
        "rafaga_estacion": quien("rafaga_kmh"),
        # Segunda fuente para un viento severo (01/12/2026, regla "severo solo con dos
        # fuentes"): cuántas OTRAS estaciones (no la de la ráfaga más alta) miden viento
        # fuerte (ráfaga de 70 o más, o viento medio de 45 o más).
        "otras_con_viento_fuerte": sum(
            1 for e in estaciones
            if not _es_cwop(e) and e["nombre"] != quien("rafaga_kmh")
            and ((e.get("rafaga_kmh") or 0) >= 70.0 or (e.get("viento_kmh") or 0) >= 45.0)),
        "frente_de_rafagas": any(e["frente_de_rafagas"] for e in estaciones),
        "con_frente_de_rafagas": [e["nombre"] for e in estaciones if e["frente_de_rafagas"]],
    }


CALIDAD = Path(__file__).resolve().parents[2] / "data/ia/calibracion/calidad_estaciones.json"


def calidad_estaciones() -> dict:
    try:
        return (json.loads(CALIDAD.read_text(encoding="utf-8")).get("estaciones")) or {}
    except Exception:
        return {}


RADIO_LOCALIDAD_KM = 15.0
LOCALIDADES = Path(__file__).resolve().parents[2] / "config" / "localidades.json"


# Estaciones que no representan a ninguna localidad (25/11/2026): Sierras
# Grandes está arriba de las sierras, donde el viento es mucho más fuerte y
# hace más frío. Midió ráfagas de 52 km/h (Villa Ventana 40) y Sierra de la
# Ventana quedó en nivel 2 de viento. Sigue en el resumen regional.
NO_REPRESENTAN_LOCALIDADES = {"SIERRAS GRANDES"}


CAMPOS_LLUVIA = ("lluvia_1h_mm", "lluvia_3h_mm", "lluvia_hoy_mm")


def pluviometros_propios(loc: dict) -> set[str]:
    """Pluviómetros que están DENTRO de la localidad (config/localidades.json,
    "estaciones_lluvia"). Regla de Lucas (01/12/2026): la lluvia de una localidad
    se mide adentro; la periferia no la representa. Sin lista, ninguno."""
    return {str(n) for n in (loc.get("estaciones_lluvia") or [])}


def solo_lluvia_propia(estaciones: list[dict], propios: set[str]) -> list[dict]:
    """Las mismas estaciones (el viento y la temperatura siguen), pero la lluvia
    solo de los pluviómetros propios."""
    return [e if e.get("nombre") in propios else dict(e, **{c: None for c in CAMPOS_LLUVIA})
            for e in estaciones]


CAMPOS_VIENTO = ("viento_kmh", "rafaga_kmh")


def anemometros_propios(loc: dict) -> set[str] | None:
    """Estaciones de viento DENTRO de la localidad ("estaciones_viento"). Regla de
    Lucas (01/12/2026): el viento medido de ahora es el de adentro; las de afuera
    avisan que viene algo (alarma_llegada.py). None = sin estación propia: se usa
    la más cercana a 15 km o menos (no hay otra medición)."""
    lista = loc.get("estaciones_viento")
    return {str(n) for n in lista} if lista else None


def solo_viento_propio(estaciones: list[dict], propios: set[str] | None) -> list[dict]:
    """Si la estación propia no tiene viento usable (falla, anemómetro trabado o
    atrasada), se usa la más cercana como si no tuviera: mejor que nada."""
    if propios is None or not any(e.get("nombre") in propios and e.get("viento_kmh") is not None
                                  for e in estaciones):
        return estaciones
    return [e if e.get("nombre") in propios else dict(e, **{c: None for c in CAMPOS_VIENTO})
            for e in estaciones]


def solo_lo_propio(estaciones: list[dict], loc: dict) -> list[dict]:
    """Lluvia de los pluviómetros de adentro y viento de los anemómetros de adentro."""
    return solo_viento_propio(solo_lluvia_propia(estaciones, pluviometros_propios(loc)),
                              anemometros_propios(loc))


def por_localidad(estaciones: list[dict], path: Path = LOCALIDADES) -> dict[str, dict]:
    """Estaciones a <= 15 km de cada localidad (las demás no la representan).
    La lluvia, solo de los pluviómetros de adentro de la localidad."""
    estaciones = [e for e in estaciones if e["nombre"] not in NO_REPRESENTAN_LOCALIDADES]
    try:
        locs = json.loads(path.read_text(encoding="utf-8")).get("localidades") or []
    except Exception:
        return {}
    salida = {}
    for loc in locs:
        cerca = solo_lo_propio([
            e for e in estaciones
            if e.get("lat") is not None
            and distancia_km(e["lat"], e["lon"], loc["lat"], loc["lon"]) <= RADIO_LOCALIDAD_KM
        ], loc)
        if cerca:
            salida[loc["id"]] = dict(resumir(cerca), nombres=[e["nombre"] for e in cerca])
    return salida


# Anemómetro trabado (24/11/2026): Punta Alta marcó 0,0 km/h en 51 mediciones
# seguidas con 5-45 km/h en Bahía Centro. Si una estación marca 0 en todas
# sus mediciones de las últimas 4 h (al menos 12) mientras otra estación de la
# región midió 15 km/h o más en ese tiempo, su viento no se usa.
TRABADO_HORAS = 4.0
TRABADO_MIN_MEDICIONES = 12
TRABADO_OTRAS_KMH = 15.0
TRABADO_MAX_KMH = 3.0
TRABADO_FRACCION = 0.9


def vientos_trabados(historial: dict[str, list[dict]], ahora: datetime) -> list[str]:
    desde = ahora - timedelta(hours=TRABADO_HORAS)

    def ventana(serie):
        return [r.get("viento") for r in serie
                if r.get("viento") is not None and (parse_utc(r.get("utc")) or desde) >= desde]

    vientos = {n: ventana(s) for n, s in historial.items()}
    trabados = []
    for n, vals in vientos.items():
        # 01/12/2026: Punta Alta marcó 0 en 51 de 52 mediciones y un 1 suelto: con
        # "todas en 0" no se detectaba. Trabado = casi todas (>= 90 %) en 0-1 km/h
        # y ninguna de más de 3, con viento de verdad en otra estación.
        if (len(vals) < TRABADO_MIN_MEDICIONES or max(vals) > TRABADO_MAX_KMH
                or sum(v <= 1.0 for v in vals) < TRABADO_FRACCION * len(vals)):
            continue
        if any(max(o) >= TRABADO_OTRAS_KMH for m, o in vientos.items() if m != n and o):
            trabados.append(n)
    return sorted(trabados)


# ----------------------------------------------------------------------------
# Control de calidad de cada dato de cada estación (24/11/2026)
# ----------------------------------------------------------------------------
# Antes solo se controlaba la lluvia. Pasaron sin control: el anemómetro de
# Punta Alta trabado en 0, la estación Noroeste (aficionado) reparada del
# viento y ráfagas imposibles. Un dato que falla no se usa en ningún lado
# (índices, página, Facebook) y queda anotado con el motivo.
RANGOS = {
    "temperatura_c": (-25.0, 50.0),
    "viento_kmh": (0.0, 200.0),
    "rafaga_kmh": (0.0, 250.0),
    "humedad_pct": (1.0, 100.0),
    "presion_hpa": (850.0, 1080.0),
}
VECINAS_KM = 40.0
VECINAS_MIN = 2
TEMP_VECINAS_C = 7.0          # más lejos que esto de la mediana de las vecinas
TEMP_SALTO_C = 6.0            # en 20 min o menos
TEMP_TRABADA_MIN_MEDICIONES = 12
REF_RAFAGA = "BAHIA BLANCA AERO"
RAFAGA_FACTOR_MAX = 1.8
RAFAGA_REF_MIN_KMH = 20.0
RAFAGA_REF_KM = 30.0


def temperaturas_trabadas(historial: dict[str, list[dict]], ahora: datetime) -> list[str]:
    """Misma temperatura exacta durante 4 h mientras otra estación cambió 1 °C o más."""
    desde = ahora - timedelta(hours=TRABADO_HORAS)

    def ventana(serie):
        return [r.get("temp") for r in serie
                if r.get("temp") is not None and (parse_utc(r.get("utc")) or desde) >= desde]

    temps = {n: ventana(sr) for n, sr in historial.items()}
    otras_cambian = {n for n, v in temps.items() if len(v) >= 2 and max(v) - min(v) >= 1.0}
    return sorted(n for n, v in temps.items()
                  if len(v) >= TEMP_TRABADA_MIN_MEDICIONES and len(set(v)) == 1 and otras_cambian - {n})


def salto_temperatura(serie: list[dict]) -> bool:
    puntos = [(parse_utc(r.get("utc")), r.get("temp")) for r in serie if r.get("temp") is not None]
    puntos = [(t, v) for t, v in puntos if t is not None]
    if len(puntos) < 2:
        return False
    (t0, v0), (t1, v1) = puntos[-2], puntos[-1]
    return (t1 - t0) <= timedelta(minutes=20) and abs(v1 - v0) > TEMP_SALTO_C


def _mediana(vals: list[float]) -> float:
    v = sorted(vals)
    n = len(v)
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2.0


def controlar(estaciones: list[dict], historial: dict[str, list[dict]], ahora: datetime,
              guardar_validacion: bool = False) -> list[dict]:
    """Revisa cada dato; lo que falla se pone en None y se anota en e["descartes"].
    guardar_validacion: solo main() guarda el estado de la validación (un solo escritor)."""
    trab_viento = set(vientos_trabados(historial, ahora))
    trab_temp = set(temperaturas_trabadas(historial, ahora))
    anotados = []

    def descartar(e, campo, motivo, aviso=True):
        if e.get(campo) is None:
            return
        e.setdefault("descartes", {})[campo] = motivo
        if aviso:
            anotados.append({"estacion": e["nombre"], "dato": campo, "valor": e[campo], "motivo": motivo})
        e[campo] = None

    for e in estaciones:
        e.setdefault("descartes", {})
        for campo, (lo, hi) in RANGOS.items():
            v = e.get(campo)
            if v is not None and not lo <= v <= hi:
                descartar(e, campo, f"fuera de rango ({lo:g} a {hi:g})")
        if e.get("red") == "cwop":
            # Política, no falla: no se sabe cómo están instaladas (Noroeste reparada).
            for campo in ("viento_kmh", "rafaga_kmh", "direccion_grados"):
                descartar(e, campo, "estación de aficionado: el viento no se usa", aviso=False)
        if e["nombre"] in trab_viento:
            for campo in ("viento_kmh", "rafaga_kmh", "direccion_grados"):
                descartar(e, campo, "anemómetro trabado: 0 km/h durante 4 h con viento en la región",
                          aviso=campo == "viento_kmh")
        if e["nombre"] in trab_temp:
            descartar(e, "temperatura_c", "temperatura trabada: el mismo valor durante 4 h")
        if salto_temperatura(historial.get(e["nombre"]) or []):
            descartar(e, "temperatura_c", f"salto de más de {TEMP_SALTO_C:g} °C en 20 min")
        if (e.get("rafaga_kmh") is not None and e.get("viento_kmh") is not None
                and e["rafaga_kmh"] < e["viento_kmh"]):
            descartar(e, "rafaga_kmh", "ráfaga menor que el viento medio")

    # Temperatura contra las vecinas (con los datos ya limpios).
    for e in estaciones:
        if e.get("temperatura_c") is None or e.get("lat") is None:
            continue
        vecinas = [o["temperatura_c"] for o in estaciones
                   if o is not e and o.get("temperatura_c") is not None and o.get("lat") is not None
                   and not o.get("descartes", {}).get("temperatura_c")
                   and distancia_km(e["lat"], e["lon"], o["lat"], o["lon"]) <= VECINAS_KM]
        if len(vecinas) >= VECINAS_MIN and abs(e["temperatura_c"] - _mediana(vecinas)) > TEMP_VECINAS_C:
            descartar(e, "temperatura_c",
                      f"{e['temperatura_c']:.1f} °C, a más de {TEMP_VECINAS_C:g} °C de las vecinas "
                      f"({_mediana(vecinas):.1f} °C)")

    # Ráfaga contra el viento medio oficial (01/12/2026, 20:18: Centro marcó 92 km/h con
    # 42 de viento medio en el aeropuerto; lo estimado fue 65-70). Una ráfaga es como mucho
    # ~1,8 veces el viento medio en una llanura (la única ráfaga oficial del día: 52 con 29,5
    # = 1,76). Más que eso, a 30 km o menos del aeropuerto y con viento de verdad, no se usa.
    ref = next((o for o in estaciones if o["nombre"] == REF_RAFAGA and o.get("viento_kmh") is not None
                and frescura.es_fresca(o.get("utc"), o.get("red") or "smn", ahora)), None)
    # 02/12/2026 (Lucas vio 63 km/h de ráfaga con poco viento): el parte sinóptico del aeropuerto
    # de las 08 UTC dio 19 m/s (68 km/h) de viento medio y el METAR del mismo aeropuerto, a la
    # misma hora, 17 nudos (31 km/h); una hora antes el sinóptico daba 26 km/h. Con 68 de
    # referencia la ráfaga de 63 de Centro pasaba el control. Los dos partes son del mismo
    # anemómetro: si no coinciden, el sinóptico no se usa y vale el METAR (sale cada media hora
    # y se controla para la aviación). Coinciden siempre que los dos están bien: del 19/11 al
    # 02/12, 54 horas con los dos, el sinóptico dio 1,80 km/h por nudo del METAR (1,85 exacto).
    motivo = controlar_viento_oficial(ref, ahora)
    if motivo:
        anotados.append({"estacion": ref["nombre"], "dato": "viento_kmh",
                         "valor": ref["viento_sinoptico_descartado_kmh"], "motivo": motivo})
    oficial = rafaga_oficial(ahora)
    if ref is not None and oficial and ref.get("rafaga_kmh") is None:
        ref["rafaga_kmh"] = oficial["valor"]          # la ráfaga del METAR del aeropuerto
    if ref is not None and ref["viento_kmh"] >= RAFAGA_REF_MIN_KMH and ref.get("lat") is not None:
        tope = RAFAGA_FACTOR_MAX * ref["viento_kmh"]
        if oficial:
            # Con ráfaga oficial medida, también vale hasta 1,3 veces esa ráfaga (otro lugar
            # de la llanura puede tener algo más, no el doble).
            tope = max(tope, RAFAGA_SOBRE_OFICIAL_MAX * oficial["valor"])
        for e in estaciones:
            if (e is ref or e.get("rafaga_kmh") is None or e.get("lat") is None
                    or distancia_km(e["lat"], e["lon"], ref["lat"], ref["lon"]) > RAFAGA_REF_KM):
                continue
            if e["rafaga_kmh"] > tope:
                # 01/12/2026 (22:52, Lucas): no se usa para el nivel, pero la página la muestra
                # como "sin confirmar" (decía "sin medición" con 85 km/h medidos en Centro).
                e["rafaga_sin_confirmar_kmh"] = e["rafaga_kmh"]
                descartar(e, "rafaga_kmh",
                          f"ráfaga de {e['rafaga_kmh']:.0f} km/h, más de {RAFAGA_FACTOR_MAX:g} veces el viento "
                          f"medio oficial ({ref['viento_kmh']:.0f} km/h en el aeropuerto): sin confirmar")

    # Validación de cada estación contra el SMN o sus vecinas, durante horas
    # (01/12/2026, validacion_estaciones.py). Lo que no representa no se usa.
    try:
        resultado = val.validar(estaciones, historial, ahora, guardar=guardar_validacion)
    except Exception as exc:   # la validación nunca frena la cadena: queda "sin validar"
        print(f"AVISO: validación de estaciones no disponible: {exc}")
        resultado = {}
    for e in estaciones:
        r = resultado.get(e["nombre"]) or {}
        e["validacion"] = {c: (r.get(c) or {}).get("estado", "sin_validar") for c in val_campos()}
        for campo, res in r.items():
            if res.get("estado") != "no_representativa":
                continue
            motivo = "no representa el lugar: " + res.get("detalle", "")
            descartar(e, campo, motivo)
            if campo == "viento_kmh":
                for otro in ("rafaga_kmh", "direccion_grados"):
                    descartar(e, otro, motivo, aviso=False)
            if campo == "presion_hpa":
                e["salto_presion_30min_hpa"] = None
                e["frente_de_rafagas"] = False
    return anotados


SAZB = BASE / "data/sazb/status.json"
RAFAGA_SOBRE_OFICIAL_MAX = 1.3


def rafaga_oficial(ahora: datetime) -> dict | None:
    """Ráfaga del METAR del aeropuerto (SMN), si el parte es reciente (75 min)."""
    d = leer(SAZB) if SAZB.exists() else {}
    if not isinstance(d, dict) or not frescura.es_fresca(d.get("obsTime_utc"), "sazb", ahora):
        return None
    kt = numero(d.get("rafaga_kt"))
    return {"valor": round(kt * 1.852), "utc": d.get("obsTime_utc")} if kt else None


VIENTO_OFICIAL_DIF_KMH = 15.0   # diferencia que todavía es la misma medición (racha del momento)
VIENTO_OFICIAL_FACTOR = 1.5


def viento_metar(ahora: datetime) -> dict | None:
    """Viento medio del METAR del aeropuerto (km/h), si el parte es reciente."""
    d = leer(SAZB) if SAZB.exists() else {}
    if not isinstance(d, dict) or not frescura.es_fresca(d.get("obsTime_utc"), "sazb", ahora):
        return None
    kt = numero(d.get("viento_kt"))
    return {"valor": round(kt * 1.852, 1), "utc": d.get("obsTime_utc")} if kt is not None else None


def controlar_viento_oficial(ref: dict | None, ahora: datetime) -> str | None:
    """El viento medio del parte sinóptico del aeropuerto contra el METAR del mismo aeropuerto.
    Si no coinciden (más de 15 km/h y más de 1,5 veces), vale el METAR: se cambia el valor de
    la referencia y se devuelve el motivo (None si coinciden o falta alguno)."""
    metar = viento_metar(ahora)
    if ref is None or metar is None or ref.get("viento_kmh") is None:
        return None
    a, b = ref["viento_kmh"], metar["valor"]
    alto, bajo = max(a, b), min(a, b)
    if alto - bajo > VIENTO_OFICIAL_DIF_KMH and alto > VIENTO_OFICIAL_FACTOR * max(bajo, 1.0):
        ref["viento_sinoptico_descartado_kmh"] = a
        ref["viento_kmh"] = b
        ref["viento_fuente"] = "metar"
        return (f"{a:.0f} km/h en el parte sinóptico y {b:.0f} km/h en el METAR del mismo aeropuerto: "
                "no coinciden, vale el METAR")
    return None


def val_campos() -> tuple[str, ...]:
    return ("viento_kmh", "temperatura_c", "humedad_pct", "presion_hpa")


# ----------------------------------------------------------------------------
# Lo medido en cada localidad (una sola fuente para la página y Facebook)
# ----------------------------------------------------------------------------
PROPIA_KM = 8.0


def tiempo_ahora(estaciones: list[dict], path: Path = LOCALIDADES) -> dict[str, dict]:
    """Lo medido en cada localidad, ya controlado (24/11/2026).

    - Temperatura y humedad: la estación más cercana a 8 km o menos.
    - Lluvia de la última hora: la más cercana a 15 km o menos.
    - Viento y ráfaga: los mismos que usa la tarjeta de la localidad (el
      máximo de las estaciones a 15 km), de una misma estación, con su
      dirección. Así arriba y en la tarjeta nunca hay dos números distintos.
    Lo que no mide nadie lo completa la página con el modelo europeo del
    punto de la localidad (meteorologia_fusion.py)."""
    try:
        locs = json.loads(path.read_text(encoding="utf-8")).get("localidades") or []
    except Exception:
        return {}
    estaciones = [e for e in estaciones if e["nombre"] not in NO_REPRESENTAN_LOCALIDADES]
    salida = {}
    for loc in locs:
        cerca = sorted(
            ((distancia_km(e["lat"], e["lon"], loc["lat"], loc["lon"]), e) for e in estaciones
             if e.get("lat") is not None),
            key=lambda x: x[0])
        cerca = [(d, e) for d, e in cerca if d <= RADIO_LOCALIDAD_KM]
        cerca = list(zip([d for d, _ in cerca], solo_lo_propio([e for _, e in cerca], loc)))
        datos: dict[str, Any] = {}

        def dato(campo, clave, max_km):
            for d, e in cerca:
                if d <= max_km and e.get(campo) is not None:
                    datos[clave] = {"valor": e[campo], "estacion": e["nombre"], "km": round(d, 1),
                                    "utc": e["utc"], "red": e.get("red"),
                                    "validada": (e.get("calidad_lluvia") == "confiable" if campo == "lluvia_1h_mm"
                                                 else (e.get("validacion") or {}).get(campo) == "validada")}
                    return

        # Temperatura y humedad: solo una estación de la localidad (a 8 km).
        # Más lejos puede no representarla (Sierras Grandes está sobre las
        # sierras): ahí completa el modelo del punto de la localidad.
        dato("temperatura_c", "temperatura", PROPIA_KM)
        dato("humedad_pct", "humedad", PROPIA_KM)
        dato("lluvia_1h_mm", "lluvia_1h", RADIO_LOCALIDAD_KM)
        # Viento y ráfaga: los MISMOS máximos que usa la tarjeta (resumir), cada
        # uno con la estación que lo midió. La ráfaga solo si no es menor que
        # el viento que se muestra.
        con_viento = [(d, e) for d, e in cerca if e.get("viento_kmh") is not None]
        if con_viento:
            d, e = max(con_viento, key=lambda x: (x[1]["viento_kmh"], -x[0]))
            datos["viento"] = {"valor": e["viento_kmh"], "direccion": e.get("direccion_grados"),
                               "rafaga": None, "estacion": e["nombre"], "km": round(d, 1),
                               "utc": e["utc"], "red": e.get("red"),
                               "validada": (e.get("validacion") or {}).get("viento_kmh") == "validada"}
            con_rafaga = [(dd, ee) for dd, ee in cerca if ee.get("rafaga_kmh") is not None]
            if con_rafaga:
                dr, er = max(con_rafaga, key=lambda x: (x[1]["rafaga_kmh"], -x[0]))
                if er["rafaga_kmh"] >= e["viento_kmh"]:
                    datos["viento"].update(rafaga=er["rafaga_kmh"], rafaga_estacion=er["nombre"],
                                           rafaga_km=round(dr, 1), rafaga_utc=er["utc"])
            if datos["viento"]["rafaga"] is None:
                # Sin ráfaga confirmada: la medida que el control dejó "sin confirmar" (más de
                # 1,8 veces el viento medio oficial). Solo para mostrarla así; no da nivel.
                sin_conf = [(dd, ee) for dd, ee in cerca if ee.get("rafaga_sin_confirmar_kmh") is not None
                            and ee["rafaga_sin_confirmar_kmh"] >= e["viento_kmh"]]
                if sin_conf:
                    dr, er = max(sin_conf, key=lambda x: (x[1]["rafaga_sin_confirmar_kmh"], -x[0]))
                    datos["viento"].update(rafaga_sin_confirmar=er["rafaga_sin_confirmar_kmh"],
                                           rafaga_estacion=er["nombre"], rafaga_km=round(dr, 1),
                                           rafaga_utc=er["utc"])
        if datos:
            salida[loc["id"]] = datos
    return salida


def main(ahora: datetime | None = None) -> int:
    ahora = ahora or datetime.now(timezone.utc)
    coords = coordenadas()
    obs = observaciones_frescas(ahora)
    historial = actualizar_historial(obs, ahora)
    frescas = {o["nombre"]: o for o in obs}
    estaciones = []
    for n, serie in historial.items():
        if n not in frescas or not serie:
            continue
        e = resumen_estacion(n, serie, ahora, coords)
        o = frescas[n]
        e.update(red=o["red"], humedad_pct=o.get("humedad"), direccion_grados=o.get("dir"))
        if e.get("lluvia_1h_mm") is None and o.get("lluvia_1h_directa") is not None:
            e["lluvia_1h_mm"] = o["lluvia_1h_directa"]
        # Lo que la estación dice que llovió en la última hora (CWOP lo manda aparte): lo
        # usa el control de calidad para ver si coincide con su total del día.
        e["lluvia_1h_informada_mm"] = o.get("lluvia_1h_directa")
        estaciones.append(e)
    anotados = controlar(estaciones, historial, ahora, guardar_validacion=True)
    # Control de calidad de la lluvia (calidad_y_calibracion.py, ciclo
    # anterior): una estación dudosa no entra en los resúmenes; con la lluvia
    # dudosa se usa todo menos su lluvia. El detalle queda en "estaciones".
    calidad = calidad_estaciones()
    aptas = []
    for e in estaciones:
        c = calidad.get(e["nombre"]) or {}
        e["calidad"] = c.get("estado", "sin_control")
        e["calidad_lluvia"] = c.get("estado_lluvia", "sin_control")
        if e["calidad"] == "dudosa":
            continue
        if e["calidad_lluvia"] == "dudosa":
            e = dict(e, lluvia_1h_mm=None, lluvia_3h_mm=None, lluvia_hoy_mm=None)
        aptas.append(e)
    bahia = [e for e in aptas if (e["distancia_bahia_km"] or 999) <= RADIO_BAHIA_KM]
    try:
        loc_bahia = next(l for l in json.loads(LOCALIDADES.read_text(encoding="utf-8")).get("localidades") or []
                         if l.get("id") == "bahia_blanca")
    except Exception:
        loc_bahia = {}
    bahia = solo_lo_propio(bahia, loc_bahia)
    salida = {
        "version": "1.1.0",
        "generado_utc": ahora.isoformat(),
        "estaciones_frescas": len(estaciones),
        "bahia_blanca": resumir(bahia),
        "region": resumir(aptas),
        "localidades": por_localidad(aptas),
        # Lo medido en cada localidad: lo muestran la página y Facebook.
        "tiempo_ahora": tiempo_ahora(aptas),
        "descartadas_por_calidad": sorted(e["nombre"] for e in estaciones if e["calidad"] == "dudosa"),
        # Datos que no pasaron el control (falla de la estación o dato imposible).
        "datos_descartados": anotados,
        # Validación de cada estación contra el SMN o sus vecinas (validacion_estaciones.py).
        "validacion": {e["nombre"]: e.get("validacion") for e in estaciones},
        "viento_trabado": sorted(e["nombre"] for e in estaciones
                                 if "anemómetro" in (e.get("descartes") or {}).get("viento_kmh", "")),
        "estaciones": estaciones,
        # Ráfaga oficial del aeropuerto (METAR), si hubo en el último parte.
        "rafaga_oficial": rafaga_oficial(ahora),
    }
    escribir(SALIDA, salida)
    print(json.dumps({"frescas": len(estaciones), "descartados": len(anotados),
                      "bahia": salida["bahia_blanca"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
