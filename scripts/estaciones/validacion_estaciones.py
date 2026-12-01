"""Validación de cada estación contra una referencia (01/12/2026).

Pedido de Lucas: "Necesito que llegue información actualizada y validada". Hasta
acá el control de calidad (senales_superficie.controlar) descartaba datos
imposibles, trabados o con saltos, pero un anemómetro que mide de menos sin estar
trabado pasaba igual (Grünbein: 0,58 del viento oficial).

Cada estación se compara durante varias horas, no dato por dato, para no borrar
lo que pasa de verdad en un solo lugar (una ráfaga de tormenta en el centro):

- Referencia oficial: Bahía Blanca Aero (SMN), para las estaciones a 30 km o menos
  (misma llanura). Una comparación por cada parte horario del SMN, con la lectura
  de la estación más cercana a esa hora (10 min o menos). Se guardan 48 h.
- Vecinas: para las que están más lejos, la mediana de las estaciones a 40 km o
  menos en el mismo momento (historial de 6 h).

Cortes (medidos con el historial del 29/11 al 01/12/2026):
- Viento medio, cociente mediano contra el SMN entre 0,7 y 1,4 (Centro 0,94;
  Grünbein 0,58; Punta Alta 0, trabado). Solo horas con 10 km/h o más en la
  referencia. Contra las vecinas el terreno cambia más el viento (sierras): entre
  0,5 y 2,0 (Villa Ventana 1,0; Sierras Grandes 0,96; Cura Malal 0,61).
- Temperatura: diferencia mediana de 3 °C o menos (todas dieron menos de 1 °C).
- Humedad: diferencia mediana de 15 puntos o menos.
- Presión: no se compara el valor (unas estaciones dan la presión de la estación
  y otras la del nivel del mar: Noroeste y Punta Alta +7,5 hPa sobre el SMN), sino
  el cambio de una hora a la siguiente: diferencia mediana de 1,5 hPa o menos. Lo
  único que usa ClimaAR de la presión de las estaciones es ese cambio (frente de
  ráfagas).
- Pocas comparaciones (menos de 8 contra el SMN, 24 contra vecinas): "sin validar".
  El dato se usa, pero la página lo dice.

El estado lo escribe solo este programa (lo llama senales_superficie.py).
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

BASE = Path(__file__).resolve().parents[2]
ESTADO = BASE / "data/ia/estaciones/validacion_estaciones.json"

REFERENCIA = "BAHIA BLANCA AERO"
REFERENCIA_KM = 30.0
VECINAS_KM = 40.0
PAR_MAX_MIN = 10.0
VENTANA_H = 48
VIENTO_MIN_REF_KMH = 10.0
VIENTO_SMN = (0.7, 1.4)
VIENTO_VECINAS = (0.5, 2.0)
TEMP_MAX_C = 3.0
HUMEDAD_MAX = 15.0
PRESION_CAMBIO_MAX_HPA = 1.5
PARES_MIN_SMN = 8
PARES_MIN_VECINAS = 24
CAMPOS = {"viento_kmh": "viento", "temperatura_c": "temp", "humedad_pct": "humedad", "presion_hpa": "presion"}


def parse(t: Any) -> datetime | None:
    try:
        d = datetime.fromisoformat(str(t).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


def km(a: float, b: float, c: float, d: float) -> float:
    p1, p2 = math.radians(a), math.radians(c)
    h = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(d - b) / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(min(1.0, h)))


def mediana(v: list[float]) -> float | None:
    v = sorted(x for x in v if x is not None)
    if not v:
        return None
    n = len(v)
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2.0


def leer(path: Path | None = None) -> dict:
    path = path or ESTADO
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def lectura_cerca(serie: list[dict], t: datetime) -> dict | None:
    mejor, dmin = None, PAR_MAX_MIN * 60 + 1
    for r in serie or []:
        tr = parse(r.get("utc"))
        if tr is None:
            continue
        d = abs((tr - t).total_seconds())
        if d < dmin:
            mejor, dmin = r, d
    return mejor


def agregar_pares_smn(estado: dict, ref: dict | None, estaciones: list[dict], historial: dict,
                      ahora: datetime) -> dict:
    """Con cada parte horario nuevo del SMN, una comparación por estación cercana."""
    pares = estado.setdefault("pares_smn", {})
    if ref and ref.get("lat") is not None and parse(ref.get("utc")):
        t = parse(ref["utc"])
        actuales = {e["nombre"]: e for e in estaciones}
        for nombre, serie in historial.items():
            e = actuales.get(nombre) or {}
            if nombre == REFERENCIA or e.get("lat") is None:
                continue
            if km(e["lat"], e["lon"], ref["lat"], ref["lon"]) > REFERENCIA_KM:
                continue
            lista = pares.setdefault(nombre, [])
            if any(p.get("utc") == ref["utc"] for p in lista):
                continue
            r = lectura_cerca(serie, t)
            if r is None:
                continue
            hum = e.get("humedad_pct") if parse(e.get("utc")) and abs((parse(e["utc"]) - t).total_seconds()) <= PAR_MAX_MIN * 60 else None
            lista.append({"utc": ref["utc"],
                          "viento": r.get("viento"), "ref_viento": ref.get("viento_kmh"),
                          "temp": r.get("temp"), "ref_temp": ref.get("temperatura_c"),
                          "presion": r.get("presion"), "ref_presion": ref.get("presion_hpa"),
                          "humedad": hum, "ref_humedad": ref.get("humedad_pct")})
    limite = ahora - timedelta(hours=VENTANA_H)
    for nombre in list(pares):
        pares[nombre] = sorted((p for p in pares[nombre] if (parse(p.get("utc")) or limite) > limite),
                               key=lambda p: p["utc"])
        if not pares[nombre]:
            del pares[nombre]
    return estado


def _resultado(estado: str, contra: str, pares: int, valor: float | None, texto: str) -> dict:
    return {"estado": estado, "contra": contra, "pares": pares,
            "valor": None if valor is None else round(valor, 2), "detalle": texto}


def contra_smn(lista: list[dict]) -> dict[str, dict]:
    salida = {}
    cos = [p["viento"] / p["ref_viento"] for p in lista
           if p.get("viento") is not None and (p.get("ref_viento") or 0) >= VIENTO_MIN_REF_KMH]
    c = mediana(cos)
    if len(cos) < PARES_MIN_SMN:
        salida["viento_kmh"] = _resultado("sin_validar", "SMN", len(cos), c, "pocas horas con viento para comparar")
    else:
        ok = VIENTO_SMN[0] <= c <= VIENTO_SMN[1]
        salida["viento_kmh"] = _resultado("validada" if ok else "no_representativa", "SMN", len(cos), c,
                                          f"mide {c:.2f} veces el viento del aeropuerto (SMN)")
    for campo, k, tope, unidad in (("temperatura_c", "temp", TEMP_MAX_C, "°C"),
                                   ("humedad_pct", "humedad", HUMEDAD_MAX, "puntos")):
        ds = [p[k] - p["ref_" + k] for p in lista if p.get(k) is not None and p.get("ref_" + k) is not None]
        d = mediana(ds)
        if len(ds) < PARES_MIN_SMN:
            salida[campo] = _resultado("sin_validar", "SMN", len(ds), d, "pocas comparaciones")
        else:
            ok = abs(d) <= tope
            salida[campo] = _resultado("validada" if ok else "no_representativa", "SMN", len(ds), d,
                                       f"diferencia mediana con el SMN: {d:+.1f} {unidad}")
    cambios = []
    for a, b in zip(lista, lista[1:]):
        ta, tb = parse(a["utc"]), parse(b["utc"])
        if ta and tb and (tb - ta) <= timedelta(minutes=70) and None not in (
                a.get("presion"), b.get("presion"), a.get("ref_presion"), b.get("ref_presion")):
            cambios.append(abs((b["presion"] - a["presion"]) - (b["ref_presion"] - a["ref_presion"])))
    d = mediana(cambios)
    if len(cambios) < PARES_MIN_SMN - 2:
        salida["presion_hpa"] = _resultado("sin_validar", "SMN", len(cambios), d, "pocas comparaciones")
    else:
        ok = d <= PRESION_CAMBIO_MAX_HPA
        salida["presion_hpa"] = _resultado("validada" if ok else "no_representativa", "SMN", len(cambios), d,
                                           f"su cambio de presión en 1 h difiere {d:.1f} hPa del SMN")
    return salida


def contra_vecinas(nombre: str, serie: list[dict], historial: dict, coords: dict) -> dict[str, dict]:
    if nombre not in coords:
        return {}
    la, lo = coords[nombre]
    vecinas = [m for m in historial if m not in (nombre, REFERENCIA) and m in coords
               and km(la, lo, *coords[m]) <= VECINAS_KM]
    cos, dts = [], []
    for r in serie[::2]:
        t = parse(r.get("utc"))
        if t is None:
            continue
        vv, tt = [], []
        for m in vecinas:
            x = lectura_cerca(historial[m], t)
            if x:
                vv.append(x.get("viento"))
                tt.append(x.get("temp"))
        mv, mt = mediana(vv), mediana(tt)
        if r.get("viento") is not None and mv is not None and mv >= VIENTO_MIN_REF_KMH:
            cos.append(r["viento"] / mv)
        if r.get("temp") is not None and mt is not None:
            dts.append(r["temp"] - mt)
    salida = {}
    c, d = mediana(cos), mediana(dts)
    txt_v = f"vecinas: {', '.join(v.title() for v in vecinas) or 'ninguna'}"
    if len(cos) < PARES_MIN_VECINAS:
        salida["viento_kmh"] = _resultado("sin_validar", "vecinas", len(cos), c, "pocas comparaciones (" + txt_v + ")")
    else:
        ok = VIENTO_VECINAS[0] <= c <= VIENTO_VECINAS[1]
        salida["viento_kmh"] = _resultado("validada" if ok else "no_representativa", "vecinas", len(cos), c,
                                          f"mide {c:.2f} veces el viento de sus vecinas ({txt_v})")
    if len(dts) < PARES_MIN_VECINAS:
        salida["temperatura_c"] = _resultado("sin_validar", "vecinas", len(dts), d, "pocas comparaciones")
    else:
        ok = abs(d) <= TEMP_MAX_C
        salida["temperatura_c"] = _resultado("validada" if ok else "no_representativa", "vecinas", len(dts), d,
                                             f"diferencia mediana con sus vecinas: {d:+.1f} °C")
    return salida


def validar(estaciones: list[dict], historial: dict, ahora: datetime, path: Path | None = None,
            guardar: bool = True) -> dict[str, dict]:
    """Estado de validación de cada dato de cada estación: {nombre: {campo: resultado}}."""
    path = path or ESTADO
    estado = leer(path)
    coords = {e["nombre"]: (e["lat"], e["lon"]) for e in estaciones if e.get("lat") is not None}
    for n, c in (estado.get("coordenadas") or {}).items():
        coords.setdefault(n, tuple(c))
    ref = next((e for e in estaciones if e["nombre"] == REFERENCIA), None)
    if ref is None:
        ref_c = coords.get(REFERENCIA)
    else:
        ref_c = (ref["lat"], ref["lon"])
    agregar_pares_smn(estado, ref, estaciones, historial, ahora)
    salida: dict[str, dict] = {}
    for e in estaciones:
        n = e["nombre"]
        if n == REFERENCIA:
            salida[n] = {c: _resultado("validada", "es la referencia oficial", 0, None, "SMN") for c in CAMPOS}
            continue
        cerca_ref = ref_c is not None and e.get("lat") is not None and km(e["lat"], e["lon"], *ref_c) <= REFERENCIA_KM
        if cerca_ref:
            salida[n] = contra_smn((estado.get("pares_smn") or {}).get(n) or [])
        else:
            salida[n] = contra_vecinas(n, historial.get(n) or [], historial, coords)
    estado["coordenadas"] = {n: list(c) for n, c in coords.items()}
    estado["generado_utc"] = ahora.isoformat()
    estado["resultado"] = salida
    if guardar:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(estado, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return salida
