#!/usr/bin/env python3
"""Medidor de anticipación real (plan de trabajo 2, bloque 2, 01/12/2026).

La regla con la que se juzga todo lo demás: para cada lluvia o tormenta que
llegó a cada localidad, cuántos minutos ANTES de que llegara se podía ver el
aviso en la página, y cuántos avisos no se cumplieron.

Cómo mide (sin inventar nada):
- Lo que pasó: las imágenes de radar guardadas (data/radar/historico). Una
  llegada es la primera imagen con eco sobre la zona de la localidad (el mismo
  "pico" y los mismos cortes que usan los avisos: lluvia 15,57 dBZ y tormenta
  26,19 dBZ, escala corregida) después de 60 min o más sin eco, sin huecos de
  imágenes de más de 30 min.
- El aviso: se vuelve a correr la herramienta de llegada de producción
  (localidades_radar.llegadas con el flujo óptico de nowcast_flujo_optico)
  sobre cada imagen, con la imagen anterior, igual que en vivo.
- Cuándo se podía ver: la hora en que la imagen llegó de SINARAME
  (data/radar/llegadas_sinarame.jsonl) más lo que tarda el ciclo hasta la
  página. Sin ese registro (antes del 28/11), la hora de la imagen más el
  atraso mediano medido. NUNCA se cuenta desde la hora del radar.
- Anticipación = llegada - primer aviso visible que la apuntaba (llegada
  pronosticada a 20 min o menos de la real). Si el aviso se vio después de la
  llegada, es "tarde" (no suma anticipación).
- Falsa alarma: un aviso (avisos seguidos de una localidad, hasta 20 min entre
  sí) sin ninguna llegada entre su primera imagen y 20 min después de la última
  hora pronosticada.

Modo --vivo (desde el 01/12/2026): en vez de repetir la herramienta, mide lo
que la página mostró de verdad (scripts/registro_avisos.py lo guarda en cada
ciclo, con la hora en que se vio): la frase "¿se acerca algo?" y la cuenta
regresiva de tormenta, cada una por separado.

Uso:
  python herramientas/medidor_anticipacion.py [--desde AAAA-MM-DD] [--hasta AAAA-MM-DD]
         [--salida data/ia/medidor/anticipacion.json] [--procesos 2]
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
for _p in (BASE, BASE / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import localidades_radar as lr  # noqa: E402
import nowcast_flujo_optico as nf  # noqa: E402

HISTORICO = BASE / "data" / "radar" / "historico"
LLEGADAS_LOG = BASE / "data" / "radar" / "llegadas_sinarame.jsonl"
LOCALIDADES = BASE / "config" / "localidades.json"
SALIDA = BASE / "data" / "ia" / "medidor" / "anticipacion.json"
AVISOS_VIVO = BASE / "data" / "ia" / "medidor" / "avisos"

TIPOS = {"lluvia": nf.UMBRAL_ECO_DBZ, "tormenta": nf.UMBRAL_TORMENTA_DBZ}
SECO_ANTES_MIN = 60.0          # sin eco antes de una llegada
HUECO_MAX_MIN = 30.0           # imágenes más separadas: no se sabe qué pasó
TOLERANCIA_MIN = 20.0          # llegada pronosticada vs real
VENTANA_AVISO_MIN = 120.0      # el aviso tiene que ser de las 2 h anteriores
AGRUPAR_AVISO_MIN = 20.0       # avisos seguidos = el mismo aviso
CICLO_HASTA_PAGINA_MIN = 3.0   # desde que llega la imagen hasta que se ve (Intelligence ~2-3 min)


def parse(texto):
    try:
        return datetime.fromisoformat(str(texto).replace("Z", "+00:00")).astimezone(timezone.utc)
    except ValueError:
        return None


def frames(desde: datetime | None, hasta: datetime | None) -> list[tuple[datetime, Path]]:
    salida = []
    for p in sorted(HISTORICO.glob("20*.png")):
        try:
            t = datetime.strptime(p.stem, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
        except ValueError:
            continue
        if (desde and t < desde) or (hasta and t >= hasta):
            continue
        salida.append((t, p))
    return salida


def atrasos() -> tuple[dict[datetime, float], float]:
    """Minutos desde la hora de la imagen hasta que se vio en la página."""
    por_frame, edades = {}, []
    try:
        lineas = LLEGADAS_LOG.read_text(encoding="utf-8").splitlines()
    except OSError:
        lineas = []
    for linea in lineas:
        try:
            r = json.loads(linea)
        except ValueError:
            continue
        f, c = parse(r.get("frame_utc")), parse(r.get("capturado_utc"))
        if f and c:
            m = (c - f).total_seconds() / 60.0 + CICLO_HASTA_PAGINA_MIN
            por_frame[f] = m
            edades.append(m)
    return por_frame, (statistics.median(edades) if edades else 19.0)


def _campo(path: Path, clutter):
    with contextlib.redirect_stdout(io.StringIO()):
        dbz = nf.cargar_dbz(path)
    if dbz is None:
        return None
    return nf.campo_limpio(dbz, clutter if clutter is not None and clutter.shape == dbz.shape else
                           np.zeros(dbz.shape, bool))


def _procesar(args):
    """Una imagen: lo observado sobre cada localidad y el aviso de cada tipo."""
    t_iso, path, prev_iso, prev_path, locs, con_aviso = args
    clutter = nf.cargar_mascara_clutter((512, 512))
    actual = _campo(Path(path), clutter)
    if actual is None:
        return t_iso, None, None
    zonas = lr._zonas(actual.shape, locs)
    observado = {k: round(lr._pico(actual[z]), 2) for k, (z, _, _) in zonas.items()}
    avisos = {}
    if prev_path and con_aviso:
        previo = _campo(Path(prev_path), clutter)
        gap = (parse(t_iso) - parse(prev_iso)).total_seconds() / 60.0
        if previo is not None and previo.shape == actual.shape:
            flujo = nf.estimar_flujo(previo, actual, gap, nf.km_por_pixel(actual.shape[1]))
            if flujo.get("valido"):
                campos: dict = {}
                for tipo, umbral in TIPOS.items():
                    viejo = lr.ECO_LLEGADA_DBZ
                    lr.ECO_LLEGADA_DBZ = umbral
                    try:
                        res = lr.llegadas(actual, flujo, locs, campos)
                    finally:
                        lr.ECO_LLEGADA_DBZ = viejo
                    avisos[tipo] = {k: v.get("eta_min") for k, v in res.items()}
    return t_iso, observado, avisos


def eventos(serie: list[tuple[datetime, float]], umbral: float) -> list[datetime]:
    """Llegadas: primera imagen con eco después de >= 60 min sin eco (sin huecos grandes)."""
    salida, seco_desde, anterior = [], None, None
    for t, v in serie:
        if anterior is not None and (t - anterior).total_seconds() / 60.0 > HUECO_MAX_MIN:
            seco_desde = None          # no se sabe qué pasó en el hueco
        anterior = t
        if v >= umbral:
            if seco_desde is not None and (t - seco_desde).total_seconds() / 60.0 >= SECO_ANTES_MIN:
                salida.append(t)
            seco_desde = None
        elif seco_desde is None:
            seco_desde = t
    return salida


def avisos_repetidos(resultados, atraso_frame, atraso_mediano):
    """(tipo, localidad) -> [(hora del aviso, hora visible, llegada pronosticada)]."""
    salida: dict = {}
    for t, obs, av in resultados:
        for tipo, por_loc in (av or {}).items():
            for k, eta in por_loc.items():
                if eta is None:
                    continue
                visible = t + timedelta(minutes=atraso_frame.get(t, atraso_mediano))
                salida.setdefault((tipo, k), []).append((t, visible, t + timedelta(minutes=eta)))
    return salida


def avisos_en_vivo(herramienta: str) -> dict:
    """Lo que se vio en la página (data/ia/medidor/avisos), con su hora real."""
    salida: dict = {}
    for f in sorted(AVISOS_VIVO.glob("*.jsonl")):
        for linea in f.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(linea)
            except ValueError:
                continue
            vis, rad = parse(r.get("visible_utc")), parse(r.get("radar_utc"))
            if vis is None or rad is None:
                continue
            for k, v in (r.get("loc") or {}).items():
                if herramienta == "frase" and v.get("frase"):
                    estado, llega = v["frase"][0], parse(v["frase"][1]) if v["frase"][1] else None
                    tipo = {"lluvia": "lluvia", "tormenta": "tormenta", "tormenta_llegando": "tormenta",
                            "tormenta_sin_confirmar": "tormenta"}.get(estado)
                    if tipo and llega:
                        salida.setdefault((tipo, k), []).append((rad, vis, llega))
                elif herramienta == "cuenta" and v.get("cuenta"):
                    llega = parse(v["cuenta"])
                    if llega:
                        salida.setdefault(("tormenta", k), []).append((rad, vis, llega))
    for lista in salida.values():
        lista.sort()
    return salida


def medir(resultados, avisos_por: dict, locs) -> dict:
    resultados = sorted(resultados, key=lambda r: r[0])
    salida = {"por_tipo": {}}
    for tipo, umbral in TIPOS.items():
        filas, anticip, tarde, sin_aviso, avisos_tot, falsos = [], [], 0, 0, 0, 0
        por_loc = {}
        for loc in locs:
            k = loc["id"]
            serie = [(t, obs[k]) for t, obs, _ in resultados if obs and k in obs]
            llegadas = eventos(serie, umbral)
            avisos = avisos_por.get((tipo, k), [])
            # Cada llegada: el primer aviso visible que la apuntaba.
            a_loc = []
            for T in llegadas:
                buenos = [a for a in avisos
                          if T - timedelta(minutes=VENTANA_AVISO_MIN) <= a[0] < T
                          and abs((a[2] - T).total_seconds()) / 60.0 <= TOLERANCIA_MIN]
                if not buenos:
                    sin_aviso += 1
                    filas.append({"localidad": k, "llegada_utc": T.isoformat(), "resultado": "sin_aviso"})
                    continue
                primero = min(buenos, key=lambda a: a[1])
                m = (T - primero[1]).total_seconds() / 60.0
                if m > 0:
                    anticip.append(m)
                    a_loc.append(m)
                    res = "a_tiempo"
                else:
                    tarde += 1
                    res = "tarde"
                filas.append({"localidad": k, "llegada_utc": T.isoformat(), "resultado": res,
                              "anticipacion_min": round(m, 1),
                              "aviso_visible_utc": primero[1].isoformat()})
            # Avisos agrupados y falsas alarmas.
            grupos, actual = [], []
            for a in avisos:
                if actual and (a[0] - actual[-1][0]).total_seconds() / 60.0 > AGRUPAR_AVISO_MIN:
                    grupos.append(actual)
                    actual = []
                actual.append(a)
            if actual:
                grupos.append(actual)
            f_loc = 0
            for g in grupos:
                ini, fin = g[0][0], max(a[2] for a in g) + timedelta(minutes=TOLERANCIA_MIN)
                if not any(ini <= T <= fin for T in llegadas):
                    f_loc += 1
            avisos_tot += len(grupos)
            falsos += f_loc
            por_loc[k] = {"llegadas": len(llegadas), "avisadas_a_tiempo": len(a_loc),
                          "anticipacion_mediana_min": round(statistics.median(a_loc), 1) if a_loc else None,
                          "avisos": len(grupos), "falsas_alarmas": f_loc}
        n = len(anticip) + tarde + sin_aviso
        salida["por_tipo"][tipo] = {
            "umbral_dbz": umbral,
            "llegadas": n,
            "avisadas_a_tiempo": len(anticip),
            "avisadas_tarde": tarde,
            "sin_aviso": sin_aviso,
            "avisadas_a_tiempo_pct": round(100.0 * len(anticip) / n, 1) if n else None,
            "anticipacion_mediana_min": round(statistics.median(anticip), 1) if anticip else None,
            "anticipacion_p25_p75_min": ([round(float(np.percentile(anticip, 25)), 1),
                                          round(float(np.percentile(anticip, 75)), 1)] if anticip else None),
            "avisos": avisos_tot,
            "falsas_alarmas": falsos,
            "falsas_alarmas_pct": round(100.0 * falsos / avisos_tot, 1) if avisos_tot else None,
            "por_localidad": por_loc,
            "detalle": filas,
        }
    return salida


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--desde")
    ap.add_argument("--hasta")
    ap.add_argument("--salida", default=str(SALIDA))
    ap.add_argument("--procesos", type=int, default=2)
    ap.add_argument("--vivo", action="store_true",
                    help="medir lo que se vio en la página (data/ia/medidor/avisos) en vez de repetir la herramienta")
    args = ap.parse_args(argv)
    desde = datetime.fromisoformat(args.desde).replace(tzinfo=timezone.utc) if args.desde else None
    hasta = datetime.fromisoformat(args.hasta).replace(tzinfo=timezone.utc) if args.hasta else None
    if args.vivo and desde is None:
        # Solo hacen falta las imágenes desde el primer aviso registrado.
        primeros = [parse(json.loads(linea).get("visible_utc"))
                    for f in sorted(AVISOS_VIVO.glob("*.jsonl"))[:1]
                    for linea in f.read_text(encoding="utf-8").splitlines()[:1]]
        if primeros and primeros[0]:
            desde = primeros[0] - timedelta(hours=3)
        # Ventana de 14 días como mucho (el reloj de calibración tiene 45 min).
        desde = max(desde or datetime.min.replace(tzinfo=timezone.utc),
                    datetime.now(timezone.utc) - timedelta(days=14))
    locs = json.loads(LOCALIDADES.read_text(encoding="utf-8"))["localidades"]
    lista = frames(desde, hasta)
    tareas = []
    for i, (t, p) in enumerate(lista):
        prev = None
        for j in range(i - 1, max(i - 4, -1), -1):
            gap = (t - lista[j][0]).total_seconds() / 60.0
            if 5.0 <= gap <= 30.0:
                prev = lista[j]
                break
        tareas.append((t.isoformat(), str(p), prev[0].isoformat() if prev else None,
                       str(prev[1]) if prev else None, locs, not args.vivo))
    with ProcessPoolExecutor(max_workers=max(1, args.procesos)) as pool:
        crudos = list(pool.map(_procesar, tareas, chunksize=16))
    resultados = [(parse(t), obs, av) for t, obs, av in crudos if obs is not None]
    atraso_frame, atraso_mediano = atrasos()
    if args.vivo:
        por_herramienta = {h: medir(resultados, avisos_en_vivo(h), locs)["por_tipo"] for h in ("frase", "cuenta")}
        por_herramienta["cuenta"].pop("lluvia", None)   # la cuenta regresiva es solo de tormenta
        salida = {"version": "1.0.0", "generado_utc": datetime.now(timezone.utc).isoformat(),
                  "fuente": "lo que se vio en la página (data/ia/medidor/avisos), hora visible real",
                  "imagenes": len(resultados),
                  "desde_utc": resultados[0][0].isoformat() if resultados else None,
                  "hasta_utc": resultados[-1][0].isoformat() if resultados else None,
                  "por_herramienta": por_herramienta}
        for h, tipos in por_herramienta.items():
            for k in tipos.values():
                k["detalle"] = k["detalle"][-200:]
        out = Path(args.salida)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(salida, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        for h, tipos in por_herramienta.items():
            for tipo, r in tipos.items():
                print(f"{h} / {tipo}: {r['llegadas']} llegadas | a tiempo {r['avisadas_a_tiempo_pct']} % | "
                      f"anticipación mediana {r['anticipacion_mediana_min']} min | "
                      f"falsas alarmas {r['falsas_alarmas']}/{r['avisos']} ({r['falsas_alarmas_pct']} %)")
        return 0
    salida = {
        "version": "1.0.0",
        "generado_utc": datetime.now(timezone.utc).isoformat(),
        "herramienta": "localidades_radar.llegadas (cuenta regresiva de llegada), repetida sobre el historico",
        "imagenes": len(resultados),
        "desde_utc": resultados[0][0].isoformat() if resultados else None,
        "hasta_utc": resultados[-1][0].isoformat() if resultados else None,
        "visible_en_pagina": {
            "regla": "hora de llegada de la imagen (llegadas_sinarame.jsonl) + 3 min del ciclo; "
                     "sin registro: hora de la imagen + atraso mediano medido",
            "atraso_mediano_min": round(atraso_mediano, 1),
            "imagenes_con_hora_de_llegada_medida": sum(1 for r in resultados if r[0] in atraso_frame),
        },
        "criterios": {"seco_antes_min": SECO_ANTES_MIN, "hueco_max_min": HUECO_MAX_MIN,
                      "tolerancia_min": TOLERANCIA_MIN, "ventana_aviso_min": VENTANA_AVISO_MIN},
        **medir(resultados, avisos_repetidos(resultados, atraso_frame, atraso_mediano), locs),
    }
    out = Path(args.salida)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(salida, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    for tipo, r in salida["por_tipo"].items():
        print(f"{tipo}: {r['llegadas']} llegadas | a tiempo {r['avisadas_a_tiempo_pct']} % | "
              f"anticipación mediana {r['anticipacion_mediana_min']} min {r['anticipacion_p25_p75_min']} | "
              f"tarde {r['avisadas_tarde']} | sin aviso {r['sin_aviso']} | "
              f"falsas alarmas {r['falsas_alarmas']}/{r['avisos']} ({r['falsas_alarmas_pct']} %)")
    print(f"Atraso mediano hasta la página: {salida['visible_en_pagina']['atraso_mediano_min']} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
