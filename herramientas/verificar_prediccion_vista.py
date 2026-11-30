#!/usr/bin/env python3
"""Bloque 9: repasa días guardados del radar con la predicción a la vista
(scripts/prediccion_localidad.py) y mide cuánto acierta.

Para cada imagen guardada se arma la frase de cada localidad como si el radar
hubiera llegado con --atraso minutos, y se compara con las imágenes de las
2 h siguientes. Da, por tipo de frase:

  - aciertos, falsas alarmas y llegadas sin aviso;
  - error de la hora de llegada (mediana) y anticipación real;
  - el corrimiento y el margen que la página tomaría sola con esos casos.

Limitación: el histórico no guarda los rayos ni el satélite de cada imagen,
así que acá ninguna tormenta sale "confirmada": se mide la llegada por radar
(tipo "tormenta_sin_confirmar"). La confirmación se mide en vivo
(data/ia/prediccion_localidad.json, "resumen").

Uso:
  python herramientas/verificar_prediccion_vista.py --desde 20261120 --hasta 20261130
  python herramientas/verificar_prediccion_vista.py --casos   # días del banco de pruebas
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
for _p in (RAIZ, RAIZ / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import localidades_radar as lr  # noqa: E402
import nowcast_capas as capas  # noqa: E402
import nowcast_capas_nucleo as nc  # noqa: E402
import nowcast_flujo_optico as nf  # noqa: E402
import prediccion_localidad as pl  # noqa: E402

CASOS = RAIZ / "herramientas" / "banco_pruebas_casos.json"


def una_imagen(args):
    ruta, atraso = args
    t = nf.timestamp_de_nombre(Path(ruta))
    d = nf.cargar_dbz(Path(ruta))
    if t is None or d is None:
        return None
    h, w = d.shape
    km_px = nf.km_por_pixel(w)
    clutter = nc.cargar_clutter_total(d.shape)
    campo = nc.campo_limpio(d, clutter)
    zonas = {}
    for loc in lr.cargar_localidades():
        x, y = nf.latlon_to_pixel(loc["lat"], loc["lon"], w, h)
        zonas[loc["id"]] = (loc["nombre"], x, y, float(loc.get("radio_km", 4.0)) / km_px)
    obs = {k: round(pl.pico_en_disco(campo, x, y, r), 1) for k, (_, x, y, r) in zonas.items()}
    hay_ecos = int((campo >= pl.UMBRAL_LLUVIA).sum()) >= pl.ECOS_MIN_PIXELES
    flujo = None
    if hay_ecos:
        try:
            cfg = {**capas.CONFIG_DEFECTO, **capas.leer_json(capas.CONFIG)}
            flujo = capas.movimiento(t, campo, d, clutter, cfg)
        except Exception:
            flujo = None
    u, v = (flujo["u"], flujo["v"]) if flujo else (None, None)
    ahora = t + timedelta(minutes=atraso)
    pred = {}
    for k, (nombre, x, y, r) in zonas.items():
        puntos = pl.trazar(campo, u, v, x, y, r + pl.MARGEN_ZONA_KM / km_px) if hay_ecos else []
        pred[k] = pl.predecir(nombre, puntos, float(atraso), km_px, [], None, False, {},
                              flujo is not None or not hay_ecos, ahora, t)
    return pl.iso(t), pl.iso(ahora), obs, pred


def rutas(desde: str | None, hasta: str | None, casos: bool) -> list[Path]:
    todas = sorted(nf.HISTORICO.glob("20*.png"))
    if casos:
        rangos = [(c["desde"], c["hasta"]) for c in json.loads(CASOS.read_text(encoding="utf-8"))["casos"]]
        # 2 h más al final para poder verificar.
        def dentro(n):
            return any(a <= n <= str(int(b) + 20000) for a, b in rangos)
        return [p for p in todas if dentro(p.stem)]
    return [p for p in todas if (desde is None or p.stem >= desde) and (hasta is None or p.stem[:8] <= hasta)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--desde")
    ap.add_argument("--hasta")
    ap.add_argument("--casos", action="store_true")
    ap.add_argument("--atraso", type=float, default=20.0, help="minutos de atraso del radar (SINARAME)")
    ap.add_argument("--salida")
    a = ap.parse_args()
    lista = rutas(a.desde, a.hasta, a.casos)
    if not lista:
        print("No hay imágenes en ese rango.")
        return 1
    with ProcessPoolExecutor() as ex:
        filas = [f for f in ex.map(una_imagen, [(str(p), a.atraso) for p in lista], chunksize=8) if f]
    pl.PENDIENTES_MAX = 10 ** 9
    pl.ERRORES_MAX = 10 ** 9
    observado = {t: obs for t, _, obs, _ in filas}
    pendientes: list[dict] = []
    estados: dict[str, int] = {}
    for t, ahora, _, pred in filas:
        pendientes = pl.registrar(pendientes, pred, pl.parse_utc(ahora))
        for p in pred.values():
            estados[p["estado"]] = estados.get(p["estado"], 0) + 1
    # Se verifican todas juntas, con todas las imágenes del rango.
    ultima = max(pl.parse_utc(t) for t in observado)
    _, acum, hechas = pl.verificar(pendientes, observado, {}, ultima)
    # Falsas alarmas según a cuántos minutos se anunció la llegada.
    plazo = {(p["loc"], p["radar_utc"]): (pl.parse_utc(p["llegada_radar_utc"]) - pl.parse_utc(p["radar_utc"])
                                          ).total_seconds() / 60.0 - a.atraso
             for p in pendientes if p.get("llegada_radar_utc")}
    por_plazo: dict[str, dict[str, list[int]]] = {}
    for h in hechas:
        m = plazo.get((h["loc"], h["radar_utc"]))
        if m is None:
            continue
        tramo = "0-30" if m < 30 else "30-60" if m < 60 else "60-120"
        par = por_plazo.setdefault(h["tipo"], {}).setdefault(tramo, [0, 0])
        par[0 if h["llego_utc"] else 1] += 1
    res_plazo = {t: {k: {"aciertos": x, "falsas": y, "falsas_pct": round(100.0 * y / (x + y), 1)}
                     for k, (x, y) in sorted(d.items())} for t, d in por_plazo.items()}
    res = {"por_plazo_min": res_plazo, "imagenes": len(filas), "atraso_min": a.atraso, "frases": estados,
           "resumen": pl.resumen(acum), "ajuste_que_tomaria": pl.ajustar(acum)}
    ant = (acum.get("tormenta_sin_confirmar") or {}).get("anticipacion_min") or []
    if ant:
        res["anticipacion_tormenta"] = {f">= {m} min": round(100.0 * sum(x >= m for x in ant) / len(ant), 1)
                                        for m in (0, 10, 20, 30)}
    for tipo, r in res["resumen"].items():
        print(f"{tipo:24s} aciertos={r['aciertos']:5d} falsas={r['falsas_alarmas']:5d} "
              f"sin_aviso={r['sin_aviso']:5d} falsas%={r['falsas_alarmas_pct']} "
              f"error_med={r['error_mediano_min']} anticipación_med={r['anticipacion_mediana_min']}")
    print("Ajuste:", json.dumps(res["ajuste_que_tomaria"], ensure_ascii=False))
    if "anticipacion_tormenta" in res:
        print("Anticipación de las tormentas que llegaron:", res["anticipacion_tormenta"])
    print("Frases:", estados)
    for tipo, d in res_plazo.items():
        print(f"{tipo} por plazo:", json.dumps(d, ensure_ascii=False))
    if a.salida:
        Path(a.salida).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
