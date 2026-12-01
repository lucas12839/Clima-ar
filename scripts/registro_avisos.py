#!/usr/bin/env python3
"""Registro de los avisos de llegada que se ven en la página (plan 2, bloque 2).

En cada ciclo guarda, por localidad, lo que la página muestra sobre lo que se
acerca, con la hora en que se pudo ver (el final del ciclo, no la hora del
radar). El medidor de anticipación (herramientas/medidor_anticipacion.py
--vivo) lo compara después con lo que llegó de verdad.

- frase "¿se acerca algo?" (data/ia/prediccion_localidad.json): estado y hora
  de llegada pronosticada (llegada_utc);
- cuenta regresiva de tormenta (data/radar/nowcast_flujo.json, llegada.eta_min
  desde la hora del radar).

Escribe data/ia/medidor/avisos/AAAA-MM.jsonl (un renglón compacto por ciclo,
nunca dos para la misma imagen de radar). En paralelo: nunca corta el ciclo.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
PRED = BASE / "data" / "ia" / "prediccion_localidad.json"
FLUJO = BASE / "data" / "radar" / "nowcast_flujo.json"
CARPETA = BASE / "data" / "ia" / "medidor" / "avisos"


def _leer(p: Path) -> dict:
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _parse(t):
    try:
        return datetime.fromisoformat(str(t).replace("Z", "+00:00")).astimezone(timezone.utc)
    except ValueError:
        return None


def renglon(ahora: datetime, pred: dict, flujo: dict) -> dict | None:
    radar = pred.get("radar_timestamp") or flujo.get("radar_timestamp")
    if not radar:
        return None
    locs: dict[str, dict] = {}
    for k, v in (pred.get("localidades") or {}).items():
        if isinstance(v, dict) and v.get("estado"):
            locs.setdefault(k, {})["frase"] = [v.get("estado"), v.get("llegada_utc")]
    r_dt = _parse(flujo.get("radar_timestamp"))
    for k, v in (flujo.get("localidades") or {}).items():
        eta = ((v or {}).get("llegada") or {}).get("eta_min")
        if r_dt is not None and isinstance(eta, (int, float)):
            locs.setdefault(k, {})["cuenta"] = (r_dt + timedelta(minutes=float(eta))).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {"visible_utc": ahora.strftime("%Y-%m-%dT%H:%M:%SZ"), "radar_utc": str(radar), "loc": locs}


def guardar(r: dict, carpeta: Path = CARPETA) -> Path:
    carpeta.mkdir(parents=True, exist_ok=True)
    path = carpeta / f"{r['visible_utc'][:7]}.jsonl"
    if path.exists():
        # Una sola vez por imagen de radar (un ciclo repetido no duplica avisos).
        for linea in path.read_text(encoding="utf-8").splitlines()[-30:]:
            try:
                if json.loads(linea).get("radar_utc") == r["radar_utc"]:
                    return path
            except ValueError:
                continue
    with path.open("a", encoding="utf-8") as h:
        h.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    return path


def main() -> int:
    try:
        r = renglon(datetime.now(timezone.utc), _leer(PRED), _leer(FLUJO))
        if r is None:
            print("Registro de avisos: sin imagen de radar, nada que guardar.")
            return 0
        print(f"Registro de avisos: {len(r['loc'])} localidades -> {guardar(r)}")
    except Exception as exc:  # nunca corta el ciclo
        print(f"AVISO: registro de avisos no disponible: {type(exc).__name__}: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
