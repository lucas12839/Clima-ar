"""30/11/2026: acumulado de hoy del pluviómetro por localidad."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

from scripts.estaciones import senales_superficie as ss

AHORA = datetime(2026, 12, 1, 2, 0, tzinfo=timezone.utc)   # 23:00 del 30/11 en Argentina


def fila(utc, mm):
    return {"utc": utc.isoformat(), "lluvia_dia": mm}


def test_lluvia_hoy_toma_la_ultima_lectura_del_dia():
    serie = [fila(AHORA - timedelta(minutes=30), 10.0), fila(AHORA - timedelta(minutes=5), 14.2)]
    assert ss.lluvia_hoy(serie, AHORA) == 14.2


def test_lluvia_hoy_despues_de_medianoche_arranca_en_cero():
    # Última lectura de ayer (hora local) y hace menos de 3 h: hoy todavía 0.
    ahora = datetime(2026, 12, 1, 3, 30, tzinfo=timezone.utc)   # 00:30 local
    serie = [fila(datetime(2026, 12, 1, 2, 50, tzinfo=timezone.utc), 14.2)]
    assert ss.lluvia_hoy(serie, ahora) == 0.0
    # Lectura muy vieja: no se sabe.
    assert ss.lluvia_hoy(serie, ahora + timedelta(hours=5)) is None


def test_resumir_da_el_maximo_y_la_estacion():
    est = [{"nombre": "A", "lluvia_hoy_mm": 3.0, "frente_de_rafagas": False},
           {"nombre": "B (CWOP)", "lluvia_hoy_mm": 9.5, "frente_de_rafagas": False},
           {"nombre": "C", "lluvia_hoy_mm": None, "frente_de_rafagas": False}]
    r = ss.resumir(est)
    assert r["lluvia_hoy_mm"] == 9.5 and r["lluvia_hoy_estacion"] == "B (CWOP)"


def test_api_pluviometro(tmp_path, monkeypatch):
    import app

    d = tmp_path / "estaciones"
    d.mkdir()
    (d / "senales_superficie.json").write_text(json.dumps({
        "generado_utc": datetime.now(timezone.utc).isoformat(),
        "localidades": {"bahia_blanca": {"lluvia_hoy_mm": 14.2, "lluvia_hoy_estacion": "GRUMBEIN"}}}),
        encoding="utf-8")
    monkeypatch.setattr(app, "IA_DIR", tmp_path)
    assert app._pluviometro_por_localidad() == {"bahia_blanca": {"hoy_mm": 14.2, "estacion": "GRUMBEIN"}}
