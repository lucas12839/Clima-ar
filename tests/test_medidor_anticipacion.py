"""Bloque 2 del plan 2: medidor de anticipación real y registro de avisos."""
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
for p in (BASE, BASE / "scripts", BASE / "herramientas"):
    sys.path.insert(0, str(p))

import medidor_anticipacion as med  # noqa: E402
import registro_avisos as reg  # noqa: E402

T0 = datetime(2026, 11, 13, 18, 0, tzinfo=timezone.utc)
LOCS = [{"id": "a"}]


def _serie(valores):
    return [(T0 + timedelta(minutes=10 * i), {"a": v}, {}) for i, v in enumerate(valores)]


def test_llegada_solo_despues_de_una_hora_seca():
    serie = [(t, o["a"]) for t, o, _ in _serie([0, 0, 0, 0, 0, 0, 0, 30, 30, 0, 30])]
    assert med.eventos(serie, 26.19) == [T0 + timedelta(minutes=70)]   # el 30 del final no: no hubo 60 min secos


def test_hueco_de_imagenes_no_inventa_llegada():
    serie = [(T0, 0.0), (T0 + timedelta(minutes=10), 0.0), (T0 + timedelta(minutes=80), 0.0),
             (T0 + timedelta(minutes=90), 30.0)]
    assert med.eventos(serie, 26.19) == []          # 70 min sin imágenes: no se sabe si estaba seco


def test_anticipacion_contada_desde_que_se_vio_y_falsa_alarma():
    res = _serie([0] * 7 + [30, 30])
    T = T0 + timedelta(minutes=70)
    avisos = {("tormenta", "a"): [
        # aviso de las 18:20, visible 18:40, apunta a 19:10 -> 30 min antes
        (T0 + timedelta(minutes=20), T0 + timedelta(minutes=40), T),
    ], ("lluvia", "a"): [
        # aviso que nunca se cumple (no hay llegada de lluvia en el rango)
        (T0, T0 + timedelta(minutes=20), T0 + timedelta(minutes=30)),
    ]}
    r = med.medir([(t, o, a) for t, o, a in res], avisos, LOCS)["por_tipo"]
    assert r["tormenta"]["avisadas_a_tiempo"] == 1 and r["tormenta"]["anticipacion_mediana_min"] == 30.0
    assert r["tormenta"]["falsas_alarmas"] == 0
    assert r["lluvia"]["falsas_alarmas"] == 1


def test_aviso_visto_despues_de_la_llegada_es_tarde():
    res = _serie([0] * 7 + [30])
    T = T0 + timedelta(minutes=70)
    avisos = {("tormenta", "a"): [(T0 + timedelta(minutes=60), T0 + timedelta(minutes=80), T)]}
    r = med.medir(res, avisos, LOCS)["por_tipo"]["tormenta"]
    assert r["avisadas_tarde"] == 1 and r["avisadas_a_tiempo"] == 0


def test_registro_una_vez_por_imagen(tmp_path):
    pred = {"radar_timestamp": "2026-12-01T04:20:00Z",
            "localidades": {"a": {"estado": "tormenta", "llegada_utc": "2026-12-01T05:10:00Z"}}}
    flujo = {"radar_timestamp": "2026-12-01T04:20:00+00:00",
             "localidades": {"a": {"llegada": {"eta_min": 25}}}}
    r = reg.renglon(datetime(2026, 12, 1, 4, 41, tzinfo=timezone.utc), pred, flujo)
    assert r["loc"]["a"] == {"frase": ["tormenta", "2026-12-01T05:10:00Z"], "cuenta": "2026-12-01T04:45:00Z"}
    p = reg.guardar(r, tmp_path)
    reg.guardar(r, tmp_path)
    assert len(p.read_text().splitlines()) == 1
    assert reg.renglon(datetime.now(timezone.utc), {}, {}) is None


def test_vivo_lee_el_registro(tmp_path, monkeypatch):
    monkeypatch.setattr(med, "AVISOS_VIVO", tmp_path)
    (tmp_path / "2026-12.jsonl").write_text(json.dumps(
        {"visible_utc": "2026-12-01T04:41:00Z", "radar_utc": "2026-12-01T04:20:00Z",
         "loc": {"a": {"frase": ["lluvia", "2026-12-01T05:00:00Z"], "cuenta": "2026-12-01T04:45:00Z"}}}) + "\n")
    frase = med.avisos_en_vivo("frase")
    cuenta = med.avisos_en_vivo("cuenta")
    assert list(frase) == [("lluvia", "a")] and frase[("lluvia", "a")][0][1].minute == 41
    assert list(cuenta) == [("tormenta", "a")]
