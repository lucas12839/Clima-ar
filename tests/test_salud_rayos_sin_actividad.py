"""Sin rayos en la zona no es una fuente caída (01/12/2026)."""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import salud_cadena as sc  # noqa: E402


def _armar(tmp_path, monkeypatch, status, actualizado):
    (tmp_path / "goes19").mkdir(parents=True)
    (tmp_path / "goes19/goes19_state.json").write_text(json.dumps({"glm": {"status": status}}))
    (tmp_path / "goes19/rayos_mapa.json").write_text(json.dumps({"actualizado_utc": actualizado, "rayos": []}))
    monkeypatch.setattr(sc, "DATA", tmp_path)


def test_sin_actividad_sirve(tmp_path, monkeypatch):
    _armar(tmp_path, monkeypatch, "sin_actividad", "2026-12-01T17:51:00Z")
    f = sc.estado_fuentes(datetime(2026, 12, 1, 17, 55, tzinfo=timezone.utc))
    assert f["Rayos GOES-19"]["sirve"] is True


def test_error_no_sirve(tmp_path, monkeypatch):
    _armar(tmp_path, monkeypatch, "error", "2026-12-01T17:51:00Z")
    f = sc.estado_fuentes(datetime(2026, 12, 1, 17, 55, tzinfo=timezone.utc))
    assert f["Rayos GOES-19"]["sirve"] is False
