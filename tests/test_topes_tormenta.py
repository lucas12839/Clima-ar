"""Altura y temperatura del tope de cada tormenta (GOES-19) en la lista de la página (02/12/2026)."""
import app

FRAME = "2026-11-28T20:40:00Z"


def _goes(frame, alt_estado="ok"):
    return {"por_tormenta": {"frame_radar_utc": frame, "tormentas": [
        {"track_id": 77, "altura_topes": {"estado": alt_estado, "max_km": 11.29,
                                          "sincronizacion": {"hora_satelite_utc": "2026-11-28T20:39:52Z"}},
         "c13": {"estado": "ok", "min_c": -58.4, "enfriamiento_c_10min": 4.2, "sincronizacion": {"hora_satelite_utc": "2026-11-28T20:39:52Z"}}},
        {"track_id": 78, "altura_topes": {"estado": "sin_pixeles"}, "c13": {"estado": "no_usado"}}]}}


def test_tope_de_la_misma_imagen(monkeypatch):
    monkeypatch.setattr(app, "read_json", lambda p: _goes(FRAME))
    t = app._topes_por_track(FRAME)
    assert t["77"]["altura_km"] == 11.3 and t["77"]["temperatura_c"] == -58.4
    assert t["77"]["hora_utc"] == "2026-11-28T20:39:52Z" and "78" not in t
    assert t["77"]["enfriamiento_c_10min"] == 4.2


def test_satelite_de_otra_imagen_no_se_muestra(monkeypatch):
    monkeypatch.setattr(app, "read_json", lambda p: _goes("2026-11-28T20:30:00Z"))
    assert app._topes_por_track(FRAME) == {}
    assert app._topes_por_track(None) == {}


def test_sin_altura_queda_la_temperatura(monkeypatch):
    monkeypatch.setattr(app, "read_json", lambda p: _goes(FRAME, "sin_pixeles"))
    t = app._topes_por_track(FRAME)
    assert t["77"]["altura_km"] is None and t["77"]["temperatura_c"] == -58.4
