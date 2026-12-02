"""Cruz del satélite: temperatura MEDIDA del tope en un punto (plan 2, 02/12/2026)."""
import numpy as np

import app
import satelite_visual as sv

LAT_R, LON_R = -38.7342, -62.1654


def _dominio_falso(tope_c: float):
    """Grilla de GOES de ~2 km con una nube fría (tope_c) a 50 km al norte del radar y suelo a 18 °C."""
    lat = np.linspace(-41.2, -36.2, 260)
    lon = np.linspace(-65.3, -59.0, 260)
    lon2, lat2 = np.meshgrid(lon, lat)
    t = np.full(lat2.shape, 18.0 + 273.15, np.float32)
    nube = (np.hypot((lat2 - (LAT_R + 0.45)) * 110.6, (lon2 - LON_R) * 86.9) < 15.0)
    t[nube] = tope_c + 273.15
    return {"latitude": lat2, "longitude": lon2, "datos": {"CMI": t}}


def _preparar(monkeypatch, frames):
    """frames: {clave: tope_c}; simula que llegan imágenes nuevas con el tiempo."""
    lista = [{"clave": k, "hora_utc": f"2026-12-02T{k[8:10]}:{k[10:12]}:00Z", "url": k} for k in frames]
    monkeypatch.setattr(app, "_satelite_lista", lambda: lista)
    import goes19.geospatial as gs
    monkeypatch.setattr(gs, "prepare_goes_domain_multi", lambda url, v, radio_km: _dominio_falso(frames[url]))
    app._SAT_IMG.clear()
    app._SAT_TEMP.clear()


def test_tipo_de_tope():
    assert "despejado" in sv.tipo_de_tope(15.0)
    assert sv.tipo_de_tope(-5.0) == "nube baja"
    assert "puede ser tormenta" in sv.tipo_de_tope(-55.0)
    assert "profunda" in sv.tipo_de_tope(-70.0)


def test_la_cruz_lee_el_dato_medido_de_cada_imagen(monkeypatch):
    _preparar(monkeypatch, {"202612021800": -55.0, "202612021810": -68.0})
    # La nube está a ~50 km al norte; la paralaje la corre unos km: se busca el más frío cerca.
    centro = (LAT_R + 0.45, LON_R)
    r1 = app.satelite_tope("202612021800", *centro)
    assert r1["dentro"] and r1["hora_utc"] == "2026-12-02T18:00:00Z"
    assert r1["temperatura_c"] is not None
    # En el centro de la nube (15 km de radio) la corrección de paralaje deja el tope frío.
    assert r1["temperatura_c"] <= -50.0 and "puede ser tormenta" in r1["tipo"]
    # La imagen siguiente es otra medición: la nube se enfrió.
    r2 = app.satelite_tope("202612021810", *centro)
    assert r2["temperatura_c"] <= -65.0 and r2["hora_utc"].endswith("18:10:00Z")
    # Lejos de la nube se mide el suelo (despejado).
    r3 = app.satelite_tope("202612021800", LAT_R - 1.0, LON_R)
    assert r3["temperatura_c"] > 10.0 and "despejado" in r3["tipo"]
    # Fuera de los 240 km no se informa.
    assert app.satelite_tope("202612021800", -34.6, -58.4)["dentro"] is False


def test_con_el_tiempo_la_memoria_no_crece_y_las_imagenes_viejas_se_van(monkeypatch):
    frames = {f"2026120218{m:02d}": -40.0 - m for m in range(0, 60, 10)}
    frames.update({f"2026120219{m:02d}": -40.0 for m in range(0, 60, 10)})
    frames.update({f"2026120220{m:02d}": -40.0 for m in range(0, 60, 10)})
    _preparar(monkeypatch, frames)
    for k in frames:
        assert app.satelite_tope(k, LAT_R + 0.45, LON_R)["temperatura_c"] is not None
    assert len(app._SAT_TEMP) <= app.SATELITE_IMAGENES * 2
    assert len(app._SAT_IMG) <= app.SATELITE_IMAGENES * 2
    assert app._SAT_TEMP[next(reversed(app._SAT_TEMP))].dtype == np.float16


def test_pedidos_invalidos_o_imagen_que_ya_no_esta(monkeypatch):
    _preparar(monkeypatch, {"202612021800": -55.0})
    assert app.satelite_tope("abc", LAT_R, LON_R).status_code == 400
    assert app.satelite_tope("202612021800", 95.0, LON_R).status_code == 400
    assert app.satelite_tope("202612020000", LAT_R, LON_R).status_code == 404
