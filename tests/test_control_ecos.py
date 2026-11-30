"""Bloque 1 (30/11/2026): control de calidad de cada eco del radar."""
import json
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("CLIMAAR_REMOTE_DATA_ENABLED", "0")
RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts"))
import procesador_radar as pr  # noqa: E402


def _caso():
    niv = np.zeros((512, 512), np.uint8)
    dbz = np.full((512, 512), np.nan, np.float32)
    # Eco falso: 50 dBZ con borde débil, cielo despejado encima.
    niv[100:120, 100:120] = 5
    dbz[100:120, 100:120] = 50.0
    niv[98:100, 100:120] = 2
    dbz[98:100, 100:120] = 12.0
    # Tormenta real: 50 dBZ con tope frío.
    niv[300:320, 300:320] = 5
    dbz[300:320, 300:320] = 50.0
    # Llovizna de nube baja tibia (15 dBZ): no se toca.
    niv[400:410, 400:410] = 2
    dbz[400:410, 400:410] = 15.0
    frio = np.full((512, 512), 8.0, np.float32)      # +8 °C: suelo
    frio[290:330, 290:330] = -45.0
    return niv, dbz, frio


def test_sin_nube_se_descarta_y_lo_real_no():
    niv, dbz, frio = _caso()
    limpia, quitado, info = pr.control_ecos_sin_nube(niv, dbz, frio=frio, rayos=np.zeros_like(niv, bool))
    assert info["satelite"] and info["pixeles_sin_nube_descartados"] > 0
    assert limpia[100:120, 100:120].max() == 0 and limpia[98:100, 100:120].max() == 0   # con su borde débil
    assert (limpia[300:320, 300:320] == 5).all()                                          # tormenta real intacta
    assert (limpia[400:410, 400:410] == 2).all()                                          # llovizna intacta


def test_con_rayos_no_se_descarta_aunque_el_tope_sea_tibio():
    niv, dbz, frio = _caso()
    rayos = np.zeros_like(niv, bool)
    rayos[90:130, 90:130] = True
    limpia, _, _ = pr.control_ecos_sin_nube(niv, dbz, frio=frio, rayos=rayos)
    assert (limpia[100:120, 100:120] == 5).all()


def test_sin_satelite_no_se_descarta_nada(monkeypatch):
    niv, dbz, _ = _caso()
    monkeypatch.setattr(pr, "_tope_mas_frio_cerca", lambda *a, **k: None)
    monkeypatch.setattr(pr, "_rayos_cerca", lambda *a, **k: None)
    limpia, quitado, info = pr.control_ecos_sin_nube(niv, dbz)
    assert not info["satelite"] and not quitado.any() and (limpia == niv).all()


def test_referencia_de_actual_png(tmp_path, monkeypatch):
    """actual.png no tiene la hora en el nombre: se usa radar_timestamp.txt.
    Antes daba None y el satélite nunca se usaba en producción."""
    (tmp_path / "radar_timestamp.txt").write_text("2026-11-26T04:10:00+00:00")
    monkeypatch.setattr(pr, "BASE", tmp_path)
    ref = pr._referencia(tmp_path / "actual.png")
    assert ref is not None and ref.hour == 4 and ref.minute == 10
    assert pr._referencia(tmp_path / "20261126042000.png").minute == 20


def test_textura_de_eco_salpicado():
    rng = np.random.default_rng(1)
    dbz = np.full((512, 512), np.nan, np.float32)
    sal = rng.random((19, 19)) < 0.35
    dbz[290:309, 290:309] = np.where(sal, rng.uniform(10, 60, (19, 19)), np.nan)
    t = pr.textura_nucleo({"x": 299, "y": 299}, dbz, hora_local=2)
    assert len(t["indicios"]) >= 4
    liso = np.full((512, 512), np.nan, np.float32)
    liso[100:140, 100:140] = 45.0
    t2 = pr.textura_nucleo({"x": 120, "y": 120}, liso, hora_local=16)
    assert t2["indicios"] == []


def test_descartados_ida_y_vuelta(tmp_path):
    m = np.zeros((512, 512), bool)
    m[10:20, 30:40] = True
    ruta = tmp_path / "20261126041000.png"
    destino = tmp_path / "d.json"
    pr.guardar_descartados(m, ruta_actual=ruta, path=destino)
    leida = pr.leer_descartados("20261126041000", path=destino)
    assert leida is not None and (leida == m).all()
    # Más de 3 h después, la vieja se va.
    pr.guardar_descartados(m, ruta_actual=tmp_path / "20261126080000.png", path=destino)
    assert pr.leer_descartados("20261126041000", path=destino) is None
    assert json.loads(destino.read_text())["forma"] == [512, 512]


def test_tormenta_entera_sobre_la_mascara_con_nube_de_tormenta(monkeypatch):
    actual = np.zeros((512, 512), np.uint8)
    mascara = np.zeros((512, 512), bool)
    mascara[200:240, 200:240] = True
    actual[210:230, 210:230] = 5           # toda adentro de la máscara: sin apoyo afuera
    frio = np.full((512, 512), 10.0, np.float32)
    monkeypatch.setattr(pr, "_tope_mas_frio_cerca", lambda *a, **k: frio)
    assert not pr._apoyo_tormenta_real(actual, mascara)[220, 220]
    frio[190:250, 190:250] = -45.0
    assert pr._apoyo_tormenta_real(actual, mascara)[220, 220]


def test_borde_de_tormenta_real_lejos_de_la_nube_fria_no_se_corta():
    niv = np.zeros((512, 512), np.uint8)
    dbz = np.full((512, 512), np.nan, np.float32)
    niv[200:260, 200:220] = 5            # mancha larga (55 km)
    dbz[200:260, 200:220] = 50.0
    frio = np.full((512, 512), 8.0, np.float32)
    frio[195:215, 195:225] = -30.0       # nube de tormenta solo en una punta
    limpia, quitado, _ = pr.control_ecos_sin_nube(niv, dbz, frio=frio, rayos=np.zeros_like(niv, bool))
    assert not quitado.any() and (limpia[200:260, 200:220] == 5).all()


def test_sin_satelite_el_mapa_suma_la_mascara_fija(tmp_path):
    m = np.zeros((512, 512), bool)
    destino = tmp_path / "d.json"
    pr.guardar_descartados(m, ruta_actual=tmp_path / "20261126041000.png", path=destino, con_satelite=False)
    fija = pr.cargar_mascara_clutter((512, 512))
    leida = pr.leer_descartados("20261126041000", path=destino)
    assert fija is not None and (leida == fija).all()
    pr.guardar_descartados(m, ruta_actual=tmp_path / "20261126042000.png", path=destino, con_satelite=True)
    assert not pr.leer_descartados("20261126042000", path=destino).any()
