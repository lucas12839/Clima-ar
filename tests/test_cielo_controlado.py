"""El cielo del modelo no puede decir "Lluvia" si no llueve (30/11/2026).

La página decía "Lluvia" en Bahía con 0,0 mm medidos y sin ecos de radar: el
código del tiempo del modelo europeo daba llovizna. Ahora lo controlan el
pluviómetro y el radar sobre la localidad."""
import json
import os

import pytest

os.environ.setdefault("CLIMAAR_REMOTE_DATA_ENABLED", "0")
import app  # noqa: E402


def con_decision(tmp_path, monkeypatch, fenomenos):
    f = tmp_path / "resultado_final.json"
    f.write_text(json.dumps({"tipo_tiempo": {"localidades": {"bb": {"fenomenos": fenomenos}}}}))
    monkeypatch.setattr(app, "DECISION_FILE", f)


@pytest.mark.parametrize("fen,codigo,lluvia,medida,esperado", [
    ({}, 51, 0.0, True, None),                         # llovizna del modelo, 0 mm y radar limpio: no
    ({}, 51, 0.0, False, 51),                          # sin pluviómetro fresco: queda el modelo
    ({"lluvia": {"grado": 1}}, 51, 0.0, True, 51),     # el radar ve lluvia: queda
    ({}, 61, 0.4, True, 61),                           # el pluviómetro mide lluvia: queda
    ({}, 95, 0.0, True, None),                         # tormenta sin rayos ni radar ni lluvia: no
    ({"electrica": {"grado": 1}}, 95, 0.0, True, 95),  # con rayos: queda tormenta
    ({}, 95, 2.0, True, 61),                           # lluvia medida sin rayos: lluvia, no tormenta
    ({}, 3, 0.0, True, 3),                             # nublado: no se toca
    ({}, 73, 0.0, True, 73),                           # nieve: no se toca
    ({}, None, 0.0, True, None),
    # 30/11/2026 noche: el modelo decía nublado y llovía 14 mm.
    ({}, 3, 13.9, True, 65),                           # lluvia fuerte medida
    ({}, 3, 2.8, True, 63),                            # moderada
    ({}, 3, 0.6, True, 61),                            # débil
    ({"lluvia": {"grado": 2}}, 2, 0.0, False, 63),     # sin pluviómetro, el radar ve lluvia
    ({"electrica": {"grado": 1}}, 3, 2.0, True, 95),   # lluvia con rayos: tormenta
    ({}, 3, 0.4, False, 3),                            # lluvia de pluviómetro no fresco: no cuenta
])
def test_cielo_controlado(tmp_path, monkeypatch, fen, codigo, lluvia, medida, esperado):
    con_decision(tmp_path, monkeypatch, fen)
    assert app._cielo_controlado(codigo, "bb", lluvia, medida) == esperado
