import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def ciclo_a_medias() -> str | None:
    """Las pruebas que usan los datos reales de data/ necesitan un ciclo completo.

    Los bots publican el radar y después la IA: si se descarga el repositorio
    justo en el medio, el radar es de una imagen y la IA de la anterior, y la
    validación de integridad (correctamente) falla. 30/11/2026: esas pruebas
    fallaban según la hora de la descarga. Devuelve el motivo para saltearlas
    o None si el ciclo está completo."""
    import json

    try:
        radar = (ROOT / "data/radar/radar_timestamp.txt").read_text(encoding="utf-8").strip()
        nc = json.loads((ROOT / "data/radar/radar_nowcast.json").read_text(encoding="utf-8"))
        ia = json.loads((ROOT / "data/ia/salud_cadena.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "faltan datos de un ciclo"

    def corto(t):
        return str(t or "")[:16].replace("Z", "")

    if corto(nc.get("actualizado")) != corto(radar):
        return f"datos a medio ciclo: radar {radar}, nowcast {nc.get('actualizado')}"
    if corto(ia.get("frame_revisado")) != corto(radar):
        return f"datos a medio ciclo: radar {radar}, salud {ia.get('frame_revisado')}"
    return None


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _validacion_estaciones_aislada(tmp_path, monkeypatch):
    """La validación de estaciones (01/12/2026) lee su estado de data/: en las pruebas,
    un estado vacío propio, para que no dependan de lo que midieron los bots."""
    import importlib
    for nombre in ("scripts.estaciones.validacion_estaciones", "validacion_estaciones"):
        try:
            mod = importlib.import_module(nombre)
        except ImportError:
            continue
        monkeypatch.setattr(mod, "ESTADO", tmp_path / "validacion_estaciones.json")
