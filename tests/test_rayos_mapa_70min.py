"""01/12/2026: la animación del satélite se quedaba sin rayos con tormentas
activas (se guardaban solo los 4000 más nuevos = 27 de los 70 min)."""
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from goes19 import state as st  # noqa: E402


def _correr(tmp_path, tasa_min, horas=2):
    random.seed(7)
    t0 = 1796000000
    stream = [[-38.7 + random.uniform(-1.5, 1.5), -62.2 + random.uniform(-1.8, 1.8), t0 + m * 60 + random.randint(0, 59)]
              for m in range(horas * 60) for _ in range(tasa_min)]
    dest = tmp_path / f"r{tasa_min}.json"
    fin = t0
    for c in range(1, horas * 6 + 1):
        fin = t0 + c * 600
        nuevos = [r for r in stream if fin - 1200 <= r[2] < fin]   # ventana de 20 min, como glm_ventana
        st.guardar_rayos_mapa(nuevos, datetime.fromtimestamp(fin + 90, timezone.utc), dest)
    guardados = json.loads(dest.read_text())["rayos"]
    ahora = fin + 90
    reales = sum(1 for r in stream if ahora - 70 * 60 <= r[2] < fin)
    contados = sum(r[3] if len(r) > 3 else 1 for r in guardados)
    cubre = (ahora - min(r[2] for r in guardados)) / 60
    return reales, contados, cubre, dest.stat().st_size


def test_pocos_rayos_quedan_sueltos(tmp_path):
    reales, contados, cubre, _ = _correr(tmp_path, 5)
    assert contados == reales and cubre >= 69


def test_muchos_rayos_cubren_70_min_sin_inflar(tmp_path):
    for tasa in (160, 400):
        reales, contados, cubre, tam = _correr(tmp_path, tasa)
        assert cubre >= 69, tasa
        assert contados <= reales and contados >= 0.99 * reales, (tasa, contados, reales)
        assert tam < 800 * 1024


def test_mismo_rayo_en_dos_ciclos_cuenta_uno(tmp_path):
    dest = tmp_path / "r.json"
    ahora = datetime(2026, 12, 1, 3, 0, tzinfo=timezone.utc)
    t = int(ahora.timestamp()) - 300
    st.guardar_rayos_mapa([[-38.7, -62.2, t]], ahora, dest)
    st.guardar_rayos_mapa([[-38.7, -62.2, t]], ahora, dest)
    assert json.loads(dest.read_text())["rayos"] == [[-38.7, -62.2, t]]
