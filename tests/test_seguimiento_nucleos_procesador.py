"""01/12/2026: el seguimiento usa los núcleos del procesador para la imagen actual."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone


def test_seguimiento_usa_los_nucleos_del_procesador(tmp_path):
    import seguimiento_temporal as st

    radar = datetime(2026, 12, 1, 0, 50, tzinfo=timezone.utc)
    f = tmp_path / "resultado_procesamiento.json"
    nucleos = [{"x": 10, "y": 20, "pixeles": 50, "intensidad": 5, "estado": "DINAMICO", "confianza": 0.8},
               {"x": 30, "y": 40, "pixeles": 60, "intensidad": 6, "estado": "DINAMICO", "confianza": 0.7}]
    f.write_text(json.dumps({"radar_timestamp": radar.isoformat(), "nucleos": nucleos}), encoding="utf-8")
    salida = st.nucleos_del_procesador(radar, f)
    assert len(salida) == 2 and salida[1]["x"] == 30
    # Si el resultado es de otra imagen, no se usa (se vuelve a detectar).
    assert st.nucleos_del_procesador(radar + timedelta(minutes=10), f) is None
    f.write_text(json.dumps({"nucleos": nucleos}), encoding="utf-8")
    assert st.nucleos_del_procesador(radar, f) is None
