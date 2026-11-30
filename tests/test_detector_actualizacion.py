"""30/11/2026: el estado de la actualización automática del VPS se publica al fallar y al arreglarse."""


def test_aviso_de_actualizacion_se_publica_al_fallar_y_al_arreglarse():
    from scripts.detector_sinarame import cambio_estado_actualizacion as c

    assert c("2026-11-30T14:40:00Z", None) is True      # falló: se publica enseguida
    assert c("2026-11-30T14:40:00Z", "2026-11-30T14:40:00Z") is False
    assert c(None, "2026-11-30T14:40:00Z") is True      # se arregló: también enseguida
    assert c(None, None) is False
