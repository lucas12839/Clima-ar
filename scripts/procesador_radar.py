import json
import math
import tempfile
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
from PIL import Image
from scipy import ndimage

try:
    from decodificador_rma10_dbz import validar_paleta, indice_a_dbz
except ImportError:
    validar_paleta = None
    indice_a_dbz = None

BASE = Path("data/radar")
ACTUAL = BASE / "actual.png"
MASCARA = BASE / "mascara_ecos_estaticos.png"
MASCARA_JSON = BASE / "mascara_ecos_estaticos.json"
MASCARA_CLUTTER = Path(__file__).resolve().parents[1] / "config" / "clutter_rma10.png"
SALIDA = BASE / "resultado_procesamiento.json"

# ============================================================
# BLOQUE 1 - LIMPIEZA Y DETECCION OPERATIVA RMA10
# ============================================================

INTENSIDAD_MINIMA = 3
MIN_AREA_NUCLEO = 20
MIN_AREA_NUCLEO_MODERADO = 35
MIN_AREA_CELDA_GRANDE = 120
UMBRAL_REGION_GRANDE = 1500
DISTANCIA_MIN_SEMILLAS = 24
CIERRE_ECOS_ITERACIONES = 1

NIVELES = {
    0: "SIN_ECO",
    1: "DEBIL",
    2: "DEBIL",
    3: "MODERADO",
    4: "MODERADO",
    5: "FUERTE",
    6: "INTENSO",
}

TEMPORAL_MAX_FRAMES = 3
TEMPORAL_MAX_GAP_MINUTOS = 60.0
TEMPORAL_DELTA_INTENSIDAD = 2
TEMPORAL_NUEVO_ECO_MIN_FRAMES = 2
# Falsos ecos (revisión 24/11/2026). Píxeles (~0,9 km² c/u) de la misma
# área de lluvia que tienen que estar afuera de la máscara para aceptar un
# cambio adentro; nivel de esa lluvia cuando el satélite ve nube encima.
APOYO_MIN_PIXELES_FUERA = 15
APOYO_NIVEL_CON_NUBE = 2
SATELITE_TOPE_NUBE_C = -5.0      # igual que corrector_tiempo_real.quitar_ecos_sin_nube
APOYO_TOPE_TORMENTA_C = -30.0    # nube de tormenta: el cambio adentro de la máscara es real
SATELITE_RADIO_KM = 9.0
SATELITE_MAX_DIF_MIN = 12.0
C13_RADAR = Path(tempfile.gettempdir()) / "climaar_c13_radar.npz"

# ------------------------------------------------------------------
# Control de calidad de cada eco (bloque 1 del plan, 30/11/2026).
# La noche del 25 al 26/11 la página mostró 3-4 "tormentas muy fuertes"
# con cielo despejado: propagación anómala (también se ve en SINARAME).
# El satélite guardado para esas celdas marcaba topes de +3 a +10 °C (el
# suelo) con ecos de hasta 73 dBZ. Entre el 20 y el 30/11 hubo 1312 celdas
# así, casi todas de noche. Antes el satélite solo se miraba adentro de la
# máscara de ecos fijos; ahora se mira en todo el radar.
#
# Un eco se descarta solo si se juntan TODAS estas señales (nunca a ciegas):
#   - satélite de la misma hora (±12 min, paralaje corregido) con datos ahí;
#   - ninguna nube más fría que -5 °C a 9 km (cielo despejado o nube baja);
#   - sin rayos a 15 km entre 20 min antes y 10 min después de la imagen;
#   - eco de 20 dBZ o más (la llovizna de nube baja tibia no se toca);
#   - ninguna parte de esa mancha de eco con nube de -20 °C o más fría.
# Una tormenta real siempre tiene nube fría encima: no se tapa.
# Sin satélite no se descarta nada: la textura salpicada, la cercanía al
# radar y la noche solo bajan la confianza del núcleo (ECO_DUDOSO).
ECO_TOPE_TIBIO_C = -5.0
ECO_DBZ_MIN_DESCARTE = 15.57
ECO_TOPE_PROTEGE_C = -20.0       # nube de tormenta en alguna parte de la mancha: se deja entera
ECO_RAYOS_KM = 15.0
ECO_RAYOS_ANTES_MIN = 20.0
ECO_RAYOS_DESPUES_MIN = 10.0
RAYOS_MAPA = BASE.parent / "goes19" / "rayos_mapa.json"
# Lo que se descartó en cada imagen (para que el mapa de la gente muestre lo
# mismo que usa la estructura). Se guardan las últimas 3 horas.
DESCARTADOS = BASE / "ecos_descartados.json"
DESCARTADOS_HORAS = 3.0
# Textura (sin satélite). Medido con las etiquetas del satélite del 20 al
# 30/11 (5054 celdas): con 4 o más indicios cae el 77 % de los falsos y el
# 8 % de los reales, por eso solo baja la confianza y no descarta.
TEXTURA_RADIO_PX = 9
TEXTURA_TDBZ = 30.07  # 60 dBZ² en la escala vieja (01/12/2026)          # diferencia al cuadrado entre píxeles vecinos (dBZ²)
TEXTURA_COBERTURA = 0.60     # fracción del círculo de 8 km con eco
TEXTURA_AISLADOS = 0.04      # fracción de píxeles con eco casi sin vecinos
TEXTURA_DIST_KM = 110.0
TEXTURA_INDICIOS_DUDOSO = 4
CONFIANZA_DUDOSO = 0.5


def cargar_imagen(path):
    if isinstance(path, Image.Image):
        return np.array(path.convert("RGB"))
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No existe: {path}")
    with Image.open(path) as imagen:
        return np.array(imagen.convert("RGB"))


def intensidad_radar(rgb):
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("La imagen radar no tiene formato RGB valido.")

    r = rgb[:, :, 0].astype(np.int16)
    g = rgb[:, :, 1].astype(np.int16)
    b = rgb[:, :, 2].astype(np.int16)
    intensidad = np.zeros(r.shape, dtype=np.uint8)

    intensidad[(b > r + 20) & (b > g + 10)] = 1
    intensidad[(g > r + 15) & (g > b + 10)] = 2
    intensidad[(r > 140) & (g > 100) & (b < 120) & (r > b + 40)] = 3
    intensidad[(r > 170) & (g > 60) & (g < 180) & (b < 100) & (r > g + 25)] = 4
    intensidad[(r > 170) & (g < 90) & (b < 100) & (r > g + 70)] = 5
    intensidad[(r > 150) & (b > 80) & (g < 100) & (r > g + 50)] = 6
    # Blanco = 68 dBZ o más (la parte más alta de la paleta RMA10). Antes no
    # entraba en ninguna regla y quedaba como "sin eco": justo los núcleos
    # más intensos (granizo) desaparecían de la escala (30/11/2026).
    intensidad[(r > 235) & (g > 235) & (b > 235)] = 6
    return intensidad


def cargar_dbz_rma10(path):
    """
    Decodifica el mismo PNG RMA10 usado por el procesador RGB.

    Si la imagen no es una paleta RMA10 validada, devuelve None para
    mantener intacta la cadena operativa RGB.
    """
    if validar_paleta is None or indice_a_dbz is None:
        print("AVISO: decodificador dBZ RMA10 no disponible.")
        return None

    try:
        path = Path(path)
        with Image.open(path) as imagen:
            validar_paleta(imagen)
            transparencia = imagen.info.get("transparency")
            if not isinstance(transparencia, int):
                raise ValueError("No se encontro el indice de transparencia esperado.")

            # Índices de la paleta en orden de filas (igual que getdata, que Pillow quita en 2027).
            indices = np.asarray(imagen, dtype=np.int16).reshape(-1)
            matriz = np.fromiter(
                (
                    np.nan
                    if int(indice) == transparencia
                    else indice_a_dbz(int(indice))
                    for indice in indices
                ),
                dtype=np.float32,
                count=indices.size,
            ).reshape(imagen.size[1], imagen.size[0])

        return matriz
    except Exception as exc:
        print(f"AVISO: no se pudo decodificar dBZ RMA10: {exc}")
        return None


def resumen_dbz(matriz_dbz):
    if matriz_dbz is None:
        return None

    validos = np.isfinite(matriz_dbz)
    if not np.any(validos):
        return None

    valores = matriz_dbz[validos]
    return {
        "pixeles_validos": int(valores.size),
        "min": round(float(np.min(valores)), 3),
        "max": round(float(np.max(valores)), 3),
        "media": round(float(np.mean(valores)), 3),
        "p95": round(float(np.percentile(valores, 95)), 3),
        "p99": round(float(np.percentile(valores, 99)), 3),
    }


def estadisticas_dbz_region(matriz_dbz, region):
    if matriz_dbz is None:
        return None

    try:
        valores = matriz_dbz[region]
        valores = valores[np.isfinite(valores)]
    except (IndexError, TypeError, ValueError):
        return None

    if valores.size == 0:
        return None

    return {
        "min": round(float(np.min(valores)), 3),
        "max": round(float(np.max(valores)), 3),
        "media": round(float(np.mean(valores)), 3),
        "p95": round(float(np.percentile(valores, 95)), 3),
        "p99": round(float(np.percentile(valores, 99)), 3),
        "pixeles": int(valores.size),
    }


def cargar_mascara_clutter(shape):
    """Clutter persistente del RMA10 (píxeles con eco en >30 % de los frames).

    Se genera con: python scripts/nowcast_flujo_optico.py --generar-mascara
    """
    if not MASCARA_CLUTTER.exists():
        return None
    try:
        with Image.open(MASCARA_CLUTTER) as img:
            clutter = np.asarray(img.convert("L")) > 127
        return clutter if clutter.shape == shape else None
    except Exception as exc:
        print(f"AVISO: no se pudo cargar la máscara de clutter: {exc}")
        return None


def cargar_mascara():
    """Máscara estática = ecos fijos conocidos + clutter persistente.

    Los píxeles enmascarados que muestran cambio temporal (una tormenta real
    pasando sobre las sierras) se rescatan en _mascara_temporal_dinamica.
    """
    base = None
    if MASCARA.exists():
        try:
            imagen = cargar_imagen(MASCARA)
            base = np.mean(imagen, axis=2) > 100
        except Exception as exc:
            print(f"AVISO: no se pudo cargar información de máscara: {exc}")
    else:
        print("AVISO: no existe la máscara estática.")

    shape = base.shape if base is not None else (512, 512)
    clutter = cargar_mascara_clutter(shape)
    if base is None:
        return clutter
    if clutter is None:
        return base
    return base | clutter


def cargar_info_mascara():
    if not MASCARA_JSON.exists():
        return {}
    try:
        with open(MASCARA_JSON, "r", encoding="utf-8") as f:
            datos = json.load(f)
        return datos if isinstance(datos, dict) else {}
    except Exception as exc:
        print(f"AVISO: no se pudo leer información de máscara: {exc}")
        return {}


def _parse_timestamp_text(texto):
    if texto is None:
        return None
    texto = str(texto).strip()
    if not texto:
        return None
    if texto.endswith("Z"):
        texto = texto[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(texto)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        pass

    for formato in (
        "%Y%m%d%H%M%S",
        "%Y%m%d_%H%M%S",
        "%Y-%m-%dT%H_%M_%S+00_00",
        "%Y-%m-%dT%H_%M_%S",
        "%Y-%m-%dT%H-%M-%S",
    ):
        try:
            return datetime.strptime(texto, formato).replace(tzinfo=timezone.utc)
        except ValueError:
            continue

    if texto.isdigit() and len(texto) == 10:
        try:
            dt = datetime.fromtimestamp(int(texto), tz=timezone.utc)
            if 2000 <= dt.year <= 2100:
                return dt
        except (OverflowError, OSError, ValueError):
            pass
    return None


def _timestamp_de_path(path):
    try:
        return _parse_timestamp_text(Path(path).stem)
    except Exception:
        return None


def _referencia(ruta_actual=None):
    """Hora de la imagen: la del nombre del archivo o, para actual.png (que no
    la tiene), la de radar_timestamp.txt.

    30/11/2026: antes se usaba solo el nombre; con actual.png daba None y el
    control del satélite de la máscara (24/11) nunca corría en producción."""
    if ruta_actual is not None:
        dt = _timestamp_de_path(ruta_actual)
        if dt is not None:
            return dt
    return _timestamp_actual()


def _timestamp_actual():
    path = BASE / "radar_timestamp.txt"
    if not path.exists():
        return None
    try:
        return _parse_timestamp_text(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _frames_previos(ruta_actual=None):
    objetivo = _timestamp_de_path(ruta_actual) if ruta_actual is not None else _timestamp_actual()
    if objetivo is None:
        objetivo = _timestamp_actual()
    if objetivo is None:
        return []

    candidatos = {}
    for carpeta in (BASE / "historico", BASE / "historico_tracking_backup"):
        if not carpeta.exists():
            continue
        for path in carpeta.glob("*.png"):
            stamp = _timestamp_de_path(path)
            if stamp is None or stamp >= objetivo:
                continue
            diferencia = (objetivo - stamp).total_seconds() / 60.0
            if diferencia <= 0 or diferencia > TEMPORAL_MAX_GAP_MINUTOS:
                continue
            candidatos.setdefault(stamp.isoformat(), (stamp, path))

    salida = sorted(candidatos.values(), key=lambda item: item[0], reverse=True)
    return [path for _, path in salida[:TEMPORAL_MAX_FRAMES]]


def _cargar_intensidades_previas(actual, ruta_actual=None):
    previas = []
    for path in _frames_previos(ruta_actual):
        try:
            matriz = intensidad_radar(cargar_imagen(path))
            if matriz.shape == actual.shape:
                previas.append(matriz)
        except Exception as exc:
            print(f"AVISO: no se pudo usar frame previo {path}: {exc}")
    return previas


def _mascara_temporal_dinamica(actual, mascara, ruta_actual=None):
    if mascara is None:
        return np.zeros(actual.shape, dtype=bool), 0

    previas = _cargar_intensidades_previas(actual, ruta_actual)
    if not previas:
        return np.zeros(actual.shape, dtype=bool), 0

    # La mediana de hasta tres frames se calcula por operaciones elementales.
    # np.median(axis=0) generaba picos de CPU muy altos en algunas imágenes.
    cantidad_presente = np.add.reduce([frame > 0 for frame in previas])
    minimo_previo = np.minimum.reduce(previas)
    maximo_previo = np.maximum.reduce(previas)
    if len(previas) == 1:
        mediana_previa = previas[0].astype(np.float32)
    elif len(previas) == 2:
        mediana_previa = (minimo_previo.astype(np.float32) + maximo_previo.astype(np.float32)) / 2.0
    else:
        suma_previa = np.add.reduce([frame.astype(np.uint16) for frame in previas])
        mediana_previa = (suma_previa - minimo_previo.astype(np.uint16) - maximo_previo.astype(np.uint16)).astype(np.float32)
    actual_presente = actual > 0

    nuevo_eco = actual_presente & (
        cantidad_presente <= max(0, len(previas) - TEMPORAL_NUEVO_ECO_MIN_FRAMES)
    )
    cambio_intensidad = actual_presente & (
        np.abs(actual.astype(np.int16) - mediana_previa.astype(np.int16))
        >= TEMPORAL_DELTA_INTENSIDAD
    )
    intensificacion = actual_presente & (
        actual.astype(np.int16)
        >= maximo_previo.astype(np.int16) + TEMPORAL_DELTA_INTENSIDAD
    )

    evidencia = mascara & (nuevo_eco | cambio_intensidad | intensificacion)
    # El falso eco de las sierras parpadea de una imagen a otra y eso se
    # confundía con "cambio" (revisión 24/11/2026: en 474 imágenes sin
    # lluvia aparecieron 197 tormentas, 181 sobre la máscara). Solo cuenta
    # el cambio que tiene apoyo: ver _apoyo_tormenta_real.
    evidencia &= _apoyo_tormenta_real(actual, mascara, ruta_actual)
    return evidencia, len(previas)


def _apoyo_fuera_de_mascara(actual, mascara, nivel=None):
    """Áreas de eco (>= nivel) que siguen afuera de la máscara de falsos ecos."""
    nivel = INTENSIDAD_MINIMA if nivel is None else nivel
    eco = ndimage.binary_closing(actual >= nivel, iterations=1)
    etiquetas, cantidad = ndimage.label(eco)
    if cantidad == 0:
        return np.zeros(actual.shape, dtype=bool)
    fuera = np.bincount(
        etiquetas[eco & ~mascara].ravel(), minlength=cantidad + 1
    )
    validas = fuera >= APOYO_MIN_PIXELES_FUERA
    validas[0] = False
    return validas[etiquetas]


def _tope_mas_frio_cerca(shape, ruta_actual=None):
    """Temperatura del tope de nube más frío a ~9 km de cada píxel (°C).

    Lee el canal 13 de GOES-19 que deja goes19/c13_radar.py, solo si es de la
    misma hora que la imagen de radar (±12 min). Si no hay, devuelve None.
    """
    try:
        if not C13_RADAR.exists():
            return None
        referencia = _referencia(ruta_actual)
        if referencia is None:
            return None
        z = np.load(C13_RADAR)
        hora = _parse_timestamp_text(str(z["hora"]))
        if hora is None:
            return None
        if abs((hora - referencia).total_seconds()) / 60.0 > SATELITE_MAX_DIF_MIN:
            return None
        import corrector_tiempo_real as ct

        sat = ct.grilla_satelite(z["lat"], z["lon"], z["temp_c"], shape)
        if np.isfinite(sat).mean() <= 0.5:
            return None
        return ct.mas_frio_cerca(sat, SATELITE_RADIO_KM)
    except Exception as exc:
        print(f"AVISO: satélite no disponible para la máscara: {type(exc).__name__}")
        return None


def _apoyo_tormenta_real(actual, mascara, ruta_actual=None):
    """Dónde se acepta como real un cambio dentro de la máscara de falsos ecos.

    - Con satélite de la misma hora:
        * cielo despejado encima (tope > -5 °C a 9 km): falso eco, aunque
          cambie de forma o se mueva (propagación anómala, terreno);
        * nube encima: real si la lluvia sigue afuera de la máscara
          (desde lluvia moderada, nivel 2).
    - Sin satélite: real solo si la lluvia fuerte (nivel 3) sigue afuera.
    """
    estricto = _apoyo_fuera_de_mascara(actual, mascara, INTENSIDAD_MINIMA)
    frio = _tope_mas_frio_cerca(actual.shape, ruta_actual)
    if frio is None:
        return estricto
    hay_dato = np.isfinite(frio)
    nube = hay_dato & (frio <= SATELITE_TOPE_NUBE_C)
    amplio = _apoyo_fuera_de_mascara(actual, mascara, APOYO_NIVEL_CON_NUBE)
    # 30/11/2026: una tormenta entera adentro de la máscara (sobre las
    # sierras) no tiene lluvia afuera y se tapaba. Con nube de tormenta
    # encima (tope de -30 °C o más frío) el cambio se acepta igual: el eco
    # fijo del terreno no enfría la nube.
    tormenta = hay_dato & (frio <= APOYO_TOPE_TORMENTA_C)
    return (nube & amplio) | tormenta | (~hay_dato & estricto)


def _rayos_cerca(shape, ruta_actual=None):
    """Píxeles con rayos a <= ECO_RAYOS_KM alrededor de la hora de la imagen.

    Devuelve None si no hay datos de rayos de esa hora (no se puede decir que
    no haya rayos)."""
    try:
        referencia = _referencia(ruta_actual)
        if referencia is None or not RAYOS_MAPA.exists():
            return None
        datos = json.loads(RAYOS_MAPA.read_text(encoding="utf-8"))
        act = _parse_timestamp_text(str(datos.get("actualizado_utc") or ""))
        if act is None or act < referencia:
            return None     # los rayos guardados no llegan a la hora de la imagen
        desde = referencia.timestamp() - ECO_RAYOS_ANTES_MIN * 60.0
        hasta = referencia.timestamp() + ECO_RAYOS_DESPUES_MIN * 60.0
        lat, lon = [], []
        for r in datos.get("rayos") or []:
            if isinstance(r, (list, tuple)) and len(r) >= 3 and desde <= float(r[2]) <= hasta:
                lat.append(float(r[0]))
                lon.append(float(r[1]))
        import corrector_tiempo_real as ct

        return ct.densidad_rayos(np.asarray(lat), np.asarray(lon), shape, ECO_RAYOS_KM) >= 1.0
    except Exception as exc:
        print(f"AVISO: rayos no disponibles para el control de ecos: {type(exc).__name__}")
        return None


def control_ecos_sin_nube(matriz, matriz_dbz, ruta_actual=None, *, frio=None, rayos=None):
    """Descarta los ecos sin nube encima (ver ECO_* arriba).

    Devuelve (matriz limpia, píxeles descartados, info). `frio` y `rayos`
    se pueden pasar ya calculados (pruebas); si no, se leen."""
    descartar = np.zeros(matriz.shape, dtype=bool)
    if frio is None:
        frio = _tope_mas_frio_cerca(matriz.shape, ruta_actual)
    if rayos is None:
        rayos = _rayos_cerca(matriz.shape, ruta_actual)
    info = {
        "satelite": frio is not None,
        "rayos": rayos is not None,
        "pixeles_sin_nube_descartados": 0,
        "criterio": (
            f"tope más tibio que {ECO_TOPE_TIBIO_C:.0f} °C a {SATELITE_RADIO_KM:.0f} km, "
            f"sin rayos a {ECO_RAYOS_KM:.0f} km y eco de {ECO_DBZ_MIN_DESCARTE:.0f} dBZ o más"
        ),
    }
    if frio is None or matriz_dbz is None or matriz_dbz.shape != matriz.shape:
        return matriz.copy(), descartar, info
    eco = matriz > 0
    tibio = np.isfinite(frio) & (frio > ECO_TOPE_TIBIO_C)
    fuerte = np.nan_to_num(matriz_dbz, nan=-99.0) >= ECO_DBZ_MIN_DESCARTE
    descartar = eco & tibio & fuerte
    if rayos is not None:
        descartar &= ~rayos
    # Una mancha de eco que en alguna parte tiene nube de tormenta encima
    # (-20 °C o más frío) se deja entera: el borde de una tormenta real puede
    # quedar fuera de los 9 km de la nube fría (banco de pruebas, 30/11 2:50).
    manchas, n_manchas = ndimage.label(ndimage.binary_closing(eco & fuerte, iterations=2))
    if n_manchas:
        fria = np.isfinite(frio) & (frio <= ECO_TOPE_PROTEGE_C)
        protegidas = np.bincount(manchas[fria & (manchas > 0)].ravel(), minlength=n_manchas + 1) > 0
        protegidas[0] = False
        descartar &= ~protegidas[manchas]
    # El borde débil del mismo eco falso (lo que queda por debajo de 20 dBZ
    # en una mancha a la que se le sacó la parte fuerte) también se va; una
    # mancha débil sola (llovizna) no.
    etiquetas, cantidad = ndimage.label(ndimage.binary_closing(eco, iterations=1) & eco)
    if cantidad:
        con_descarte = np.bincount(etiquetas[descartar].ravel(), minlength=cantidad + 1) > 0
        queda_fuerte = np.bincount(
            etiquetas[eco & fuerte & ~descartar].ravel(), minlength=cantidad + 1
        ) > 0
        borrar = con_descarte & ~queda_fuerte
        borrar[0] = False
        descartar |= borrar[etiquetas] & tibio & eco
        if rayos is not None:
            descartar &= ~rayos
    limpia = matriz.copy()
    limpia[descartar] = 0
    info["pixeles_sin_nube_descartados"] = int(descartar.sum())
    return limpia, descartar, info


def textura_nucleo(nucleo, matriz_dbz, hora_local=None):
    """Indicios de eco falso por textura (sin satélite). Ver TEXTURA_*."""
    if matriz_dbz is None:
        return None
    try:
        xi, yi = int(round(nucleo["x"])), int(round(nucleo["y"]))
    except (KeyError, TypeError, ValueError):
        return None
    r = TEXTURA_RADIO_PX
    h, w = matriz_dbz.shape
    y0, y1, x0, x1 = max(0, yi - r), min(h, yi + r + 1), max(0, xi - r), min(w, xi + r + 1)
    ventana = matriz_dbz[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    disco = (yy - yi) ** 2 + (xx - xi) ** 2 <= r * r
    eco = np.isfinite(ventana) & (ventana >= 5.0) & disco
    if eco.sum() < 5:
        return None
    w_eco = np.where(eco, ventana, np.nan)
    dif = np.concatenate([np.diff(w_eco, axis=1).ravel(), np.diff(w_eco, axis=0).ravel()])
    dif = dif[np.isfinite(dif)]
    tdbz = float(np.mean(dif ** 2)) if dif.size else 0.0
    cobertura = float(eco.sum() / disco.sum())
    vecinos = ndimage.convolve(eco.astype(np.int16), np.ones((3, 3), np.int16), mode="constant") - 1
    aislados = float(np.mean(vecinos[eco] <= 2))
    centro = (512 - 1) / 2.0
    dist_km = math.hypot(xi - centro, yi - centro) * 240.0 / centro
    noche = hora_local is not None and (hora_local >= 20 or hora_local <= 9)
    indicios = [
        nombre for nombre, si in (
            ("textura salpicada", tdbz > TEXTURA_TDBZ),
            ("poca cobertura", cobertura < TEXTURA_COBERTURA),
            ("píxeles sueltos", aislados > TEXTURA_AISLADOS),
            ("cerca del radar", dist_km < TEXTURA_DIST_KM),
            ("de noche", noche),
        ) if si
    ]
    return {
        "tdbz": round(tdbz, 1),
        "cobertura": round(cobertura, 2),
        "aislados": round(aislados, 3),
        "distancia_radar_km": round(dist_km, 1),
        "indicios": indicios,
    }


def guardar_descartados(descartar, ruta_actual=None, path=None, con_satelite=True):
    """Guarda qué píxeles se descartaron en esta imagen (últimas 3 horas).

    `con_satelite=False`: esa imagen no tuvo satélite (no se pudieron sacar
    los ecos sin nube); el mapa suma la máscara fija para no mostrar de más."""
    import base64
    import zlib

    path = DESCARTADOS if path is None else Path(path)
    referencia = _referencia(ruta_actual)
    if referencia is None:
        return
    try:
        datos = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    except (OSError, ValueError):
        datos = {}
    frames = datos.get("frames") if isinstance(datos.get("frames"), dict) else {}
    clave = referencia.strftime("%Y%m%d%H%M%S")
    frames[clave] = base64.b64encode(
        zlib.compress(np.packbits(descartar.astype(bool)).tobytes(), 9)
    ).decode("ascii")
    limite = (referencia.timestamp() - DESCARTADOS_HORAS * 3600.0)
    frames = {
        k: v for k, v in frames.items()
        if datetime.strptime(k, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc).timestamp() >= limite
    }
    sin_sat = {k for k in (datos.get("sin_satelite") or []) if k in frames and k != clave}
    if not con_satelite:
        sin_sat.add(clave)
    path.write_text(json.dumps({
        "version": 1,
        "descripcion": "Píxeles del radar que la estructura no usa en cada imagen (ecos fijos y "
                       "ecos sin nube encima). 512x512, packbits + zlib + base64. Lo lee el mapa.",
        "forma": list(descartar.shape),
        "frames": dict(sorted(frames.items())),
        "sin_satelite": sorted(sin_sat),
    }, separators=(",", ":")), encoding="utf-8")


def leer_descartados(clave, path=None, forma=(512, 512), con_fija=True):
    """Máscara de lo descartado en la imagen `clave` (AAAAMMDDhhmmss) o None.

    `con_fija=False`: exactamente lo que sacó el procesador (lo usa el
    seguimiento para detectar los mismos núcleos); sin la máscara fija que se
    suma para el mapa cuando esa imagen no tuvo satélite."""
    import base64
    import zlib

    path = DESCARTADOS if path is None else Path(path)
    try:
        datos = json.loads(Path(path).read_text(encoding="utf-8"))
        texto = (datos.get("frames") or {}).get(clave)
        if not texto:
            return None
        bits = np.unpackbits(np.frombuffer(zlib.decompress(base64.b64decode(texto)), dtype=np.uint8))
        n = forma[0] * forma[1]
        mascara = bits[:n].reshape(forma).astype(bool)
        if con_fija and clave in (datos.get("sin_satelite") or []):
            fija = cargar_mascara_clutter(forma)
            if fija is not None:
                mascara = mascara | fija
        return mascara
    except (OSError, ValueError, TypeError, zlib.error):
        return None


def aplicar_mascara_estatica(
    actual,
    ruta_actual=None,
    *,
    mascara=None,
    evidencia_temporal=None,
    frames_temporales=None,
    quiet=False,
):
    mascara = cargar_mascara() if mascara is None else mascara
    if mascara is None:
        if not quiet:
            print("AVISO: se procesa el radar sin máscara estática.")
        return actual.copy(), 0, 0

    if mascara.shape != actual.shape:
        if not quiet:
            print("AVISO: tamaño de máscara diferente al radar actual.")
            print("Máscara:", mascara.shape)
            print("Radar:", actual.shape)
            print("Se ignora la máscara para no producir un error.")
        return actual.copy(), 0, 0

    estaticos = mascara & (actual > 0)
    if evidencia_temporal is None:
        evidencia_temporal, frames_temporales = _mascara_temporal_dinamica(
            actual, mascara, ruta_actual
        )
    frames_temporales = int(frames_temporales or 0)
    eliminar = estaticos & ~evidencia_temporal

    resultado = actual.copy()
    resultado[eliminar] = 0

    info = cargar_info_mascara()
    frames_mascara = int(info.get("frames_analizados", 0))
    cantidad = int(np.sum(eliminar))
    rescatados = int(np.sum(evidencia_temporal & estaticos))

    if not quiet:
        print("Máscara estática externa utilizada.")
        print("Píxeles estáticos eliminados:", cantidad)
        print("Píxeles dinámicos dentro de máscara conservados:", rescatados)
        print("Frames temporales comparados:", frames_temporales)
        print("Frames utilizados para máscara:", frames_mascara)

    return resultado, cantidad, frames_mascara


def distancia_px(x1, y1, x2, y2):
    return math.hypot(x2 - x1, y2 - y1)


def detectar_semillas(matriz, componente, maximo=None):
    semillas = []
    if maximo is None:
        maximo = ndimage.maximum_filter(matriz, size=21, mode="constant", cval=0)

    for nivel in (6, 5, 4, 3):
        candidatos = componente & (matriz >= nivel) & (matriz == maximo)
        if not np.any(candidatos):
            continue
        ys, xs = np.where(candidatos)
        puntos = sorted(
            [(int(matriz[y, x]), int(y), int(x)) for y, x in zip(ys, xs)],
            key=lambda p: (-p[0], p[1], p[2]),
        )
        for intensidad, y, x in puntos:
            if all(
                distancia_px(x, y, sx, sy) >= DISTANCIA_MIN_SEMILLAS
                for _, sy, sx in semillas
            ):
                semillas.append((intensidad, y, x))
    return semillas


def separar_region(matriz, componente, maximo=None):
    area = int(np.sum(componente))
    if area < UMBRAL_REGION_GRANDE:
        return [componente]

    semillas = detectar_semillas(matriz, componente, maximo=maximo)
    if len(semillas) <= 1:
        return [componente]

    # Watershed de SciPy ejecutado en C: conserva la separación por máximos
    # locales sin el heap Python que se volvía muy lento en ecos extensos.
    y_coords, x_coords = np.where(componente)
    y1, y2 = int(y_coords.min()), int(y_coords.max()) + 1
    x1, x2 = int(x_coords.min()), int(x_coords.max()) + 1
    component_crop = componente[y1:y2, x1:x2]
    matrix_crop = matriz[y1:y2, x1:x2]
    markers = np.zeros(component_crop.shape, dtype=np.int32)

    for indice, (_, y, x) in enumerate(semillas, start=1):
        markers[y - y1, x - x1] = indice

    topography = (255 - np.clip(matrix_crop, 0, 255)).astype(np.uint8)
    topography[~component_crop] = 255
    try:
        labels = ndimage.watershed_ift(
            topography,
            markers,
            structure=np.ones((3, 3), dtype=np.uint8),
        )
    except Exception:
        return [componente]

    regiones = []
    for etiqueta in range(1, len(semillas) + 1):
        local_region = (labels == etiqueta) & component_crop
        if int(np.sum(local_region)) < MIN_AREA_CELDA_GRANDE:
            continue
        region = np.zeros(matriz.shape, dtype=bool)
        region[y1:y2, x1:x2] = local_region
        regiones.append(region)

    return regiones if regiones else [componente]


def detectar_componentes(matriz):
    # Solo niveles operativos. Los niveles 1-2 quedan fuera de tracking/ML.
    mascara = matriz >= INTENSIDAD_MINIMA

    # Une pequeños cortes de 1 píxel dentro de una misma estructura de precipitación.
    if CIERRE_ECOS_ITERACIONES > 0:
        mascara = ndimage.binary_closing(
            mascara,
            structure=np.ones((3, 3), dtype=bool),
            iterations=CIERRE_ECOS_ITERACIONES,
        )

    etiquetas, cantidad = ndimage.label(
        mascara,
        structure=np.ones((3, 3), dtype=np.uint8),
    )

    componentes = []
    for etiqueta in range(1, cantidad + 1):
        componente = etiquetas == etiqueta
        area = int(np.sum(componente))
        if area >= MIN_AREA_NUCLEO:
            componentes.append(componente)
    return componentes


# Huecos de la clasificación por color (plan de trabajo 2, bloque 4): por color,
# 41,1 a 42,9 dBZ y 54,1 a 56,7 quedan "sin eco" y de 57,2 a 74,6 "débil".
# La detección sigue igual (medido en el banco: pasarla a dBZ movía los cortes
# entre celdas y perdía 4 tormentas reales del 30/11), pero el dBZ de cada
# núcleo suma esos píxeles pegados a él: antes un núcleo de 65 dBZ decía 55.
HUECO_COLOR_DBZ = 41.0


def _region_con_huecos_de_color(region, matriz, matriz_dbz):
    with np.errstate(invalid="ignore"):
        hueco = (matriz_dbz >= HUECO_COLOR_DBZ) & (matriz < 3)
    if not np.any(hueco):
        return region
    return ndimage.binary_propagation(region, mask=region | hueco)


def crear_nucleo(matriz, region, matriz_dbz=None):
    ys, xs = np.where(region)
    area = len(xs)
    if area < MIN_AREA_NUCLEO:
        return None

    valores = matriz[region]
    intensidad = int(valores.max())
    ancho = int(xs.max() - xs.min() + 1)
    alto = int(ys.max() - ys.min() + 1)
    area_caja = max(ancho * alto, 1)
    densidad = area / area_caja

    # Un eco nivel 3 muy pequeño/aislado no es una célula operativa.
    if intensidad == 3 and area < MIN_AREA_NUCLEO_MODERADO:
        return None

    if densidad < 0.12:
        return None

    # Para nivel 3 exigimos estructura espacial mínima.
    if intensidad == 3 and max(ancho, alto) < 5:
        return None

    nucleo = {
        "x": round(float(np.mean(xs)), 2),
        "y": round(float(np.mean(ys)), 2),
        "pixeles": area,
        "ancho": ancho,
        "alto": alto,
        "intensidad": intensidad,
        "intensidad_max": intensidad,
        "intensidad_promedio": round(float(np.mean(valores)), 3),
        "nivel_intensidad": NIVELES.get(intensidad, "DESCONOCIDO"),
        "coherencia_espacial": round(float(densidad), 3),
        "estado": "DINAMICO",
    }

    # El dBZ se calcula sobre los píxeles EXACTOS del núcleo,
    # no sobre su caja delimitadora.
    if matriz_dbz is not None and matriz_dbz.shape == matriz.shape:
        dbz = estadisticas_dbz_region(matriz_dbz, _region_con_huecos_de_color(region, matriz, matriz_dbz))
        if dbz is not None:
            nucleo["dbz"] = dbz

    return nucleo


def detectar_nucleos(matriz, matriz_dbz=None):
    nucleos = []
    componentes = detectar_componentes(matriz)
    maximo = None
    if any(int(np.sum(componente)) >= UMBRAL_REGION_GRANDE for componente in componentes):
        maximo = ndimage.maximum_filter(matriz, size=21, mode="constant", cval=0)
    for componente in componentes:
        for region in separar_region(matriz, componente, maximo=maximo):
            nucleo = crear_nucleo(matriz, region, matriz_dbz)
            if nucleo is not None:
                nucleos.append(nucleo)

    nucleos.sort(key=lambda n: (-n["intensidad"], -n["pixeles"]))
    return nucleos


def _region_nucleo(nucleo, shape):
    x = int(round(nucleo["x"]))
    y = int(round(nucleo["y"]))
    ancho = max(int(nucleo["ancho"]), 1)
    alto = max(int(nucleo["alto"]), 1)
    h, w = shape
    x1 = max(0, x - ancho // 2)
    x2 = min(w, x + ancho // 2 + 1)
    y1 = max(0, y - alto // 2)
    y2 = min(h, y + alto // 2 + 1)
    return y1, y2, x1, x2


def analizar_mascara(nucleo, mascara, evidencia_temporal=None):
    if mascara is None:
        return "DINAMICO", 0.70

    try:
        y1, y2, x1, x2 = _region_nucleo(nucleo, mascara.shape)
        region = mascara[y1:y2, x1:x2]
        if region.size == 0:
            return "DINAMICO", 0.70

        porcentaje = float(np.mean(region))
        if porcentaje >= 0.70:
            if evidencia_temporal is not None:
                evidencia = evidencia_temporal[y1:y2, x1:x2]
                if evidencia.size and float(np.mean(evidencia)) >= 0.15:
                    return "CAMBIO", 0.78
            return "ECO_ESTATICO", 0.95
        if porcentaje >= 0.40:
            return "CAMBIO", 0.65
        return "DINAMICO", 0.75
    except Exception:
        return "DINAMICO", 0.50


def calcular_confianza(nucleo, estado, confianza_base):
    if estado == "ECO_ESTATICO":
        return 0.0

    confianza = float(confianza_base)
    if int(nucleo.get("intensidad", 0)) >= 5:
        confianza += 0.08
    if int(nucleo.get("pixeles", 0)) >= 100:
        confianza += 0.05
    if float(nucleo.get("coherencia_espacial", 0)) >= 0.30:
        confianza += 0.03

    return round(min(1.0, confianza), 3)


def clasificacion_radar(nucleos):
    """Describe intensidad radar. NO es una clasificación de severidad meteorológica."""
    if not nucleos:
        return "SIN_ECOS_OPERATIVOS"
    intensidad_max = max(n["intensidad"] for n in nucleos)
    if intensidad_max >= 6:
        return "RADAR_INTENSO"
    if intensidad_max >= 5:
        return "RADAR_FUERTE"
    if intensidad_max >= 4:
        return "RADAR_MODERADO_FUERTE"
    return "RADAR_MODERADO"


def main():
    print("=== ClimaAR - Procesador RMA10 ===")

    if not ACTUAL.exists():
        raise FileNotFoundError(f"No existe {ACTUAL}")

    imagen = cargar_imagen(ACTUAL)
    print("Tamaño radar actual:", imagen.shape)

    # --------------------------------------------------------
    # dBZ: mismo frame, segundo canal de lectura.
    # Si falla la validación cuantitativa, el procesador RGB
    # continúa exactamente como antes.
    # --------------------------------------------------------
    matriz_dbz = cargar_dbz_rma10(ACTUAL)
    resumen = resumen_dbz(matriz_dbz)

    if matriz_dbz is not None and matriz_dbz.shape == imagen.shape[:2]:
        print("dBZ RMA10: OK")
        print("dBZ global:", resumen)
    else:
        if matriz_dbz is not None:
            print("AVISO: tamaño dBZ diferente al RGB. Se ignora dBZ.")
        matriz_dbz = None
        resumen = None

    matriz_original = intensidad_radar(imagen)
    pixeles_originales = int(np.sum(matriz_original > 0))

    matriz_dinamica, pixeles_estaticos, frames_mascara = aplicar_mascara_estatica(
        matriz_original,
        ruta_actual=ACTUAL,
    )

    # Compatibilidad con seguimiento_temporal.py: aplicar_mascara_estatica
    # conserva la firma histórica de 3 valores. El conteo de frames se
    # obtiene aquí sin alterar la cadena de tracking.
    frames_temporales = len(
        _cargar_intensidades_previas(
            matriz_original,
            ruta_actual=ACTUAL,
        )
    )

    # Control de calidad de cada eco (bloque 1): sin nube encima = falso.
    matriz_dinamica, sin_nube, control_eco = control_ecos_sin_nube(
        matriz_dinamica, matriz_dbz, ruta_actual=ACTUAL
    )
    print("Control de ecos:", control_eco)
    try:
        guardar_descartados((matriz_original > 0) & (matriz_dinamica == 0), ruta_actual=ACTUAL,
                            con_satelite=control_eco["satelite"])
    except Exception as exc:  # nunca corta el ciclo
        print(f"AVISO: no se pudo guardar lo descartado: {type(exc).__name__}")
    referencia = _referencia(ACTUAL)
    hora_local = (referencia.hour - 3) % 24 if referencia else None

    pixeles_dinamicos = int(np.sum(matriz_dinamica > 0))
    mascara = cargar_mascara()
    evidencia_temporal, _ = _mascara_temporal_dinamica(
        matriz_original,
        mascara,
        ruta_actual=ACTUAL,
    )

    # --------------------------------------------------------
    # 1) Ecos estáticos: se identifican en el frame original,
    #    se conservan en el JSON interno y NO pasan downstream.
    # --------------------------------------------------------
    nucleos_candidatos_originales = detectar_nucleos(
        matriz_original,
        matriz_dbz=matriz_dbz,
    )
    nucleos_estaticos = []
    for nucleo in nucleos_candidatos_originales:
        estado, confianza_base = analizar_mascara(
            nucleo, mascara, evidencia_temporal
        )
        nucleo["estado"] = estado
        nucleo["confianza"] = calcular_confianza(
            nucleo, estado, confianza_base
        )
        if estado == "ECO_ESTATICO":
            nucleos_estaticos.append(nucleo)

    # --------------------------------------------------------
    # 2) Solo la matriz limpia entra en detección operativa.
    # --------------------------------------------------------
    nucleos_operativos = detectar_nucleos(
        matriz_dinamica,
        matriz_dbz=matriz_dbz,
    )
    nucleos_dinamicos = []

    for nucleo in nucleos_operativos:
        estado, confianza_base = analizar_mascara(
            nucleo, mascara, evidencia_temporal
        )

        # Doble seguridad: un eco clasificado como estático jamás pasa.
        if estado == "ECO_ESTATICO":
            if nucleo not in nucleos_estaticos:
                nucleo["estado"] = estado
                nucleo["confianza"] = 0.0
                nucleos_estaticos.append(nucleo)
            continue

        nucleo["estado"] = "DINAMICO"
        nucleo["confianza"] = calcular_confianza(
            nucleo, "DINAMICO", confianza_base
        )
        # Sin satélite, un eco con muchos indicios de falso (textura
        # salpicada, cerca del radar, de noche) pierde peso, no se borra.
        textura = textura_nucleo(nucleo, matriz_dbz, hora_local)
        if textura is not None:
            nucleo["control_eco"] = textura
            if (
                not control_eco["satelite"]
                and len(textura["indicios"]) >= TEXTURA_INDICIOS_DUDOSO
            ):
                nucleo["eco_dudoso"] = True
                nucleo["confianza"] = round(nucleo["confianza"] * CONFIANZA_DUDOSO, 3)
        nucleos_dinamicos.append(nucleo)

    nucleos_estaticos.sort(
        key=lambda n: (-n.get("intensidad", 0), -n.get("pixeles", 0))
    )
    nucleos_dinamicos.sort(
        key=lambda n: (-n.get("intensidad", 0), -n.get("pixeles", 0))
    )

    # ESTE es el único conjunto que recibe tracking/ML/Intelligence.
    nucleos = nucleos_dinamicos

    radar_estado = clasificacion_radar(nucleos)

    resultado = {
        "version": "RMA10-procesador-11.1-dbz",
        "timestamp_procesamiento": datetime.now(timezone.utc).isoformat(),
        "fuente": "SMN RMA10",
        "metodo_segmentacion": "mascara_estatica_temporal_conectividad_coherencia_operativa",
        "umbral_intensidad_nucleo": INTENSIDAD_MINIMA,
        "min_area_nucleo": MIN_AREA_NUCLEO,
        "min_area_nucleo_moderado": MIN_AREA_NUCLEO_MODERADO,
        "distancia_minima_semillas": DISTANCIA_MIN_SEMILLAS,
        "frames_historicos_utilizados": frames_mascara,
        "frames_temporales_comparados": frames_temporales,
        "pixeles_con_eco_original": pixeles_originales,
        "pixeles_ecos_estaticos_eliminados": pixeles_estaticos,
        "pixeles_identificados_como_estaticos": pixeles_estaticos,
        "pixeles_con_eco_final": pixeles_dinamicos,
        "pixeles_dinamicos": pixeles_dinamicos,
        "nucleos_estaticos_excluidos": len(nucleos_estaticos),
        "nucleos_detectados": len(nucleos_dinamicos) + len(nucleos_estaticos),
        "nucleos_dinamicos": len(nucleos_dinamicos),
        "nucleos_estaticos": nucleos_estaticos,
        "nucleos": nucleos,
        "estado_general": radar_estado,
        "clasificacion_severidad": "NA_NO_SE_DETERMINA_SOLO_CON_RADAR",
        "radar_intensidad_es_senal_no_severidad": True,
        "ecos_estaticos_se_conservan_internamente": True,
        "ecos_estaticos_se_excluyen_antes_del_tracking": True,
        "ecos_estaticos_se_excluyen_del_ml": True,
        "ecos_debil_nivel_1_2_excluidos_de_nucleos_operativos": True,
        "recuperacion_de_ecos_nuevos": True,
        "mascara_estatica_externa": True,
        "historiales_reprocesados": False,
        "dbz_decodificado": matriz_dbz is not None,
        "dbz_global": resumen,
        "dbz_fuente": "paleta_RMA10_ZH_MAX_validada",
        "dbz_metodo": "interpolacion_lineal_indice_64_207_a_-15_75",
        "dbz_por_nucleo": matriz_dbz is not None,
        "control_ecos": control_eco,
        "nucleos_dudosos": sum(1 for n in nucleos if n.get("eco_dudoso")),
        # 01/12/2026: el seguimiento usa estos mismos núcleos para esta imagen
        # (antes los volvía a detectar y a veces le daban 1 o 2 menos: la
        # validación Radar → Tracking cortaba el ciclo y el radar de la página
        # quedaba una hora atrasado en plena tormenta).
        "radar_timestamp": referencia.isoformat() if referencia else None,
    }

    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    with open(SALIDA, "w", encoding="utf-8") as f:
        json.dump(resultado, f, indent=2, ensure_ascii=False)

    print("Pixeles originales:", pixeles_originales)
    print("Estáticos eliminados:", pixeles_estaticos)
    print("Pixeles dinámicos:", pixeles_dinamicos)
    print("Núcleos detectados operativos:", len(nucleos_dinamicos))
    print("Núcleos estáticos excluidos:", len(nucleos_estaticos))
    print("Estado radar:", radar_estado)
    print("Severidad meteorológica: NO_DETERMINADA_EN_ESTE_BLOQUE")
    print("Procesamiento RMA10 completado.")


if __name__ == "__main__":
    main()
