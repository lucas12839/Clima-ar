#!/usr/bin/env python3
"""Rehace la capa de pueblos y ciudades del mapa (frontend/cartografia.json).

Bloque 10 del plan (30/11/2026). Antes las ciudades venían de Natural Earth,
con coordenadas redondeadas (varias a 1-2 km de su lugar) y muchas fuera de
la zona del radar (Buenos Aires, La Plata, Mercedes...), y faltaban pueblos
de la región. Ahora salen de la base oficial BAHRA (Base de Asentamientos
Humanos de la República Argentina, INDEC/IGN): coordenada oficial del
centro de cada localidad.

Uso:
    python herramientas/cartografia_localidades.py <localidad.geojson de BAHRA> [--escribir]

El archivo BAHRA (3528 localidades, campos lat_gd/long_gd) no se guarda en el
repositorio: solo se usa para armar la capa. Sin --escribir muestra qué cambia.

Solo entran los pueblos dentro del cuadro del mapa (240 km del radar, el mismo
cuadro que usan el radar y el satélite):
  - rango 5: cabeceras de partido o departamento (se ven siempre);
  - rango 9: pueblos que ayudan a ubicarse (se ven al acercarse).
Las 7 localidades de ClimaAR se dibujan aparte (config/localidades.json).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
CARTO = RAIZ / "frontend" / "cartografia.json"

RADAR_LAT, RADAR_LON, RADIO_KM = -38.7342, -62.1654, 240.0
# El mismo cuadro que el mapa (app.js cuadroRadar y radar_visual.CUADRO).
D_LAT = RADIO_KM / 110.574
D_LON = RADIO_KM / (111.320 * math.cos(math.radians(RADAR_LAT)))

# (nombre BAHRA, departamento BAHRA) -> rango. El departamento evita
# confundir pueblos con el mismo nombre.
CABECERAS = {
    ("Bahía Blanca", "Bahía Blanca"), ("Punta Alta", "Coronel de Marina Leonardo Rosales"),
    ("Médanos", "Villarino"), ("Tornquist", "Tornquist"), ("Coronel Dorrego", "Coronel Dorrego"),
    ("Monte Hermoso", "Monte Hermoso"), ("Coronel Pringles", "Coronel Pringles"),
    ("Pigüé", "Saavedra"), ("Puán", "Puán"), ("Coronel Suárez", "Coronel Suárez"),
    ("Tres Arroyos", "Tres Arroyos"), ("Carhué", "Adolfo Alsina"), ("Guaminí", "Guaminí"),
    ("General La Madrid", "General La Madrid"), ("Laprida", "Laprida"),
    ("Adolfo Gonzales Chaves", "Adolfo Gonzales Chaves"), ("Benito Juárez", "Benito Juárez"),
    ("Daireaux", "Daireaux"), ("Salliqueló", "Salliqueló"), ("San Cayetano", "San Cayetano"),
    ("Viedma", "Adolfo Alsina"),
    ("Río Colorado", "Pichi Mahuida"), ("Guatraché", "Guatraché"), ("Bernasconi", "Hucal"),
    ("Macachín", "Atreucó"), ("Olavarría", "Olavarría"),
    ("Santa Rosa", "Capital"), ("General Acha", "Utracán"), ("Tres Lomas", "Tres Lomas"),
    ("Pellegrini", "Pellegrini"), ("Trenque Lauquen", "Trenque Lauquen"),
    ("General Conesa", "Conesa"), ("San Antonio Oeste", "San Antonio"),
}
PUEBLOS = {
    "Balneario Pehuen Co", "Villa Ventana", "Saldungaray", "Cabildo", "Argerich",
    "Bajo Hondo", "Teniente Origone", "Mayor Buratovich", "Hilario Ascasubi", "Pedro Luro",
    "Villa Iris", "Jacinto Aráuz", "Stroeder", "Villalonga", "Claromecó", "Copetonas",
    "Reta", "Saavedra", "Dufaur", "Chasicó", "San Germán", "Darregueira", "Huanguelén",
    "Orense", "Oriente", "Juan A. Pradere", "Bahía San Blas", "López Lecube",
    "Felipe Solá", "Bordenave", "Tres Picos", "Juan Cousté", "Villa General Arias",
    "Colonia San Adolfo", "Estela", "Goyena", "Indio Rico", "El Perdido",
    "General San Martín", "Abramo", "Alpachiri", "Rivera",
}
# Nombre corto, como lo conoce la gente.
# Ciudades gemelas (a 1-2 km, cada una a un lado del río) van con un solo
# nombre: Viedma y Carmen de Patagones; Río Colorado y La Adela.
NOMBRE_COMUN = {"Balneario Pehuen Co": "Pehuen Co", "Viedma": "Viedma y Patagones",
                "Río Colorado": "Río Colorado y La Adela"}
# Se dibujan aparte con su nombre (config/localidades.json).
LOCALIDADES_CLIMAAR = {"Bahía Blanca", "Punta Alta", "Tornquist", "Médanos",
                       "General Daniel Cerri", "Sierra de la Ventana", "Ingeniero White"}


def en_cuadro(lat: float, lon: float) -> bool:
    return abs(lat - RADAR_LAT) <= D_LAT and abs(lon - RADAR_LON) <= D_LON


def elegir(bahra: dict) -> list[dict]:
    salida, vistos = [], set()
    for f in bahra.get("features") or []:
        p = f.get("properties") or {}
        nombre, depto = p.get("nombre"), p.get("nom_depto")
        try:
            lat, lon = float(p["lat_gd"]), float(p["long_gd"])
        except (KeyError, TypeError, ValueError):
            continue
        if not en_cuadro(lat, lon):
            continue
        if (nombre, depto) in CABECERAS:
            rango = 5
        elif nombre in PUEBLOS:
            rango = 9
        else:
            continue
        visible = NOMBRE_COMUN.get(nombre, nombre)
        if visible in vistos:          # componentes repetidos (ej. Espartillar)
            continue
        vistos.add(visible)
        salida.append({
            "type": "Feature",
            "properties": {"capa": "ciudades", "nombre": visible, "rango": rango,
                           "fuente": "BAHRA", "codigo": p.get("cod_ase")},
            "geometry": {"type": "Point", "coordinates": [round(lon, 5), round(lat, 5)]},
        })
    salida.sort(key=lambda x: (x["properties"]["rango"], x["properties"]["nombre"]))
    return salida


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    bahra = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    carto = json.loads(CARTO.read_text(encoding="utf-8"))
    nuevas = elegir(bahra)
    faltan = ({n for n, _ in CABECERAS} | PUEBLOS) - {
        f["properties"]["nombre"] for f in nuevas} - set(NOMBRE_COMUN.values())
    faltan -= {k for k in NOMBRE_COMUN}
    # Las de afuera del cuadro no faltan: no van.
    print(f"{len(nuevas)} pueblos y ciudades (antes {sum(1 for f in carto['features'] if f['properties'].get('capa') == 'ciudades')})")
    if faltan:
        print("No encontrados en BAHRA o fuera del cuadro:", ", ".join(sorted(faltan)))
    if "--escribir" not in sys.argv:
        for f in nuevas:
            print(f["properties"]["rango"], f["properties"]["nombre"], f["geometry"]["coordinates"])
        return 0
    otras = [f for f in carto["features"] if f["properties"].get("capa") != "ciudades"]
    carto["features"] = otras + nuevas
    carto["fuente"] = ("Natural Earth (dominio público); límites de partidos y departamentos: IGN, "
                       "vía github.com/mgaitan/departamentos_argentina; pueblos y ciudades: BAHRA "
                       "(INDEC/IGN, Base de Asentamientos Humanos de la República Argentina)")
    CARTO.write_text(json.dumps(carto, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print("Escrito", CARTO)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
