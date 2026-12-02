# Revisión herramienta por herramienta (plan 2, punto 5, 02/12/2026)

Regla de Lucas (02/12): cada herramienta se exprime hasta su techo, sin inflar números. Para
cada una: qué está medido hoy, qué se mejoró en esta revisión, cuál es su techo y por qué, y
qué queda por hacer (solo lo que se puede medir).

| # | Herramienta | Medido hoy | Techo (por qué) | Lo que queda |
| --- | --- | --- | --- | --- |
| 1 | Captura del radar | Llega 16-18 min después de la hora de la imagen; la captura es inmediata | Atraso de SINARAME (no lo controlamos) | Nada del lado de ClimaAR |
| 2 | Limpieza de ecos falsos | Banco de pruebas: 99,1 % de tormentas reales detectadas | Sin Doppler ni polarimetría (el radar público solo da ZH MAX): los ecos de propagación anómala se separan con el satélite, no con el radar | Seguir midiendo con el banco cada cambio |
| 3 | Detección y seguimiento | Cambia de número 0,9 % | Imagen cada 10 min: una celda chica que nace y muere entre dos imágenes no se sigue | — |
| 4 | Movimiento | Error a 10/20/30 min: 3,9 / 7,7 / 11,1 km (mediana, 5 días con tormentas); 5,5 / 9,7 / 12,8 en otros 4 días. El filtro de Kalman no lo mejora (ver abajo) | Las celdas cambian de forma (el centro salta) y nacen celdas nuevas delante: ningún método de solo movimiento lo arregla | Medir en vivo (verificación de trayectorias) |
| 5 | Pronóstico de lluvia en el mapa | A 30 min: 42 de cada 100 aciertos dónde llueve, 29 dónde hay tormenta | Solo mueve lo que existe: no hace crecer ni nacer tormentas | Crecimiento con el satélite ya se probó (etapa A) y no mejoró |
| 6 | Aviso de llegada | En vivo: tormenta 6 de cada 10, lluvia 7 de cada 10 | Atraso del radar: lo que está a 20 min o menos se ve cuando ya llega | 30 avisos por fuerza para dar su propio acierto |
| 7 | "Ya llega" por estaciones | 25 % con 24 casos | Pocas estaciones aguas arriba (oeste y suroeste sin estaciones) | Más casos |
| 8 | Aviso de formación | 80 % (inminente) y 62 % (probable) con 207 nubes; en vivo desde cero (bloque 8, #173) | Humedad medida solo en Bahía y Cerri; imagen del satélite cada 10 min | 30 casos por grado en vivo |
| 9 | Frase "¿se acerca algo?" | Pocos casos | Igual que el aviso de llegada | Más casos |
| 10 | Rayos | "Severa" de 48 a 13 casos (#151); el texto decía "puede traer granizo o ráfagas" sin medir | El detector del satélite no ve todos los rayos y marca algunos falsos | Revisión de los rayos (siguiente pedido de Lucas) |
| 11 | Lluvia, viento y granizo | Lluvia calibrada con pluviómetros; viento con dos fuentes; granizo sin casos | Sin Doppler (viento en altura) ni polarimetría (granizo); solo Centro mide bien el viento dentro de Bahía | Casos de granizo y viento severo |
| 12 | Estaciones | 10 BCP + Bahía Blanca Aero, con control de cada dato | Pocas estaciones con humedad (Noroeste y aeropuerto) | Tercera fuente de viento (puerto) |
| 13 | Satélite GOES-19 | Imagen cada 10 min, publicada ~1 min después; la zona de Bahía tiene 2-4 min al publicarse | Imágenes de 1 min solo donde NOAA las apunta (casi siempre EE. UU.) | — |
| 14 | Modelo (europeo y GFS) | Temperatura 2,1 °C de error medio contra el aeropuerto | Resolución del modelo; por eso el ambiente se corrige con las estaciones (#173) | — |
| 15 | Ambiente corregido (nuevo, #173) | Con estación cerca separa mejor que el modelo solo (67 % contra 26 %) | Humedad medida solo en Bahía y Cerri | — |
| 16 | Cruz del satélite (nuevo, #174) | Temperatura medida del tope, no el color | El infrarrojo solo no separa cirro de yunque | — |
| 17 | Advertencia por calor (nueva, #175) | Umbrales del SMN; en vivo desde cero | El modelo erra ~2 °C | 30 advertencias con pronóstico |

## Filtro de Kalman en el movimiento

`herramientas/probar_kalman.py`: mismos casos para los tres métodos (posición pronosticada contra
dónde estuvo la misma tormenta), días con tormentas.

**Kalman solo** (velocidad constante con las posiciones del seguimiento): peor que el flujo óptico
en todos los plazos (10 min: 5,0 km contra 3,9). El centro de una celda salta cuando cambia de
forma, y el flujo óptico, que mira todo el campo de lluvia, lo sufre menos.

**Mezcla** (80 % flujo óptico, 20 % Kalman muy suave): en los días con los que se eligió la mezcla
mejoraba un poco; en días nuevos, no. Error mediano y del 80 % de los casos (km):

| Días | Casos (10/20/30 min) | Flujo óptico (hoy) | Mezcla con Kalman |
| --- | --- | --- | --- |
| Usados para elegirla: 13, 20, 27, 28 y 30/11 | 3.060 / 2.595 / 2.200 | 3,9 · 7,7 · 11,1 (p80 9,4 · 15,6 · 21,0) | 3,8 · 7,5 · 10,8 (p80 9,2 · 15,3 · 20,1) |
| Nuevos (prueba de verdad): 5, 12, 26/11 y 1/12 | 1.826 / 1.507 / 1.303 | 5,5 · 9,7 · 12,8 (p80 12,1 · 19,5 · 24,5) | 5,5 · 9,6 · 13,0 (p80 11,9 · 19,4 · 24,7) |

En los días nuevos, a 30 min la mezcla es peor (12,8 → 13,0 km) y 2 de los 4 días empeoran: la
mejora de los primeros días era casualidad. **No se usa.** El movimiento queda con el flujo óptico:
ese es su techo con imágenes cada 10 min y sin Doppler (lo que falla es el cambio de forma de las
celdas y las que nacen delante, no el filtrado de la velocidad).

## Altura del tope de cada tormenta

El radar público (SINARAME) solo da la reflectividad máxima de la columna (ZH MAX): no hay alturas.
Reconstruir capas 3D desde ZH MAX sería inventar (descartado). Lo que sí hay medido es el tope de la
nube visto por el satélite:

- altura del tope: producto de NOAA (ABI-L2-ACHAF, píxel de 10 km), ya leído por tormenta en
  `goes19/por_tormenta.py`. Del 26/11 al 02/12 estuvo en 565 de 590 tormentas (96 %); mediana de la
  máxima 11,3 km, de 1,5 a 12,6 km. Va de la mano con la temperatura del tope (correlación −0,67).
- temperatura del tope: canal 13, la más fría sobre la celda.

Ahora la lista de tormentas de la página muestra los dos, con la hora del satélite, solo si el
satélite es de la misma imagen de radar. Es un dato vertical aparte del radar: no cambia ningún
nivel ni aviso.

El producto de 2 km (ACHA2KMF) no llegó nunca a tiempo en esos días: queda el de 10 km.
