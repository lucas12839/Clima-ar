# Auditoría de la regla fundamental (01/12/2026)

Regla: cada herramienta tiene criterio escrito, fundamento medido y usa el último dato;
lo que no cumple se repara o se saca de la página. No se agregó ninguna herramienta.
Todo comprobado en el código y con la página corrida sobre los datos de main del 01/12 a
las 16:13 (hora de Argentina), no en la documentación.

## Estado real de cada herramienta

| # | Herramienta | Fuentes y edad máxima (código) | Cortes | Fundamento medido | Contradicciones encontradas | Estado |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Captura | SINARAME RMA10; página "actualizado" hasta 40 min | — | Atraso 16-20 min (medidor) | El motor marcaba el radar "atrasado" desde 30 min y la página "actualizado" hasta 40 | Reparado: 40 en los dos |
| 2 | Limpieza | Radar + satélite canal 13 (±12 min) + rayos (20 min antes, 10 después) | Descarta desde 15,6 dBZ, tope tibio -5 °C | Banco: 99,3 % de tormentas reales; 878 celdas falsas sin satélite | — | Cumple |
| 3 | Detección y seguimiento | Radar | Detección por color (decisión medida, bloque 4) | 0,9 % cambia de número | La "Intensidad" por color del mapa y de la vista de meteorólogos decía "lluvia fuerte" desde 34,5 dBZ; la tarjeta, desde ~31,5 | Reparado: el nombre sale del dBZ con la escala de la tarjeta; la columna por color salió |
| 4 | Movimiento | Flujo óptico, radar hasta 40 min | — | Error 4,7 / 8,9 / 12,2 km a 10/20/30 min | La vista de meteorólogos mostraba "probabilidad de intensificarse/debilitarse" y "confianza" nunca medidas | Reparado: se sacaron |
| 5 | Pronóstico del mapa | Radar hasta 40 min | 15,6 / 26,2 dBZ | Índice de acierto a 30 min: 42 (lluvia), 29 (tormenta) | — | Cumple |
| 6 | Aviso de llegada | 5b, radar hasta 40 min | Tormenta 26,2; "fuerte" 40 dBZ (medido en noviembre con la escala corregida) | Verificador: sin medir (empezó el 01/12). Conteo del 5b: 6 de 10, pero cuenta cada imagen como un aviso y cuenta como acierto la tormenta que ya estaba encima | El acierto del 5b se mostraba como medición final. El verificador también contaba como acierto el aviso que llegó tarde | Reparado: el verificador cuenta el aviso tarde como fallo; la página dice "Certeza 6/10 en seguimiento" hasta que el verificador tenga 30 casos |
| 6b | Frase "¿se acerca algo?" | Radar hasta 30 min para confirmar, 60 para predecir | 15,6 / 26,2 dBZ | Su conteo: 70 % de 56 avisos de tormenta, pero 16 llegaron tarde (su propia regla escrita dice que eso es fallo): 41 % a tiempo | Mostraba "acierta 70 %"; ajustaba hora y margen con 5 casos y daba acierto con 10 (la regla es 30); "Posible tormenta, sin confirmar" no se controlaba; criterio escrito con la escala vieja (20/35 dBZ) | Reparado: 41 %, 30 casos, el acierto que se ve sale del verificador, la frase sin confirmar se registra, criterio corregido. Por pedido de Lucas, "Nada se acerca en 2 horas" ya no se muestra |
| 6c | Tormenta eléctrica sobre la localidad | Celdas + rayos, radar hasta 90 min | Rayos >= 0,7 | Solo simulación (sobraron 2 a 9 de cada 100) | No pasaba por el verificador; con "en los próximos 30 min" la página decía "La tormenta está sobre" | Reparado: se registra (rayos a radio + 4 km en 30 min) y la página dice "Posible tormenta eléctrica sobre X en los próximos 30 min" |
| 7 | "Ya llega" por estaciones | Estaciones hasta 15 min | Ráfagas y presión | 25 % con 24 casos | Solo confirma la frase si el verificador la mide (ya estaba así desde el bloque 12) | Sin medir, no se muestra |
| 8 | Formación | Satélite 0-20 min antes de la imagen de radar | Tope -20 °C, CAPE 500, eco 15,6-26,2 dBZ | 74 % (72 de 97) los dos grados juntos | Criterio escrito con la escala vieja (35 y 20-35 dBZ) y con el 61 % / 94 % que ya no valen | Reparado el criterio escrito; acierto por grado: sin medir |
| 9 | Ambiente | Modelo + confirmación por rayos o nubes creciendo | CAPE, cizalladura, aire seco | Sin medir | El motor viejo (Storm Engine) mostraba "índice híbrido de severidad 46 %", una duración y razones sin medir, y decía "sin tormenta" con tormentas con rayos en la región | Reparado: ese bloque salió de la página |
| 10 | Lluvia | Pluviómetros de adentro (15 min BCP, 20 CWOP); radar | SMN: 2 / 15 mm/h; 30-50-70 y 60-100-125 mm | Calibrada con pluviómetros (#129, #152) | Sin pluviómetro, "el tiempo ahora" mostraba la lluvia y la llovizna del modelo con el radar sin nada encima (Sierra de la Ventana 1,1 mm "Llovizna", Ingeniero White 0,6 mm, Cerri). Criterio escrito con cortes viejos | Reparado: sin pluviómetro no se muestra un número; con el radar al día sin lluvia, no se muestra llovizna del modelo; criterio corregido |
| 11 | Viento | Estaciones (de adentro; si no hay, la más cercana a 15 km); modelo | Ráfaga 30/50/70/90; medio fuerte 45 | Estaciones: medición. Modelo: sin medir (da 4,9 km/h de menos en el aeropuerto) | Tornquist y Médanos mostraban "Nivel 2 · Moderado" por un pronóstico del modelo, como si fuera medido. La clasificación usaba viento medio fuerte 50 y la tarjeta 45 | Reparado: "Nivel 2 · Posible moderado"; 45 en las dos |
| 12 | Granizo | Radar + tope + rayos | 50 / 55 / 60 dBZ | Sin forma de medir (no hay medición automática) | — | Se muestra como "posible/probable", sin medir |
| 13 | Rayos | GLM, 20 min | Salto de rayos + segunda fuente | 13 casos "severa" (20/11-1/12) | — | Sin medir en vivo |
| 14 | Estaciones | BCP 15 min, CWOP 20, SMN 90, aeropuerto 75 (frescura.py) | Control de calidad (trabado, saltos) | Control de salud por día | Punta Alta: anemómetro trabado, el viento sale de Grünbein (14 km) y se dice | Cumple (ver pendientes) |
| 15 | Verificador | Radar 40 min, estaciones 20, rayos 20 | Los de los avisos | Desde el 01/12 18:52 UTC | Contaba el aviso tarde como acierto; no controlaba 2 avisos que se ven | Reparado |

## Números antes y después

| | Antes | Después |
| --- | --- | --- |
| Frase "Tormenta llega en ~X min" | acierta 70 % (incluye 16 tardes) | 41 % a tiempo (23 de 56); en la página, el del verificador |
| Aviso de llegada | "Acierta 6 de cada 10 (medido en vivo, 610 avisos…)" | "Certeza 6/10 en seguimiento" (provisorio hasta 30 casos del verificador) |
| Avisos que se ven sin control del verificador | 2 (sobre la localidad, posible tormenta) | 0 |
| Lluvia del modelo mostrada como "ahora" sin pluviómetro | 4 localidades (16:13) | 0 |
| Niveles por modelo sin "posible" | 2 (Tornquist, Médanos) | 0 |
| Números sin medir en la vista de meteorólogos | 8 (índice híbrido, duración, probabilidades, confianzas) | 0 |

## Pendientes que no se tocaron (decisión de Lucas)

- Punta Alta, Ingeniero White, Cerri y Sierra de la Ventana usan el viento de una estación de
  afuera (hasta 15 km), con su nombre y distancia. La regla de Lucas dice "viento de adentro":
  falta decidir si se deja así o se muestra "sin medición".
- Bahía Blanca Noroeste (CWOP) figura a 6,7 km del centro (coordenadas que publica la estación);
  Lucas la tenía a 2 km. Si la ubicación está mal, cambia qué localidad representa.
- El acierto por fuerza del aviso ("tormenta fuerte" desde 40 dBZ) espera 30 casos del verificador.

## Viento: un solo dato y validado contra el SMN (01/12/2026, 19:12)

Arriba decía "viento 15 km/h" y la tarjeta "ráfagas 82, medio 38". La lectura de Bahía
Blanca Centro tenía 17 min cuando se miró la página, y el límite era 15: arriba se pasaba
sin avisar al modelo (15 km/h, 20 °C) y la tarjeta seguía con lo medido en otro momento.

- Las estaciones BCP publican cada 6 min (mediana; 10 el 90 % de las veces, hasta 16),
  la cadena las levanta con 2 a 7 min y la página se refresca cada ~10 min: límite 25 min.
- La tarjeta de viento usa la misma lectura que arriba (misma estación, misma hora).
- Una localidad con anemómetros propios nunca muestra el viento del modelo como "ahora":
  sin lectura reciente, lo dice.

Validación de Bahía Blanca Centro contra el aeropuerto (SMN, dato oficial), 16 horas
del 01/12 con viento de 10 km/h o más: el viento medio da 0,94 veces el del SMN (1,5 km/h
de menos, mediana). La única ráfaga oficial del día (20:00 UTC, 52 km/h) contra 56 km/h en
Centro. A las 22:00 UTC el SMN midió 39 km/h de viento medio. Las ráfagas de 70-82 km/h de
Centro son reales. Grünbein mide 0,57 veces el SMN (lugar protegido): por eso, de la zona se
toma la más alta.

## Control de todas las estaciones (01/12/2026, 19:23)

`scripts/estaciones/validacion_estaciones.py`: cada estación se compara durante horas con el
aeropuerto del SMN (las que están a 30 km o menos) o con la mediana de sus vecinas a 40 km
(las demás). Viento, temperatura, humedad y cambio de presión. Lo que no representa el lugar
no se usa (queda anotado y aparece en el control de salud); lo que todavía no se pudo comparar
se usa con la aclaración "sin validar" en la página. Arrancó con el historial guardado:

| Estación | Viento | Temperatura | Presión (cambio por hora) |
| --- | --- | --- | --- |
| Bahía Blanca Centro | validada (0,94 del SMN, 16 h) | validada (+0,6 °C) | validada |
| Grünbein | **no representa** (0,58 del SMN): no se usa | validada (-0,8 °C) | sin dato |
| Bahía Blanca Noroeste | no se usaba (aficionado); 0,57 del SMN | validada (+0,5 °C) | validada |
| Punta Alta | trabado (0) | validada (+0,7 °C) | validada |
| Villa Ventana / Arroyo Pantanoso | validadas contra vecinas | validadas | — |
| La Vitícola y el resto | sin validar (pocas horas) | según el caso | — |
