# Medición base del plan de trabajo 2 (bloques 2 y 3, 01/12/2026)

La regla para juzgar todo lo demás. Números medidos con datos reales; nada estimado.

## Anticipación real del aviso de llegada (noviembre)

`herramientas/medidor_anticipacion.py`: la cuenta regresiva de llegada de producción
(`localidades_radar.llegadas` con el flujo óptico) repetida sobre las 3.587 imágenes de
radar del 01/11 al 01/12, en las 7 localidades. La anticipación se cuenta desde que el
aviso se podía ver en la página (llegada de la imagen de SINARAME + 3 min del ciclo;
atraso mediano 19,9 min desde la hora del radar), nunca desde la hora del radar.

| | Llegadas | Avisadas a tiempo | Anticipación mediana (25-75 %) | Tarde | Sin aviso | Falsas alarmas |
| --- | --- | --- | --- | --- | --- | --- |
| Lluvia (15,6 dBZ) | 341 | 48 % | 20 min (10-40) | 20 | 157 | 77 % (764 de 989) |
| Tormenta (26,2 dBZ) | 182 | 52 % | 20 min (9-30) | 15 | 73 | 74 % (360 de 487) |

Límites: lo que "pasó" sale del radar solo (con la máscara fija de ecos falsos); los ecos
falsos que se mueven de noche pueden contar como llegadas. Detalle por localidad y cada
llegada en `data/ia/medidor/anticipacion.json`.

Desde el 01/12 cada ciclo guarda lo que la página muestra (`scripts/registro_avisos.py`,
`data/ia/medidor/avisos/`) y dos veces por día se compara con lo que llegó
(`climaar-calibracion.yml` → `data/ia/medidor/vivo.json`): la frase "¿se acerca algo?" y
la cuenta regresiva de tormenta, cada una por separado, con la hora en que se vio de verdad.

## Lo que decía "sin medir" (`herramientas/medir_tabla.py` → `data/ia/medidor/tabla.json`)

- Seguimiento (20/11 al 01/12, 6.449 pasos de una tormenta a la imagen siguiente): 62,7 %
  sigue con su número; 2,8 % cambia de número; 21,7 % se une a otra; 11,1 % son tormentas de
  26 dBZ o más que desaparecen sin nada cerca (a revisar en el bloque 4).
- Modelo europeo contra el aeropuerto (1.121 horas): temperatura +0,7 °C de sesgo y 2,1 °C de
  error medio; punto de rocío +1,0 y 1,5 °C; viento 4,9 km/h de menos y 6,6 km/h de error
  medio (15 km/h en el 10 % peor).

## Bloque 4: limpieza, detección y seguimiento (01/12/2026)

**Qué era de verdad el 11,1 % de "tormentas perdidas"** (20/11 al 01/12, `data/goes19/historial`,
lo real y lo falso lo dice el satélite de cada tormenta): de 723 tormentas de 26 dBZ o más que
desaparecen sin nada cerca, 299 eran ecos falsos (tope tibio, sin rayos) y 88 dudosas. De las 336
reales, 196 se apagaron de verdad (en la imagen siguiente no hay 26 dBZ donde tenían que estar) y
140 (2,2 % de los pasos) seguían con eco y el seguimiento las soltó. Desde el 27/11, con el control
por satélite, la producción tiene 0 a 22 tormentas falsas por día (antes, hasta 377).

**Cambios** (banco de pruebas contra main, 9 casos, 3.419 pasos de una tormenta a la imagen siguiente):

| | main | este cambio |
| --- | --- | --- |
| Tormentas reales detectadas | 99,3 % | 99,3 % |
| Celdas falsas / fuertes falsas (sin satélite) | 878 / 585 | 878 / 585 |
| Tormentas que cambian de número | 96 (2,8 %) | 31 (0,9 %) |
| Saltos de más de 120 km/h con el mismo número | 77 | 73 |
| Error de posición a 10 min (promedio de los casos) | 4,1 km | 4,2 km |
| Error de posición a 30 min | 11,7 km | 11,0 km |
| Llegadas avisadas | 10 | 10 |

1. Una tormenta conserva su número aunque cambie mucho de tamaño o de forma (dos celdas que se
   juntan, una que crece o se achica), si el lugar donde tenía que estar cae adentro de la más
   grande de las dos. Así se perdía el historial de crecimiento y movimiento.
2. Tormenta 673 (24/11, 03:50 a 04:20 hora de Argentina): un eco sin nube que faltó en una imagen
   y "reapareció" a 34 km en 20 min (102 km/h) con el mismo número. Ahora una tormenta que faltó
   solo se recupera si llegó a una velocidad real (70 km/h o menos; el 99 % de las tormentas
   seguidas en el banco va a 65 km/h o menos).
3. El dBZ máximo de cada núcleo suma los píxeles que la clasificación por color deja afuera (41,1 a
   42,9 dBZ y 54,1 a 74,6 dBZ). El 10 % de los núcleos del 20 y 30/11 decía menos de lo que tenía
   (por ejemplo 53,2 en vez de 57,6). La detección sigue por color: pasarla a dBZ cortaba distinto
   las celdas y perdía 4 tormentas reales del 30/11 en el banco, así que no entra.

Límites: el banco corre sin satélite (no hay acceso al histórico de GOES desde acá), así que las
celdas falsas son las del caso "satélite caído". El 27/11 una de las 3 llegadas del banco se avisó
con 20 min en vez de 30 (la anticipación del banco sale del movimiento de cada tormenta; el aviso
de la página usa el flujo óptico, que no cambia).

## Bloque 5: movimiento (01/12/2026)

`herramientas/medir_error_movimiento.py` repite 9 días de noviembre (1, 3, 5, 12, 13, 20, 27, 28 y 30)
imagen por imagen con el movimiento de producción y compara dónde se pronosticó cada tormenta con
dónde estuvo de verdad la misma tormenta (con el seguimiento del bloque 4).

| Plazo | Casos | Error mediano | 8 de cada 10 casos, a menos de |
| --- | --- | --- | --- |
| 10 min | 8.525 | 4,7 km | 11,1 km |
| 20 min | 7.216 | 8,9 km | 17,9 km |
| 30 min | 6.142 | 12,2 km | 23,5 km |

Por tipo (error mediano a 10 / 20 / 30 min): chicas (menos de ~50 km²) 5,1 / 10,1 / 13,4 km;
medianas 3,7 / 7,2 / 10,9 km; grandes 6,0 / 9,8 / 13,0 km (su centro salta cuando cambian de
forma). La edad casi no cambia nada (1-2 imágenes: 12,9 km a 30 min; 6 o más: 12,1 km), así que
no se ajusta por edad. Hasta 100 km del radar: 12,3 km a 30 min; más lejos: 12,2 km.

Cambio: el margen de lugar de cada tormenta (`incertidumbre_km`, el que llega a la página) pasa de
un número fijo por plazo a la mediana medida para su tamaño. Con el número fijo, la tormenta quedaba
adentro del margen entre el 39 % (grandes, 10 min) y el 65 % (medianas, 30 min) de las veces; ahora,
en el 50 % para todos los tamaños y plazos (es la misma muestra con la que se midió: se va a
controlar con los casos nuevos).

El movimiento en sí no se cambia: la edad no cambia el error, y el error de las grandes viene de
que su centro salta, no de la velocidad.

## Bloque 6: un solo aviso de llegada (01/12/2026)

**Qué se ve hoy.** Desde el 20/11 la llegada que muestra la página sale del pronóstico en capas (5b:
tormenta o lluvia a 10 km o menos de la localidad, grado "probable"), no de la cuenta por flujo óptico
que repite el medidor (`herramientas/medidor_anticipacion.py`). El 5b se controla solo en vivo
(`validacion_automatica.llegadas_proxima_hora`): tormenta, 579 avisos, 6 de cada 10 se cumplieron;
lluvia, 1.102 avisos, 7 de cada 10.

**Qué cambia el acierto** (noviembre, cuenta por flujo óptico, 3.588 imágenes, contado desde que el
aviso se pudo ver en la página): la fuerza de lo que llega. Tormenta que llega con 40 dBZ o más: 61 %
de 64 avisos, ~20 min de aviso real; 35 a 40 dBZ: 45 % de 80, ~10 min; menos de 35: 26 % de 434, ~20
min. Lo que el radar pone a 20 min o menos se ve en la página cuando ya está llegando (el radar viene
con ~20 min de atraso). Pedir que el aviso se repita en dos imágenes seguidas baja las falsas alarmas
(74 % → 53 %) pero avisa muchas menos llegadas (52 % → 30 %): no entra. Esconder las de menos de 35
dBZ: falsas 74 % → 55 %, avisadas 52 % → 28 %: no entra (decisión de Lucas: se muestran todas, cada una
con su acierto).

**Cambio.**
1. `nowcast_capas.py`: cada aviso del 5b guarda la fuerza de la tormenta que llega (fuerte 40+ dBZ,
   moderada 35-40, débil) y la verificación en vivo cuenta el acierto de cada fuerza y el error de la
   hora de llegada (`validacion_automatica.hora_llegada`).
2. `motor_decision_climaar.py`: un solo aviso por localidad (`aviso_llegada`): tormenta, si no lluvia,
   con minutos desde ahora y el acierto medido en vivo. El de su fuerza recién con 30 avisos; antes, el
   de todas las tormentas, y se aclara. El margen de la hora, también con 30 casos.
3. La página muestra ese aviso y no repite la frase de lluvia o tormenta.

## Bloque 8: formación de tormentas (01/12/2026)

`herramientas/verificar_formacion.py` con la escala de dBZ corregida, del 20/11 al 01/12 (registros de
`data/ia/formacion/` y radar guardado). Acierto = eco de tormenta NUEVO en la misma nube (12 km, 60 min
desde la imagen del satélite); si ya había eco ahí, no cuenta.

| Regla | Acierto | Mitades (20-25/11 · 26/11-1/12) |
| --- | --- | --- |
| Nube cualquiera (base) | 8 % (352 de 4.346) | 5 % · 12 % |
| Eco débil o rayos + tope ≤ -20 °C + CAPE ≥ 500 (la regla de los dos grados que se ven) | 74 % (72 de 97) | 44 % · 77 % |
| Lo mismo con tope ≤ -30 °C | 73 % (51 de 70) | 57 % · 75 % |
| Solo satélite: CAPE ≥ 1000 y enfría 10 °C en 20 min (en paralelo, no se ve) | 25 % (22 de 89) | — · 25 % |

- El eco aparece ~12 min después de la imagen del satélite que dio el aviso (mediana). La página lo
  muestra ~27 min antes de que el radar lo deje ver (el radar llega con ~20 min de atraso). Solo el
  aviso por satélite solo da ~32 min, pero acierta 1 de cada 4: sigue sin mostrarse.
- El 94 % y el 61 % del 30/11 separaban "inminente" de "probable" con el índice de elevación del GFS,
  que no se guardaba: no se puede volver a medir. Desde ahora se guarda en cada registro ("li").
- Los grados guardados del 20 al 30/11 son de reglas viejas (grado 3 guardado: 57 %); no sirven para
  juzgar la regla de hoy.
- Las mitades difieren mucho (44 % y 77 %): con 97 casos todavía no es un número firme.

Cambio: cada grado muestra en la página su acierto medido en vivo por el verificador único ("sin
medir" hasta 30 casos), con la misma regla estricta (núcleo nuevo a 15 km en 60 min; si ya estaba, no
cuenta). La lectura del radar del aviso usa la conversión única de dBZ (había una copia de la fórmula).

### Bloque 8, segunda parte: ambiente corregido con estaciones y satélite (02/12/2026)

Cómo lo hacen los servicios grandes (análisis de mesoescala del SPC): perfil del modelo en altura con
la superficie MEDIDA. `scripts/ambiente_corregido.py` levanta una burbuja de aire de superficie hasta
500 hPa (Bolton y ascenso húmedo paso a paso; da lo mismo que MetPy con 0,1 °C de diferencia) con la
temperatura de la estación confiable más cercana (40 km, edad calculada al usarla) y su humedad si la
mide; arriba, la temperatura de 500 hPa del ECMWF. Resultado: índice de elevación (IE). No se calcula
CAPE: el modelo que se lee trae temperaturas solo hasta 500 hPa y una CAPE cortada sería inventada.

`herramientas/medir_ambiente_formacion.py` reconstruye el ambiente de cada aviso con los archivos que la
cadena tenía ANTES de esa hora (historia de git: modelo cada ~2 h, estaciones cada ~9 min, satélite cada
~18 min). 207 nubes con eco débil o rayos y tope <= -20 °C, del 20/11 al 02/12, verificación estricta:

| Regla | Acierto | Mitades (20-26/11 · 27/11-2/12) |
| --- | --- | --- |
| Base (eco débil o rayos + tope <= -20) | 56 % (116 de 207) | 37 % · 68 % |
| Base + CAPE >= 500 (los dos grados de antes) | 72 % (73 de 101) | 44 % · 75 % |
| Base + CAPE >= 500 + IE corregido <= -2 → **inminente** | **80 % (45 de 56)** | 4 de 8 · 41 de 48 |
| Base + CAPE >= 500 + IE corregido sobre -2 → **probable** | 62 % (28 de 45) | 0 de 1 · 28 de 44 |
| Base + CAPE < 500 → vigilancia | 41 % (43 de 106) | 36 % · 50 % |
| Con estación a 40 km: IE corregido <= 0 / > 0 | 67 % (16 de 24) / 26 % (6 de 23) | — |
| Con estación a 40 km: IE del modelo solo <= 0 | 47 % (9 de 19) | — |
| Satélite contradice (5 casos) / coincide (11) | 100 % / 73 % | — |
| Índice del GFS (guardado desde 01/12): <= -2 / > -2 | 1 de 2 / 2 de 14 | — |

- "Inminente" antes dependía del índice del GFS, que casi nunca estaba (2 veces en 16 nubes con dato).
  Ahora usa el IE corregido, que está siempre (con o sin estación).
- Donde hay estación cerca, lo medido separa mejor que el modelo solo (26 % contra 67 %), pero son 47
  nubes de 207: es el techo de hoy (humedad medida solo en Bahía Blanca y Cerri: 7 casos).
- El control con el satélite no separó aciertos (las 5 veces que contradecía se formó igual): en el aviso
  de formación se guarda para medir y no cambia el grado. En la página, el ambiente dice "no es seguro"
  cuando el satélite mide otro ambiente o cuando, con lo medido en superficie, el aire está estable y el
  modelo dice favorable (regla 4: fuentes que se contradicen no se informan como ciertas).
- El acierto que muestra la página para cada grado lo mide en vivo el verificador, desde cero con la
  regla nueva ("sin medir" hasta 30 casos).
- Ventaja: el eco aparece ~12 min después de la imagen del satélite (mediana); la página lo muestra
  ~27 min antes de que el radar lo deje ver.

## Rayos: qué viene después de un salto (02/12/2026)

Pedido de Lucas: una tormenta eléctrica intensa puede traer solo rayos, o rayos y lluvia, sin
ráfagas ni granizo. `herramientas/medir_salto_rayos.py` midió, con cada tormenta guardada del 20/11
al 02/12 (`data/goes19/historial`) y las estaciones de esos días, qué vino después de cada salto de
rayos, contra tormentas con 3 o más rayos por minuto sin salto (un salto por tormenta cada 30 min):

| | Saltos | Núcleo nuevo de 55 dBZ (radar, 30 min) | Radar crece 5 dBZ | Ráfaga de 70 km/h (estación a 25 km, 1 h) | Solo rayos |
| --- | --- | --- | --- | --- | --- |
| 2σ de Schultz (10 rayos/min) | 24 | 0 de 5 | 14 % | 0 de 1 | 27 % |
| 2σ (3 rayos/min) | 97 | 9 de 38 | 29 % | 1 de 17 | 39 % |
| Duplica (la regla de la tarjeta) | 92 | 9 de 31 | 24 % | 1 de 20 | 38 % |
| Sin salto, 3 o más rayos/min | 370 | 43 de 171 | 31 % | 4 de 75 | 42 % |

Lluvia fuerte medida (15 mm en 1 h) no hubo en ningún grupo con estación cerca. El salto no anticipa
nada más que tener muchos rayos. Cambios:

- El salto ya no sube la tormenta eléctrica a "severa" ni dice "puede traer granizo o ráfagas"; queda
  como dato ("aumento brusco de rayos"). Tampoco cuenta como "creciendo" en el nowcast en capas.
- "Severa" es lo que mide el índice: rayos muy frecuentes (10 o más por minuto a 30 km o menos), con
  una segunda fuente (núcleo de 50 dBZ en el radar o tope de -60 °C).
- El verificador controla que los rayos frecuentes sigan en la hora siguiente (que no sea un destello
  falso) y cuenta aparte qué vino después en la localidad: solo rayos, lluvia fuerte o ráfaga. La
  página lo muestra en la lista de aciertos. Cuenta desde cero con la regla nueva.
- Techo: pocas estaciones (17 a 20 saltos con estación cerca) y sin medición de granizo; con más
  casos se podrá decir qué trae una tormenta con muchos rayos.

## GOES-19: ¿el tope que se calienta anticipa que la tormenta se debilita? (02/12/2026)

`herramientas/medir_tendencia_topes.py`, con cada tormenta guardada del 20/11 al 01/12 (3.953 pasos de
10 min de la misma tormenta): cambio del tope (p10 del canal 13) entre dos imágenes y qué hizo el radar
en los 30 min siguientes (se debilita: el núcleo baja 5 dBZ o la tormenta se apaga lejos del borde;
crece: sube 5 dBZ).

| Tope | Casos | Se debilita | Crece |
| --- | --- | --- | --- |
| Todas | 3.953 | 42 % | 23 % |
| Se calienta 3 °C o más en 10 min | 401 | 38 % | 24 % |
| Se calienta 6 °C o más | 211 | 40 % | 23 % |
| Se calienta 2 imágenes seguidas | 80 | 40 % | 20 % |
| Estable | 2.941 | 42 % | 21 % |
| Se enfría 3 °C o más | 611 | 39 % | 28 % |

Tampoco anticipan el debilitamiento el píxel más frío, los rayos que caen a la mitad o se apagan, ni el
radar que ya bajó (35 %: las tormentas suben y bajan). Con imágenes cada 10 min, el yunque frío queda
arriba un rato después de que la celda se apaga, y la celda que se apaga suele dar paso a otra al lado.

Resultado: **no se puede anticipar el debilitamiento con lo que tenemos** (techo). Enfriarse apenas sube
la chance de crecer (28 % contra 21 %, igual en las dos mitades): ya se usa donde sirve, en el aviso de
formación (nubes sin eco todavía). En la lista de tormentas de la página se muestra solo el dato medido
("se enfrió 4 °C en 10 min" / "se calentó..."), sin decir qué va a pasar.
