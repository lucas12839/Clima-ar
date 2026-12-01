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
