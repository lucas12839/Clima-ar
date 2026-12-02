# ClimaAR — instrucciones para trabajar en este repo

## Decisiones fijas
- Detector de tormentas en tiempo real para Bahía Blanca. Radar RMA10 (SINARAME, ZH MAX, PNG nativo), alcance 240 km.
- Escala de dBZ (corregida el 01/12/2026): `scripts/decodificador_rma10_dbz.py` es la ÚNICA conversión de índice de paleta a dBZ (0,445 dB por índice, -15 dBZ en el 51; medida con la leyenda oficial y el piso de ruido del radar). No escribir otra fórmula. Los cortes que se habían ajustado sobre la escala vieja están convertidos con `escala_vieja_a_dbz` (mismos píxeles); la fórmula de lluvia usa `dbz_para_lluvia` hasta recalibrar con pluviómetros (plan 2, bloque 4).
- **Sin modelos entrenados, sin revisión manual de celdas, sin DGMR/MetNet.** Todo por reglas y física. No agregar `joblib`, `scikit-learn` ni `torch`.
- SINARAME publica cada ~10 min y a veces llega con 30 min o más de atraso.
- El detector corre como servicio systemd en un VPS (consulta cada 30 s). GitHub Actions solo vigila.

## Reglas de trabajo
- `main` = producción. Nunca commitear directo a `main`: rama + pull request.
- Los bots de Actions commitean datos en `data/` constantemente; los PR de código no deben tocar `data/` salvo que sea el objetivo.
- Antes de abrir un PR: `python -m pytest -q` y correr los workflows reales en una copia del repo con `herramientas/emular_workflow.py` (ejecuta los pasos `run:` y sus validaciones; saltea los que necesitan GitHub o red):
  `python herramientas/emular_workflow.py <copia> .github/workflows/climaar-intelligence.yml $(which python) --desde "Conectar RMA10" --hasta "Validar integridad"`
- Probar siempre los dos casos: con tormenta y **sin actividad** (sin núcleos, nowcast `actividad: false`, sin principal).
- Cambios de detección o seguimiento (procesador, máscara, seguimiento): correr el banco de pruebas y mostrar sus números contra main antes de unir: `python herramientas/banco_pruebas.py` (casos en `herramientas/banco_pruebas_casos.json`; lo real y lo falso lo dice el satélite guardado). No se une si baja la detección de tormentas reales.
- Mantener los contratos de archivos JSON que leen la API, Intelligence y `validar_integridad_climaar.py`.

## Antes de cerrar cualquier punto (auditoría 20/11/2026, `docs/AUDITORIA_2026-11-20.md`)
- Mirar `data/ia/salud_cadena.json` en main (control de salud de cada ciclo): sin alertas nuevas.
- Edad de los datos: usar `scripts/estaciones/frescura.py` y calcular la edad **al usar** el dato, nunca confiar en una marca "fresca" guardada antes.
- Un archivo de estado lo escribe **un solo** programa (el capturador no toca el estado del seguimiento).
- Números de tormenta: nunca vuelven atrás; todo lo que compara una tormenta entre ciclos debe controlar que sea la misma.
- Relojes: GitHub corre los programados cada 10 min solo ~3 veces por día; lo que tenga que correr seguido va encadenado (como `climaar-cwop.yml`) o lo dispara el detector.
- Nada nuevo se calcula para tirarlo: si nadie lo lee o no se guarda, no va.
- Descarga corta (`fetch-depth: 1`), Python 3.12, versiones fijas en `requirements.txt`, JSON grandes compactos.

## Regla para todo lo que se muestra (plan de trabajo 2, 01/12/2026)
La página es simple y el trabajo va por dentro. Cada cosa que se muestra cumple:
1. **Criterio escrito:** qué fuentes usa, qué cortes y por qué (razón física), en el docstring del programa.
2. **Fundamento medido:** su acierto sale de `scripts/verificador.py` (verificador único → `data/ia/verificador/resumen.json`). Con menos de 30 casos dice "sin medir"; con 6 de cada 10 o menos, "posible". Nunca un número sin medir.
3. **Más de una fuente:** una sola regla no decide (por ejemplo, el ambiente del modelo pesa solo si el satélite o el radar ven algo).
4. **Decisión con el último dato:** cada aviso sabe de qué hora es cada dato; un dato viejo o fuentes que se contradicen no se informan como ciertos.
5. **Página simple:** arriba, qué llega, a qué hora y con qué acierto; lo técnico, detrás de "ver más".

**Exprimir cada herramienta hasta su techo (regla de Lucas, 02/12/2026):** cada herramienta se mejora hasta donde dan la tecnología y los datos reales, sin exagerar nada ni inflar un número para llegar al 100 %. Cuando una herramienta llega a su techo, se dice cuál es y por qué (por ejemplo: atraso de SINARAME, sin Doppler, pocas estaciones).

Todo aviso nuevo que se muestre se registra en el verificador (`dichos()`), con su regla de "qué pasó" escrita, en el mismo PR.

## Ciclo
detector → `probar-radar-smn.yml` (captura, dBZ, seguimiento) → `climaar-intelligence.yml` (nowcast, georreferenciación, evolución, fusión, Storm Engine, decisión, integridad) → `climaar-calidad.yml`.
