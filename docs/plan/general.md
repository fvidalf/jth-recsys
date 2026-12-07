# Plan general para la entrega final

Este documento ordena el trabajo que queda después del informe intermedio. Lo acompañan tres
planes específicos, uno por parte:

| Parte | Documento | Estado |
|---|---|---|
| Resultados finales (notebook v3) | [`resultados.md`](resultados.md) | Hecho (2026-11-30; [`cierre_v3.md`](cierre_v3.md)) |
| Póster | [`poster.md`](poster.md) | Hecho; presentado el 2026-12-03 |
| Paper | [`paper.md`](paper.md) | Siguiente: acordar secciones, figuras, tablas y anexos; luego redactar |

El plan fija el orden de las tareas, no fechas. Cada decisión de diseño acordada está en el
plan de la parte que le corresponde. Si una decisión cambia, se actualiza aquí antes de
implementarla.

## 1. Entregas que quedan

Se entregan en Canvas a las 20:00, salvo el archivo del póster, que se entrega el martes 1 de
diciembre a las 12:00. Cada hora o fracción de atraso descuenta 0,5, y
pasadas 6 horas la nota es 1,0.

| Entrega | Fecha | Peso en el proyecto | Lo que exige el enunciado |
|---|---|---|---|
| Póster (H4) | Archivo el martes 1 de diciembre a las 12:00; sesión el jueves 3 de diciembre | 10 % | Apoyo visual tipo póster con lo más importante del proyecto, en LaTeX (Overleaf) o PowerPoint. Se lleva impreso y se presenta en persona. La asistencia es obligatoria y faltar reprueba el curso. |
| Paper (H3) | Martes 8 de diciembre | 50 % | Máximo 8 páginas incluyendo referencias, en formato ACM, ICML o NeurIPS. Secciones mínimas: abstract, estado del arte, solución (opcional), dataset, metodología, análisis de parámetros, resultados, conclusiones y referencias. Autocontenido, con todo resultado y figura respaldado por código. README.md obligatorio. Bonificación por escribir en inglés, con descuento por errores. Debe incluir los comentarios de la sesión de pósters. |

Las entregas anteriores ya están evaluadas. La propuesta obtuvo nota 6,0 (91/100) y el
informe intermedio nota 6,7 (66/70). Sus comentarios están en
[`../feedback_H1_propuesta.txt`](../feedback_H1_propuesta.txt) y
[`../feedback_H2_midterm.txt`](../feedback_H2_midterm.txt). Se asume, mientras el equipo
docente no diga otra cosa, que el paper puede llevar anexos sin límite de extensión. Se usan
para piezas que no caben en el cuerpo, sin abusar.

## 2. Dónde estamos

La Etapa 1 está cerrada. El filtro por actividad de la oferta y el ensamble de regresión
logística (LR) con filtrado colaborativo (CF) se eligieron en validación, se congelaron en
`results/v2_frozen.json` y se evaluaron una sola vez en test (`results/v2_test.csv`). La
mezcla ponderada con filtro suave fijo alcanza un MRR de 0,358, frente a 0,286 de LR, con una
diferencia de +0,072 [0,061; 0,084]. TF-IDF con filtro suave aprendido alcanza 0,357 y es el
mejor en candidatos nuevos. Todo esto vive en el notebook v2.

El notebook v3 (`scripts/02_resultados_finales_v3.ipynb`) tuvo un punto de control el
2026-11-28: correcciones del feedback, perfil dinámico de la oferta, congelamiento y una
evaluación de test (la mezcla de LR, CF y el perfil llegó a 0,453 frente a 0,286 de LR). El
2026-11-30 se llevó a su versión final: escalera anidada del ensamble, sistema final elegido
entre familias de mezcla con los cuatro componentes, modelo secuencial y descomposición del CF
limpio, con un congelamiento nuevo, el notebook corrido completo desde 0 y una evaluación de
test. El sistema final (mezcla ponderada de LR, CF, TF-IDF y el perfil con el filtro
compartido) alcanza un MRR de 0,454 frente a 0,286 de LR, con una diferencia de +0,168
[0,143; 0,193]. El GRU queda bajo el perfil. El boosting quedó fuera el 2026-11-30 y se
reabrió el 2026-12-06 como prueba exploratoria, solo en validación.
Las decisiones y cifras están en [`resultados.md`](resultados.md) y la lista de trabajo en
[`cierre_v3.md`](cierre_v3.md).

## 3. Versiones de los archivos

| Archivo | Estado |
|---|---|
| `scripts/01_datos_y_validacion.ipynb` (notebook v1) | Obsoleto. Lo reemplaza el v2, que reproduce sus números. Se conserva como historia. |
| `scripts/01_datos_y_validacion_v2.ipynb` (notebook v2) | Registro congelado de la Etapa 1 y del informe intermedio. No se modifica. |
| `scripts/02_resultados_finales_v3.ipynb` (notebook v3) | Vigente y final. Proyecto completo para la entrega final, con su congelamiento y su tercera evaluación de test (2026-12-06). Ver [`resultados.md`](resultados.md). |
| `scripts/resultados_validacion.py`, `scripts/figuras_notebook.py`, `results/validacion_*.csv`, `results/figuras_notebook.csv`, `docs/anexo_H2_tarea.md` | Obsoletos. Leen el notebook v1. Se conservan como historia. |
| `scripts/check_v2_reproduces_v1.py` | Histórico. Comprobó que el v2 reproduce al v1. |
| `scripts/tfidf_campos.py`, `results/v2_tfidf_campos.csv` | Reemplazados por la sección 3 del v3 (`results/v3_tfidf_fields.csv`). Se conservan como historia. |

## 4. Principios que rigen todo el trabajo

Estos principios se suman a las reglas de protocolo de [`../../AGENTS.md`](../../AGENTS.md).

1. El notebook es el proyecto. Todo resultado, tabla y figura que se reporte se produce dentro
   del notebook, con su mecánica en `src/jth/`. Un resultado que solo existe como CSV escrito
   por un script aparte es una falta.
2. El notebook v3 se escribe en inglés, incluyendo texto, tablas y figuras, para que coincida
   con el idioma del paper.
3. Cada comparación es un escalón que cambia una sola cosa frente a un control compartido:
   mismos parámetros de filtro, misma versión de CF y mismo régimen de selección. Si una
   comparación existente mezcla cambios, se corrige corriendo la variante limpia. La original
   se mantiene reportada.
4. Los parámetros se eligen en P1, los sistemas se comparan en P2 y la configuración se
   congela con la validación completa antes de tocar test. Nunca se ajusta nada mirando test.
5. Los resultados congelados de la Etapa 1 no se modifican. El v3 tiene sus propios
   finalistas y sus evaluaciones de test. El paper no reporta cuántas fueron (`paper.md`,
   ítem 11).
6. Cada sección del notebook se lee como lo que se sabe hasta ese punto, sin citar resultados
   posteriores como ya obtenidos.
7. Se prueban pocas variantes. Una variante entra solo si responde una pregunta de
   investigación concreta.

## 5. Orden general

1. Resultados finales en el notebook v3, según [`resultados.md`](resultados.md). Las tareas
   que no dependen de la revisión bibliográfica van primero.
2. Póster, según [`poster.md`](poster.md). Puede comenzar antes de que el v3 esté completo,
   con los números del v2 como provisionales, y se actualiza cuando lleguen los del v3.
3. Paper, según [`paper.md`](paper.md), incorporando los comentarios de la sesión de pósters.

La revisión bibliográfica descriptiva está en `docs/revision_bibliografica.md`, con sus
entradas verificadas en `references/revision.bib`. No contradice el diseño acordado. Precisó
dos puntos que ya están incorporados en [`resultados.md`](resultados.md): la adaptación de
GRU4Rec a candidatos nuevos (§5) y los detalles del boosting (§7). Es la base del estado del
arte del paper.

## 6. Feedback del informe intermedio y dónde se resuelve

| Punto del feedback | Decisión | Dónde |
|---|---|---|
| El filtro no se reporta sobre todos los modelos de referencia | Los resultados de validación ya existen. Van como tabla anexo, y el texto dice que no pasaron a test por quedar muy bajo LR | Resultados §3, paper |
| Falta un control que ordene solo por actividad | Dos controles con score base constante, pareados con los finalistas de TF-IDF en test | Resultados §3 |
| El filtro aprendido sobre LR se compara contra LR sin filtro | Escalera para cada modelo base: sin filtro, luego fijo, luego aprendido. LR + SA frente a LR + SF es un resultado negativo claro | Resultados §3, paper |
| La ganancia del ensamble viene de los candidatos con historial | Se reporta así. En candidatos nuevos el ensamble es LR + SF por construcción | Resultados §6, paper |
| Evaluar en test TF-IDF sin `job_category` ni `expertise_area` | Escalones pareados contra los finalistas de TF-IDF | Resultados §2 y §3 |
| Aclarar el CF limpio y su relación con el 0,119 del paper | Se explica en palabras. La descomposición en código es la tarea de menor prioridad | Resultados §11, paper |
| Indicar período y filtro de las Figuras 5 y 6 | Se rehacen como una figura de análisis de parámetros, con P1 y P2 | Resultados §9 |
| Consultas con más de una oferta relevante | Se declaran con sus cifras | Resultados §1, paper |
| Justificar el cambio de "vigente" a "recibir un proceso nuevo" | La vigencia no es observable y la actividad coincide con la tarea | Paper |
| Bibliografía reciente de empleo y cold-start | Revisión bibliográfica hecha (`docs/revision_bibliografica.md`) | Paper |
| Discutir si alcanza el tiempo para la Etapa 2 | No aplica a la entrega final | — |
