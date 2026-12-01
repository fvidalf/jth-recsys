# Plan del póster

Parte del [plan general](general.md). Define qué tiene el póster, cómo se ve y cómo se arma.

**Estado (2026-12-01).** Póster completo en la rama `poster-final`: los siete bloques, el título,
el sello UC y el QR. Cada bloque cabe en su alto fijo (holgura medida de 0,2 a 1 cm). Lo revisó
Codex en modo adversarial (5,8/7 en la primera pasada). Se aplicaron sus hallazgos que se
sostienen frente al código y los CSV (§9). Las fuentes están en [`poster/`](../../poster/) y se
compilan con `lualatex poster.tex` desde esa carpeta (§8). Las cifras salen del notebook v3
final, ya en `main` (§7).

## 1. Requisitos

- Apoyo visual tipo póster de conferencia con lo más importante del proyecto, en LaTeX
  (Overleaf) o PowerPoint.
- Entrega del archivo: martes 1 de diciembre, 12:00.
- Sesión: jueves 3 de diciembre, en persona y con el póster impreso. La asistencia es
  obligatoria; faltar reprueba el curso.
- Los comentarios de la sesión se incorporan al paper. Ese día alguien del grupo los anota.
- Lleva el link al repositorio, como toda entrega.

## 2. Referencias revisadas

Revisamos las plantillas del profesor (`RecSysPUC-2026-2/posters/plantillas y ejemplos`) y
los pósters de 2025-1, 2025-2 (`RecSysPUC-2026-2/posters`) y 2026-1
(`RecSysPUC-2026-1/posters/posters_2026-1`).

| Fuente | Secciones | Columnas | Observaciones |
|---|---|---|---|
| Profesor (8) | 6 a 10, típico 7 | 3 o 4, a menudo una más ancha para lo principal | Orden fijo: motivación, datos, método, resultados, conclusiones, referencias. Las exportadas de pptx descuadran texto |
| Alumnos 2026-1 (17) | 6 a 18; los que mejor se leen, 7 a 9 | Mayoría 3 | Ninguno tiene trabajo relacionado. Seis traen un ejemplo cualitativo |

Modelos a seguir:
- G01 y G04 de 2026-1 y G16 de 2025-2, por diagramación, estilo y contenido. Los tres están
  hechos en LaTeX con el tema Gemini, igual que G13 de 2026-1.
- G03 de 2026-1, por su diseño, aunque es denso en contenido.
- G11 de 2025-2, por su diagrama de método: cajas en paralelo que llegan a una etapa de
  agregación, con las variantes probadas a la vista. Inspiró nuestro diagrama (§6.3).

A evitar:
- Muros de texto (G11, G12 y G16 de 2026-1).
- Exceso de secciones con letra pequeña (G09 de 2026-1).
- Cifras grandes sin contexto arriba (G02 de 2026-1). Lo grande se lee primero y quien llega
  todavía no sabe qué significa.
- Tablas con muchos decimales y espacio vacío (G05 de 2026-1).

Títulos de sección. Casi todos usan títulos simples ("Introducción", "Datos", "Metodología",
"Resultados", "Discusión", "Conclusiones"). Los proyectos más parecidos al nuestro (protocolo,
señales temporales, híbridos: G03, G06, G09 y G15 de 2026-1; G05, G08 y G16 de 2025-2) dividen
los resultados según la pregunta que responden. Ninguno es de recomendación de empleos.

## 3. Formato y herramienta

- A0 horizontal: 118,9 × 84,1 cm. Los pósters de 84,1 × 59,4 cm del semestre pasado son A1,
  con la misma proporción, así que la diagramación sirve para ambos tamaños.
- LaTeX con Beamer y `beamerposter`, sobre el tema libre Gemini
  (`github.com/anishathalye/gemini`, licencia MIT, copia en `poster/LICENSE-gemini.md`). Se le
  cambiaron el color, el encabezado, el pie y los bloques. Compila con lualatex.
- Por qué LaTeX:
  - el PDF compilado es exactamente el que se imprime;
  - en el repo quedan solo archivos de texto livianos;
  - pptx convertido a PDF descuadra el texto, como en varias plantillas del profesor.
- Idioma: la sesión es en Chile y en español, así que se imprime y se presenta la versión en
  español (`poster/poster_es.tex`, decidido el 2026-12-01). La versión en inglés
  (`poster/poster.tex`) se mantiene porque calza con el paper. Las dos tienen el mismo diseño y
  las mismas cifras, y las figuras en español son copias con sufijo `_es`. El español sigue
  `docs/report_style.md`, con coma decimal, punto de miles, intervalos [a; b] y términos en
  inglés en cursiva. Un cambio de contenido se hace en ambas versiones.

## 4. Diagramación

Medidas sobre A0, tal como están en `poster/beamerthemeg5.sty` y `poster/poster.tex`. Se
ajustan al verlo impreso.

```
┌──────────────────────────────────────────────────────────────────────────┐
│ [logo UC]   Título (1–2 líneas)                                          │ encabezado
│             Autores · PUC Chile · IIC3633 Recommender Systems 2026-2     │ 12 cm
├────────────────────┬──────────────────────────────┬──────────────────────┤
│ Motivation         │ Method                       │ Analysis             │
│                    │                              │                      │
│                    │                              │                      │
├────────────────────┤                              │                      │
│ Data and protocol  │                              ├──────────────────────┤
│                    ├──────────────────────────────┤ Conclusions and      │
│                    │ Results                      │ future work          │
│                    │                              ├──────────────────────┤
│                    │                              │ References           │
├────────────────────┴──────────────────────────────┴──────────────────────┤
│ github.com/fvidalf/jth-recsys [QR]  ·  IIC3633 2026-2  ·  Group 5        │ pie 3 cm
└──────────────────────────────────────────────────────────────────────────┘
```

| Elemento | Medida |
|---|---|
| Márgenes exteriores, separación entre columnas y entre bloques | 2,5 cm |
| Encabezado | 12 cm de alto, ancho completo |
| Pie | 3 cm de alto, ancho completo |
| Columnas | 30 % / 40 % / 30 % del ancho útil (≈ 33 / 44 / 33 cm) |
| Columna izquierda | Motivation 45 % del alto, Data and protocol 55 % |
| Columna central | Method 54,5 %, Results 45,5 % (≈ 28 cm) |
| Columna derecha | Analysis 51 %, Conclusions 31,5 %, References 17,5 % |

- Cada bloque tiene alto fijo (entorno `posterblock`). Si el contenido se pasa, pisa al bloque
  de abajo: hay que mirar el render después de cada cambio. `\showguidestrue` dibuja el
  contorno de cada bloque para diagramar.
- Se lee por columnas, de izquierda a derecha. Los bloques no se numeran.
- Texto total: entre 700 y 900 palabras.
- Qué figuras, tablas o diagramas lleva cada bloque se decide con el equipo, viéndolo
  renderizado. Un bloque lleva figura solo si la necesita.
- Results quedó con poco alto porque Method necesita el diagrama y su texto. Si Results no
  cabe, la primera opción es sacar la ecuación de Method (libera ≈ 4 cm). La segunda es
  mover parte de Results a la columna derecha.

## 5. Estilo

Colores (definidos en `poster/beamercolorthemeg5.sty`):

| Uso | Color |
|---|---|
| Encabezado y pie, títulos de bloque, cifras destacadas | azul oscuro `#1B3A5C` |
| Acento: línea bajo los títulos, estrella del sistema final, nuestro sistema en las figuras | naranjo `#E07A1F` |
| Modelos de referencia en las figuras | grises `#7F7F7F` y `#BFBFBF` |
| Texto | `#222222` sobre fondo blanco |
| Diagrama del método, una por etapa | azul `#3C78B4` (modelos), verde azulado `#2A9D8F` (mezcla), morado `#7D5BA6` (filtro) |

Azul y naranjo se distinguen con daltonismo. Las figuras del notebook deben usar los mismos
valores.

Tipografía:
- Raleway en los títulos y Lato Regular en el texto (Gemini usa Lato Light, que impreso se ve
  muy delgado). Las matemáticas van en Fira Math, una sans que combina con Lato.
- Tamaños impresos: título 100 pt, títulos de bloque 50 pt, texto 28 pt, pies de figura
  24 pt, referencias 20 pt. El plan decía ≈ 30 pt para el texto; se bajó a 28 para que la
  columna izquierda cupiera.

Texto:
- Párrafos breves y conectados, en inglés. Nada de frases en negrita que hacen de subtítulo, ni
  listas si el contenido no es de verdad una lista.
- Sin punto y coma. Se usan conectores, y cada oración deja claro quién es el sujeto.
- Cada término se define antes de usarlo, y se dice qué hacemos antes de hablar de métricas.
- La negrita se usa con mucha mesura, solo en lo que hace falta para entender el póster
  completo. Hoy: la tarea ("recommend jobs to candidates"), el objetivo ("beat LR under the
  paper's own protocol"), qué es una consulta ("query") y los dos grupos de candidatos
  ("warm", "new").
- Las cifras clave dentro de una oración van con `\stat{}` (negrita azul). Cada observación de
  Motivation va seguida de su pregunta, con `\observation{}`.
- Se usan los nombres del notebook para los mecanismos ("weighted blend", "blend by history
  bin", "learned blend", "hard", "fixed soft", "learned soft", "dynamic job profile"), los
  mismos en la figura y en el texto.

Figuras:
- Se exportan en PDF vectorial al tamaño físico que ocupan en el póster, para que la letra
  impresa tenga el tamaño real (≥ 24 pt).
- Sin título interno (el pie cumple esa función), sin bordes superior ni derecho, con grilla
  horizontal tenue.
- Etiquetas directas sobre las series en vez de leyenda, cuando sea posible.
- Intervalos de 95 % como barras de error.
- Candidatos con historial y nuevos van en dos paneles, no en dos colores.
- En inglés, con punto decimal.
- Los diagramas esquemáticos (como el del método) se dibujan en TikZ dentro del póster. Las
  figuras con datos salen del notebook.

Tablas:
- booktabs, tres decimales, el mejor valor en negrita y los intervalos en letra menor.
- Máximo unas seis filas por tabla.

## 6. Contenido por bloque

Dice qué información va en cada bloque. Las cifras de 6.4 a 6.6 son del v3 final y vienen
de `results/v3_test.csv`, `results/v3_test_ladders.csv` y `results/v3_frozen.json`. Cada cifra que entre al póster lleva un comentario en el `.tex` con su
archivo y sección del notebook, como en los bloques ya escritos.

### 6.1 Motivation (columna izquierda, arriba): listo

El problema (c2j en JTH), por qué es difícil (vida corta de ofertas y candidatos, cold start
continuo, LR cae de 0.283 a 0.031 MRR sin variables temporales) y el objetivo: superar a LR con
el protocolo del paper y medir qué aporta cada parte. Siguen tres observaciones de validación,
cada una con su pregunta:
- 87 % de las ofertas relevantes tuvo un proceso en los 30 días previos, ventana que tiene el
  2 % del catálogo → Q1, filtro por actividad.
- CF saca 0.037 MRR en candidatos nuevos frente a 0.350 de LR, pero gana en los que tienen
  historial → Q2, mezcla.
- 90 % de las ofertas relevantes ya tiene historial, frente a 34 % de los candidatos → Q3,
  modelo construido con los candidatos recientes de cada oferta.

Fuente: v3 §1.3 y §2.2 (las salidas no cambiaron entre el punto de control y el v3 final).
Hecho (2026-12-01): Q2 pasó a "Does blending models add to the filter?", porque la mezcla final
tiene cuatro modelos. Las etiquetas Q1–Q3 son ahora círculos azul oscuro (`\qtag`), los mismos
del diagrama, de la figura de Results y de Conclusions.

### 6.2 Data and protocol (columna izquierda, abajo): listo

Cifras de JTH, tabla de los cuatro bloques (train, P1, P2, test) con periodo, consultas y uso,
definición de consulta como par $q=(c,t)$, catálogo $J_t$, top 1,000, fórmulas de MRR y
nDCG@10, separación warm/new (62 % de las consultas de test son de candidatos nuevos) y una
línea sobre los intervalos (bootstrap por semanas). Fuente: v3 §1.1 y §8.

### 6.3 Method (columna central, arriba): listo

Una línea dice qué muestra la figura. El diagrama (`poster/fig_method.tex`, TikZ) va de
arriba abajo: consulta → franja de modelos de puntaje → franja de mezcla → franja de filtro
→ top 1,000. Cada franja tiene su color y muestra todas las alternativas comparadas, con el
mismo peso visual. Una estrella naranja marca las piezas del sistema final:
- modelos: LR, CF, TF-IDF, dynamic job profile (con estrella) y sequential GRU (sin estrella,
  no entró a la mezcla final);
- mezcla: blend by history bin, weighted blend (con estrella) y learned blend;
- filtro: hard, fixed soft (con estrella) y learned soft.

Q1–Q3 van junto a la franja o la caja a la que responden. Debajo hay un párrafo breve por
etapa. Los pesos finales no se muestran. El GRU no se marca como preliminar en este bloque
(decisión del equipo). Analysis lo menciona como preliminar.

Cambios del 2026-12-01: se sacó la ecuación del sistema final para dar alto a Results (la
primera opción de §4). El párrafo de modelos define el perfil dinámico (coseno entre el
candidato y el promedio de los vectores TF-IDF de los candidatos de la oferta en los últimos 30
días, `src/jth/profile.py` y `v3_frozen.json`). Los párrafos citan [2] GRU4Rec, [3] mezcla por
tramo de historial, [4] mezcla aprendida y [5] decaimiento temporal.

### 6.4 Results (columna central, abajo): hecho

Decisión del 2026-12-01: la tabla separada se reemplazó por una sola figura híbrida
(`poster/fig_results_ladder.tex`, TikZ): una fila por escalón de la escalera anidada en test,
con su MRR, la ganancia frente al escalón anterior con su intervalo, y barras para candidatos
con historial y nuevos. La abre un recuadro con el hallazgo principal. "El mejor modelo solo"
quedó en Conclusions (Q3). El plan original sigue abajo como registro.

Espacio: ≈ 44 × 24 cm. Lo que tiene que decir, en este orden:

1. **El hallazgo, en la primera línea.** En test, el sistema final (weighted blend + fixed
   soft) obtiene MRR 0.454 [0.415, 0.496] frente a 0.286 [0.264, 0.312] de LR, una diferencia
   de +0.168 [+0.143, +0.193]. Mejora tanto en candidatos con historial (0.237 → 0.419) como en
   nuevos (0.317 → 0.476). nDCG@10: 0.494 frente a 0.327. El paper reporta 0.283 para LR, y
   0.286 es nuestra re-ejecución.
2. **Tabla pequeña de test** (acordada, ≤ 6 filas): LR (official) 0.286, LR + fixed soft 0.328,
   TF-IDF + fixed soft 0.349, dynamic job profile + fixed soft 0.441 [0.403, 0.482] (el mejor
   modelo solo) y el sistema final 0.454. Columnas: MRR con intervalo, nDCG@10, warm, new y
   Δ frente a LR con intervalo. Fuente: `v3_test.csv`.
3. **La respuesta a Q1–Q3 con la escalera anidada de test** (un componente por escalón, Δ
   frente al escalón anterior, `v3_test_ladders.csv`):
   - LR → LR + fixed soft: +0.041 [+0.033, +0.050] (Q1);
   - + CF: 0.359, +0.032 [+0.025, +0.039], todo en warm (+0.083) y exactamente 0 en nuevos,
     por construcción (Q2);
   - + TF-IDF: 0.391, +0.031 [+0.023, +0.041] (warm +0.016, new +0.041);
   - + profile: 0.456, +0.065 [+0.053, +0.078] (warm +0.030, new +0.087) (Q3);
   - rebalancear los pesos libremente (el sistema final) frente al último escalón: −0.002
     [−0.005, +0.001], no aporta.
4. **Visualización de la escalera: por decidir con el equipo.** Candidata: barras
   horizontales por escalón en dos paneles (warm / new). El notebook no tiene hoy una figura del
   resultado principal ni de la escalera, y no se vuelve a correr antes del póster (§7).

Cuidados:
- La blend by history bin saca 0.458 en test, algo más que el sistema final. No se cambia: el
  sistema final se eligió en P2 y quedó congelado antes de test. Si aparece, se dice así.
- Todas las cifras de test son de la segunda corrida de test del proyecto. El paper lo
  declara. En el póster basta con mencionarlo en los límites (6.6).

### 6.5 Analysis (columna derecha, arriba): hecho

Hecho el 2026-12-01: la figura A se dibujó en TikZ (`poster/fig_filters.tex`): sin filtro, fijo
y aprendido para los seis modelos de referencia en P2, con los valores de
`v3_filters_all_references.csv` (el filtro duro se omite y el pie lo dice). La figura B se
descartó, porque los paneles de la figura de Results ya muestran de dónde viene la ganancia. El
texto cubre el control de solo actividad, el filtro aprendido frente al fijo en LR y el GRU sin
cifras. No van el análisis de parámetros ni el ejemplo cualitativo.

- Figura A: el filtro sobre todos los modelos de referencia, en P2 (sin filtro / hard / fixed
  soft / learned soft). LR 0.309 / 0.357 / 0.374 / 0.395, TF-IDF 0.071 / 0.432 / 0.459 /
  0.459, CF limpio 0.106 / 0.148 / 0.149 / 0.234, Recency 0.046 / 0.062 / 0.075 / 0.180, Most
  Popular 0.007 / 0.114 / 0.154 / 0.186, Random 0.001 / 0.073 / 0.091 / 0.180. La figura existe:
  `figures/v3_filters_all_references.png`, generada por el notebook (no versionada). Los controles
  de solo actividad sirven de referencia: en test, 0.075 (fijo) y 0.130 (aprendido).
- Figura B: de dónde viene la ganancia de la mezcla. En candidatos con historial, CF suma lo
  que LR no capta (LR + fixed soft → + CF: 0.288 → 0.371 en test del v3). En nuevos, la ganancia
  viene de TF-IDF (+0.041) y del perfil (+0.087).
- Una línea sobre el filtro aprendido frente al fijo en LR: con la grilla extendida no hay
  diferencia clara (+0,005 [−0,001; 0,011] en test, v3 final; el −0,040 del informe intermedio
  era un artefacto de un λ en el borde de la grilla).
- Una línea sobre el GRU, si hay espacio y solo como resultado preliminar: un GRU sobre los
  candidatos de cada oferta quedó bajo el perfil dinámico en validación y por eso no entró a la
  mezcla. **Sin cifras**: las del GRU (0.383 en test) son provisionales y se corrigen para el
  paper.
- Si hay espacio, uno de estos:
  - análisis de parámetros (`figures/v3_parameter_analysis.png`);
  - ejemplo con el top-5 de un candidato antes y después del filtro, solo con columnas
    gruesas (categoría del cargo, área, días desde la última actividad), sin código postal,
    salario ni atributos sensibles. La licencia prohíbe intentar desanonimizar, no mostrar
    datos, pero la ficha del dataset advierte un riesgo residual con vectores de atributos
    largos.
- Fuente: v3 §3, §5 y §6.

### 6.6 Conclusions and future work (columna derecha, al medio): hecho

- Respuesta corta a cada pregunta, con los nombres de Motivation:
  - Q1: el filtro por actividad mejora a todos los modelos, y es lo que vuelve útiles a los
    modelos de contenido (TF-IDF +0.303 en test).
  - Q2: la mezcla suma sobre el filtro, y CF aporta solo en candidatos con historial.
  - Q3: el perfil dinámico es el mejor modelo solo y el escalón que más suma en la mezcla,
    sobre todo en candidatos nuevos.
- Límites: la vigencia de una oferta no se observa (la actividad es un sustituto), y el test
  del v3 es una segunda corrida que se declara como tal.
- Trabajo futuro: el GRU reevaluado con su logit, y un modelo de boosting sobre las mismas
  señales.

### 6.7 References (columna derecha, abajo): hecho (cinco, sin Li et al. 2023)

Entre cuatro y seis, todas ya verificadas en `references/`: Romero et al. 2026
(`romero_jth_2026`, ya en el póster), Jahrer et al. 2010 (`jahrer_combining_2010`, blend by
history bin), Sill et al. 2009 (`sill_feature-weighted_2009`, learned blend), Hidasi et al.
2016 (`hidasi_session-based_2016`, GRU4Rec), Ding y Li 2005 (`ding_time_2005`, decaimiento
temporal) y Li et al. 2023 (`li_text_2023`, Recformer) si se menciona el GRU. Las [2]–[4] del
póster son relleno.

### 6.8 Título y encabezado: hecho

- Título: "Activity filtering and a blend with dynamic job profiles beat logistic regression by
  59 % in job recommendation" (0,454 / 0,286 − 1, `v3_test.csv`). La primera versión atribuía
  la ganancia solo a la actividad y los perfiles; la revisión de Codex lo objetó y se corrigió.
- Sello UC sobre una placa blanca. El archivo `poster/logo-uc.pdf` no se versiona (§8).
- El QR va con módulos oscuros sobre fondo blanco: blanco sobre azul no lo leen todos los
  teléfonos.

### 6.9 Lo que no va

- Trabajo relacionado como sección: queda en las referencias.
- Grillas y configuración experimental detallada: a lo más una línea.
- Anexos del paper (variantes de campos de TF-IDF, descomposición del CF oficial frente al
  limpio, RRF limpio).

## 7. Insumos del notebook v3

- **Dónde están.** En `main` desde el PR #7: notebook `scripts/02_resultados_finales_v3.ipynb`,
  y en `results/` los CSV `v3_*.csv` y `v3_frozen.json`, versionados. Las figuras
  (`figures/v3_*.png`) y las tablas LaTeX (`results/tabla_v3_*.tex`) están ignoradas por git:
  existen donde se corrió el notebook, o se regeneran corriéndolo.
- **Figuras con datos del póster (decisión del 2026-12-01):** como el notebook no se vuelve a
  correr antes del póster, se dibujan en TikZ dentro del póster con los valores de los CSV
  versionados (`v3_test_ladders.csv`, `v3_test.csv`, `v3_filters_all_references.csv`). Cada
  valor lleva un comentario con su archivo y fila. Las figuras del paper siguen saliendo del
  notebook (§9).
- **No usar:** las cifras del GRU (provisionales).

## 8. Cómo se arma

Archivos en `poster/`:

| Archivo | Qué es |
|---|---|
| `poster.tex` | Documento principal: alturas de bloques, encabezado, pie y el texto de cada bloque |
| `fig_method.tex` | Diagrama del método en TikZ, incluido con `\input` |
| `fig_results_ladder.tex` | Figura de Results: escalera anidada en test, en TikZ |
| `fig_filters.tex` | Figura de Analysis: filtros sobre los modelos de referencia en P2, en TikZ |
| `beamerthemeg5.sty` | Tema adaptado de Gemini: medidas, fuentes, encabezado, pie, bloques, estilos TikZ compartidos (`qtag`, `bstar`) y los macros `\stat`, `\observation`, `\qtag`, `\finding`, `\qanswer` y `posterblock` |
| `logo-uc.pdf` | Sello UC. **No se versiona** (`*.pdf` está ignorado): se copia de `RecSysPUC-2026-2/posters/plantillas y ejemplos/latex-poster-v2.zip` (`latex-poster/images/LogoUC.pdf`), recortado al sello. Sin el archivo, el póster compila con una caja de relleno |
| `beamercolorthemeg5.sty` | Paleta |
| `LICENSE-gemini.md` | Licencia MIT de Gemini |

- **Compilar:** `cd poster && lualatex poster.tex`. Requiere TeX Live con beamer,
  beamerposter, pgf/TikZ, raleway, lato, unicode-math, firamath, qrcode, anyfontsize,
  ragged2e y changepage (lipsum ya no se usa). Con TinyTeX:
  `tlmgr install <paquete>`.
- **Revisar que nada se pase del bloque:** compilar una copia con `\showguidestrue` y el color
  `g5guide` en rojo, y medir en el PDF la distancia entre el texto más bajo de cada bloque y su
  borde. Así se diagramó la versión del 2026-12-01.
- **Revisar:** renderizar el PDF a PNG y mirarlo después de cada cambio, porque los bloques
  tienen alto fijo y un exceso no da error. Por ejemplo:
  `uv run --with pymupdf python -c "import pymupdf; pymupdf.open('poster.pdf')[0].get_pixmap(dpi=40).save('poster.png')"`.
- **No se suben** el PDF, los PNG, los auxiliares de LaTeX ni las figuras generadas
  (`poster/.gitignore` y `*.pdf` del repo).
- **Forma de trabajo:** en cada iteración se compila, se renderiza y se muestra. El equipo
  decide qué figuras, tablas y diagramas lleva cada bloque.
- **Orden de lo que falta:**
  1. Results (6.4): primero la tabla y el texto, después la visualización de la escalera.
  2. Analysis (6.5).
  3. Conclusions (6.6) y References (6.7).
  4. Título y logo (6.8), y ajuste final de alturas.
- Revisión antes de entregar:
  - imprimir una prueba en A4 o A3 y leerla a distancia proporcional;
  - cada número trazable a una salida del notebook;
  - link al repo y QR funcionando;
  - sin atributos sensibles;
  - ortografía en inglés;
  - fuentes incrustadas en el PDF.

## 9. Revisión adversarial (Codex, 2026-12-01)

Codex (`gpt-5.6-sol`, solo lectura) revisó el póster renderizado y las fuentes, y verificó cada
cifra contra los CSV: ninguna tiene error de transcripción ni de redondeo. Nota de la primera
pasada: 5,8/7 (82/100), "corregir antes de entregar".

Aplicado:
- Título: la ganancia es de la mezcla filtrada, no solo de la actividad y los perfiles.
- Pie de Results: la mezcla va primero y el filtro después, y los pesos del sistema final se
  eligen juntos en validación (no hay reajuste).
- Data and protocol: el evaluador oficial deja un proceso por par (candidato, día), así que
  8.458 procesos de test dan 8.341 consultas (pedido en el feedback del informe intermedio). Los
  intervalos absolutos remuestrean semanas y solo los de diferencias son pareados.
- Q3: "0,441 en test con el filtro fijo" (con el aprendido el perfil llega a 0,443).
- Method: definición del perfil dinámico.
- Analysis: la primera oración se acota a P2 y a los seis modelos de referencia.
- Más contraste en las anotaciones y flechas de las figuras.

No aplicado:
- Reemplazar las fórmulas por texto: el equipo las aprobó y definen las métricas.
- Llamar "clean CF" al CF: el póster no muestra el CF oficial, y "clean" quedaría sin definir.
- Cambiar "report once".
- Agrandar la letra de las referencias: el bloque se pasaría de su alto.
