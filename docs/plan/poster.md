# Plan del póster

Parte del [plan general](general.md). Define qué tiene el póster, cómo se ve y cómo se arma.
Se puede comenzar sin los resultados finales. Cuando el notebook v3 esté completo se actualizan
el póster y este plan.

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
  (`github.com/anishathalye/gemini`, licencia MIT). Se le cambian el color, el encabezado y el
  pie. Compila con lualatex.
- Por qué LaTeX:
  - el PDF compilado es exactamente el que se imprime;
  - en el repo quedan solo archivos de texto livianos;
  - pptx convertido a PDF descuadra el texto, como en varias plantillas del profesor.
- Idioma: inglés si los resultados alcanzan a estar, como el paper (ver el plan general).

## 4. Diagramación

Medidas aproximadas sobre A0. Se ajustan al verlo impreso.

```
┌──────────────────────────────────────────────────────────────────────────┐
│ [logo UC]   Título (1–2 líneas)                                          │ encabezado
│             Autores · PUC Chile · IIC3633 Sistemas Recomendadores 2026-2 │ ~12 cm
├────────────────────┬──────────────────────────────┬──────────────────────┤
│ Context and        │ Method                       │ Analysis             │
│ research questions │                              │                      │
│                    │                              │                      │
│                    │                              │                      │
│                    ├──────────────────────────────┤                      │
│                    │ Results                      ├──────────────────────┤
├────────────────────┤                              │ Conclusions and      │
│ Data and protocol  │                              │ future work          │
│                    │                              ├──────────────────────┤
│                    │                              │ References           │
├────────────────────┴──────────────────────────────┴──────────────────────┤
│ github.com/fvidalf/jth-recsys [QR]  ·  IIC3633 2026-2  ·  Grupo 5        │ pie ~3 cm
└──────────────────────────────────────────────────────────────────────────┘
```

| Elemento | Medida |
|---|---|
| Márgenes exteriores | 2,5 cm |
| Encabezado | ~12 cm de alto, ancho completo |
| Pie | ~3 cm de alto, ancho completo |
| Separación entre columnas | 2,5 cm |
| Columnas | 30 % / 40 % / 30 % del ancho útil (≈ 33 / 44 / 33 cm) |
| Columna izquierda | Contexto ≈ 55 % del alto, Datos ≈ 45 % |
| Columna central | Método ≈ 35 %, Resultados ≈ 65 % |
| Columna derecha | Análisis ≈ 55 %, Conclusiones ≈ 30 %, Referencias ≈ 15 % |

- Se lee por columnas, de izquierda a derecha. Los bloques no se numeran.
- Texto total: entre 700 y 900 palabras.
- Qué figuras, tablas o diagramas lleva cada bloque se decide al armar el póster, viéndolo.
  Un bloque lleva figura solo si la necesita.

## 5. Estilo

Colores (punto de partida, se ajustan al verlo):

| Uso | Color |
|---|---|
| Encabezado y pie | azul oscuro `#1B3A5C`, texto blanco |
| Acento: nuestro sistema en todas las figuras y la línea bajo los títulos | naranjo `#E07A1F` |
| Modelos de referencia | grises `#7F7F7F` y `#BFBFBF` |
| Texto | `#222222` sobre fondo blanco |

Azul y naranjo se distinguen con daltonismo. La misma paleta se define una vez y la usan el
tema del póster y las figuras del notebook.

Tipografía:
- Fuentes de Gemini: Raleway en los títulos y Lato en el texto.
- Tamaños impresos: título ≈ 100 pt, títulos de bloque ≈ 50 pt, texto ≈ 30 pt, pies de
  figura ≈ 24 pt, referencias ≈ 20 pt. Todo se lee a 1–2 m.

Bloques:
- Títulos simples en inglés ("Results", "Method"), sin numerar, con una línea fina de acento
  debajo.
- El hallazgo va en la primera línea del texto o en el pie de la figura, no en el título.
- El texto va en párrafos breves. No se abren párrafos con frases en negrita que hacen de
  subtítulo, y solo se enumera cuando el contenido es de verdad una lista.

Figuras:
- Se exportan en PDF vectorial al tamaño físico que ocupan en el póster, para que la letra
  impresa tenga el tamaño real (≥ 24 pt).
- Sin título interno (el pie cumple esa función), sin bordes superior ni derecho, con grilla
  horizontal tenue.
- Etiquetas directas sobre las series en vez de leyenda, cuando sea posible.
- Intervalos de 95 % como barras de error.
- Candidatos con historial y nuevos van en dos paneles, no en dos colores.
- En inglés, con punto decimal.

Tablas:
- booktabs, tres decimales, el mejor valor en negrita y los intervalos en letra menor.
- Máximo unas seis filas por tabla.

Encabezado y pie:
- Encabezado: logo UC a la izquierda, título, autores, PUC Chile y el curso.
- Pie: link al repo con su QR a la izquierda, curso al centro, grupo a la derecha.

## 6. Contenido por bloque

Dice qué información va en cada bloque, no cómo se muestra. Las figuras, tablas y diagramas se
deciden al armar el póster, salvo lo indicado como acordado. Las cifras vienen de la
propuesta, del informe intermedio o del v2; en el póster van las que calcule el v3.

### 6.1 Context and research questions (columna izquierda, arriba)

- El problema: recomendar ofertas laborales a candidatos (c2j) en JTH (Romero et al.,
  RecSys '26), con siete años de procesos de selección curados por reclutadores en Francia y un
  protocolo cronológico.
- Por qué es difícil, contado como lo que significan los datos, con la cita: ofertas y
  candidatos duran poco, el cold start es continuo y el tiempo domina la relevancia, al punto de
  que el mejor modelo del paper casi no funciona sin variables temporales.
- Lo que encontramos y qué motiva:
  - la oferta correcta casi siempre tuvo actividad reciente → filtro por actividad;
  - LR y CF fallan en candidatos distintos → mezcla de modelos;
  - las ofertas tienen historial cuando los candidatos no → modelo centrado en la oferta.
- Las tres preguntas de investigación (filtro, mezcla, modelo centrado en la oferta).
- Fuente: v3 §1.

### 6.2 Data and protocol (columna izquierda, abajo)

- Cifras básicas de JTH y del split oficial, incluida la proporción de candidatos y ofertas
  nuevos en test.
- El protocolo: P1 para elegir parámetros, P2 para comparar sistemas, congelar y una corrida
  de test por congelamiento.
- La tarea y las métricas: consulta (candidato, día), top-1000, MRR principal y nDCG@10,
  separando candidatos con historial y nuevos; intervalos por bootstrap pareado en bloques de
  7 días.
- Fuente: v3 §1.

### 6.3 Method (columna central, arriba)

- Qué se prueba: tres componentes, cada uno con varias opciones.
  - Filtro por actividad: duro, suave fijo y suave aprendido.
  - Mezcla de modelos: las familias de ensamble del v3.
  - Contexto de la oferta (Etapa 2): perfil dinámico y versión secuencial (GRU4Rec adaptado);
    el boosting solo si llega a resultados.
- Los modelos base que entran: LR oficial, CF limpio y TF-IDF.
- Fórmulas candidatas: los dos filtros suaves y la mezcla.
- **Pendiente, necesita una vuelta importante: cómo mostrar el método.** No hay un único
  pipeline. Se prueban varias opciones por componente, y una figura de flujo lineal daría a
  entender lo contrario. Se resuelve antes de dibujar nada, con lo que quede en el v3.

### 6.4 Results (columna central, abajo)

- Acordado: una versión pequeña de la tabla principal de test (v3 §12): sistema final frente a
  LR, con MRR global, con historial y nuevos, nDCG@10 y diferencia con su intervalo.
- La respuesta a cada pregunta de investigación, en orden.
- La visualización principal de la escalera de componentes (de LR al sistema final) está por
  decidir. Se elige viéndola.
- Fuente: v3 §8 y §10. Mientras tanto, el test congelado del v2 (LR 0,286; LR + SF 0,328;
  mezcla + SF 0,358; TF-IDF + SA 0,357). Si la Etapa 2 no llega a test, se muestra en P2,
  indicando que es de validación.

### 6.5 Analysis (columna derecha, arriba)

- Figura A: filtro sobre todos los modelos de referencia, en P2, sin y con filtro, con los
  controles de solo actividad como referencia.
- Figura B: de dónde viene la ganancia de la mezcla. Con historial, CF suma lo que LR no capta
  (0,287 → 0,366). En nuevos la mezcla es LR + SF por construcción.
- Una línea sobre el filtro aprendido frente al fijo en LR: con la grilla extendida no hay
  diferencia clara (+0,005 [−0,001; 0,011] en el punto de control del v3; el −0,040 del
  informe intermedio era un artefacto de un λ en el borde de la grilla).
- Si hay espacio, uno de estos:
  - análisis de parámetros (λ/τ);
  - ejemplo con el top-5 de un candidato antes y después del filtro, solo con columnas
    gruesas (categoría del cargo, área, días desde la última actividad), sin código postal,
    salario ni atributos sensibles. La licencia prohíbe intentar desanonimizar, no mostrar
    datos, pero la ficha del dataset advierte un riesgo residual con vectores de atributos
    largos.
- Fuente: v3 §3, §6 y §9.

### 6.6 Conclusions and future work (columna derecha, al medio)

- Respuesta corta a las tres preguntas.
- Límites: la vigencia de una oferta no se observa (la actividad es un sustituto), y el test
  del v3 es una segunda corrida que se declara como tal.
- Trabajo futuro, según lo que deje abierto el v3.

### 6.7 References (columna derecha, abajo)

- Entre cuatro y seis: Romero et al. 2026 (JTH), Jahrer et al. 2010 (blending), Adomavicius y
  Tuzhilin (contexto), Ding y Li 2005 (decaimiento temporal), Hidasi et al. (GRU4Rec) y
  Volkovs et al. 2017 si entra el boosting.

### 6.8 Lo que no va

- Trabajo relacionado como sección: queda en las referencias.
- Grillas y configuración experimental detallada: a lo más una línea.
- Anexos del paper (variantes de campos de TF-IDF, CF oficial frente a limpio).

## 7. Insumos que necesita del notebook v3

Se suman a [`resultados.md`](resultados.md) cuando corresponda; no están ahí todavía.

- Tabla principal de test (ya prevista en `resultados.md` §12), en versión reducida.
- Figuras A y B del análisis (6.5) y, si entra, la del análisis de parámetros.
- La visualización de resultados que se elija para 6.4.
- Versión póster de las figuras: PDF vectorial, al tamaño de su espacio, con la paleta del §5.

## 8. Cómo se arma

- En una sesión de Claude Code en VS Code. En cada iteración la sesión compila, renderiza el
  PDF a imagen y se lo muestra al usuario, que va diciendo qué cambiar.
- En el repo: carpeta `poster/` con el `.tex`, el tema adaptado y los logos. El PDF (ya ignorado
  por `*.pdf`), los auxiliares de LaTeX y las figuras generadas no se suben.
- Orden:
  1. Plantilla: encabezado, pie, columnas, paleta y tipografía, con bloques vacíos.
  2. Bloques 6.1 y 6.2, que no dependen de los resultados finales. El 6.3 espera la vuelta
     pendiente sobre cómo mostrar el método.
  3. Bloques 6.4 y 6.5 con los números del v2, marcados como provisionales.
  4. Cuando el v3 esté completo: reemplazar figuras y números, y actualizar este plan.
- Revisión antes de entregar:
  - imprimir una prueba en A4 o A3 y leerla a distancia proporcional;
  - cada número trazable a una salida del notebook;
  - link al repo y QR funcionando;
  - sin atributos sensibles;
  - ortografía en inglés;
  - fuentes incrustadas en el PDF.
