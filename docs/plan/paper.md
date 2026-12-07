# Plan del paper

Parte del [plan general](general.md). **Pendiente.** El plan de redacción todavía no se
define. Abajo están los requisitos y los contenidos que ya se decidieron, para que no se
pierdan.

## Lo que exige el enunciado

- Máximo 8 páginas, incluyendo referencias.
- Formato ACM, ICML o NeurIPS. El enunciado no pide otra plantilla ni dice nada sobre anexos.
  Mientras el equipo docente no indique otra cosa, se asume que los anexos no tienen límite,
  y se usan sin abusar.
- Secciones mínimas: abstract, revisión del estado del arte, solución al problema (opcional),
  dataset, metodología, análisis de parámetros, resultados, conclusiones y referencias.
- Autocontenido. Todo resultado y figura debe estar respaldado por el código, y el README.md
  del repositorio es obligatorio.
- Bonificación por escribir en inglés, con descuento por errores de ortografía, sintaxis y
  semántica. **Decidido: el paper se escribe en inglés.**
- Debe incluir los comentarios de la sesión de pósters.
- Como en todas las entregas, debe incluir el link al repositorio.

## Contenidos ya decididos

Vienen del feedback del informe intermedio ([`../feedback_H2_midterm.txt`](../feedback_H2_midterm.txt)).

1. Filtro sobre todos los modelos de referencia. Tabla anexo con los resultados en P2. El
   texto dice que no pasaron a test por quedar muy bajo LR.
2. Controles de solo actividad. Las diferencias pareadas en test de TF-IDF + SF contra
   actividad fija y de TF-IDF + SA contra actividad aprendida miden cuánto aporta el
   contenido por sobre la actividad.
3. Escalera de filtros para cada modelo base: sin filtro, luego fijo, luego aprendido. El
   informe intermedio comparó LR + SA contra LR sin filtro y TF-IDF + SA contra TF-IDF + SF,
   un error de presentación que rompía la lógica de las preguntas. El −0,040 [−0,050; −0,030]
   de LR + SA frente a LR + SF en el informe intermedio era un artefacto: el λ elegido quedó en
   el borde de la grilla. Con la grilla extendida, LR + SA frente a LR + SF queda en +0,005
   [−0,001; 0,011] en test (corrida final del v3, igual que en el punto de control), sin
   diferencia clara. El texto explica por qué cambió.
4. De dónde sale la ganancia del ensamble. No es una debilidad. En candidatos nuevos el
   ensamble es LR + SF por construcción, porque el score de CF es constante. En candidatos con
   historial, CF agrega señal que LR no capta (en test del v3, 0,288 → 0,371 con la escalera
   anidada; en el v2 era 0,287 → 0,366).
5. TF-IDF sin `job_category` ni `expertise_area` en test, con la advertencia de que ese
   escalón mide cuánto aportan los campos, no si son contenido o recencia. Se recupera la
   advertencia sobre `job_category` como posible señal de recencia, que se recortó del cuerpo
   del informe intermedio.
6. CF limpio. El 0,119 del paper sale del código oficial, que nuestra réplica deja en 0,114.
   El CF limpio corrige dos cosas que empujan en sentidos opuestos: el catálogo completo baja
   el MRR y sumar las similitudes lo sube. El efecto neto es +0,005, y la coincidencia con el
   paper es casual. La descomposición se hace en código, como escalera de un cambio por escalón,
   y va como anexo. Detalle en [`resultados.md`](resultados.md), §11.
7. Análisis de parámetros con la figura de [`resultados.md`](resultados.md), §9, indicando el
   período (P1 y P2) y si incluye filtro.
8. Consultas con más de una oferta relevante. El evaluador oficial conserva el último proceso
   por par (candidato, día). En test hay 102 consultas (1,2 %) con más de un proceso y 117
   procesos que no cuentan como relevantes. Afecta a todos los sistemas por igual y es una
   regla heredada del protocolo del paper.
9. De "probabilidad de seguir vigente" a "probabilidad de recibir un proceso nuevo".
   `jobs.csv` no tiene estado ni fecha de cierre, así que la vigencia no es observable.
   Recibir un proceso es la señal observable más cercana, aunque solo en una dirección: un
   proceso implica que la oferta estaba abierta, pero su ausencia no implica que cerró. Además
   coincide con la tarea, porque la oferta relevante es por definición una que recibe un
   proceso ese día.
10. Estado del arte con la revisión bibliográfica (`docs/revision_bibliografica.md`,
    `references/revision.bib`). Se pidió en la propuesta y en el informe intermedio. Algunos
    antecedentes directos de nuestros mecanismos:
    - Perfil dinámico de la oferta: Yan et al. 2019 aprende la preferencia de una oferta a
      partir de los candidatos entrevistados para ella. El grupo 4 de features de Volkovs et
      al. 2017 es el espejo (el usuario descrito por sus ofertas anteriores), y Sarwar et al.
      2001 describe cada ítem por sus usuarios.
    - Mezcla de scores frente a RRF: Bruch et al. 2023.
    - Popularidad calculada en el momento de la consulta: Ji et al. 2020.
    - Modelos simples frente a GRU4Rec: Ludewig y Jannach 2018.
    - Fugas en la evaluación offline (para el hallazgo del catálogo del CF): Ji et al. 2023,
      Hidasi y Czapp 2023, Kaufman et al. 2012.
    - Recomendación de empleo reciente y cold-start: secciones B1 y B2 de la revisión.
11. El paper no reporta cuántas veces se evaluó test ni la cronología del proyecto (decisión
    del 2026-12-07). Ningún parámetro se ajustó en test, ningún modelo se entrenó con test y
    test no guió el diseño de las iteraciones siguientes, así que correr el notebook desde 0
    con una sola evaluación de test da los mismos resultados. Tampoco entra detalle de
    protocolo que los papers no reportan (archivo congelado, hashes, registro de cambios). El
    registro queda solo en el repo: después de la Etapa 1, el v3 se evaluó en test tres veces,
    cada una una sola vez y con su propio congelamiento. El punto de control del 2026-11-28 (0,453):
    los cambios posteriores (escalera anidada del ensamble, familias B y C, modelo secuencial,
    descomposición del CF) responden al protocolo y al plan, no a esos números. El congelamiento
    del 2026-11-30 (0,454): después cambió solo lo que pedía la validación, el logit del GRU
    (la tasa de su filtro quedaba en el borde de la grilla) y una sola configuración en la
    escalera del perfil (su primer escalón cambiaba dos cosas). La tercera (2026-12-06) es la
    que reporta el paper. Los 26 sistemas que no tocaron esas correcciones repiten sus cifras
    exactas en test. Registro en `results/v3_earlier_test_runs.csv`.

12. La versión secuencial adapta GRU4Rec, que usa ids de ítem, a candidatos mayormente nuevos:
    entrada y salida por contenido, entrenada en la dirección de la tarea (dado el candidato,
    ordenar ofertas) con entropía cruzada sobre todas las ofertas con historial. Se dice
    explícitamente.
    p-RNN (Hidasi et al. 2016) usa contenido solo en la entrada; Recformer (Li et al. 2023) es
    el antecedente de puntuar ítems nuevos por contenido. Los semantic IDs (TIGER, Rajput et
    al. 2023) se mencionan como alternativa descartada o trabajo futuro. Ver
    [`resultados.md`](resultados.md), §5.

13. Boosting: no entra al sistema ni a test (decisión del 2026-12-06, por tiempo y orden). Va en
    conclusiones o trabajo futuro como evidencia mínima de que "podría ser": ejecutamos una
    versión exploratoria de XGBoost solo en validación, con señales prometedoras de mejora, y no
    la desarrollamos más. Cifras (P2, `scripts/03_boosting_exploratorio.ipynb`, rama
    `boosting-exploratorio`; detalle en [`resultados.md`](resultados.md), §7):
    - Diseño: reordena el top 200 de la mezcla A elegida en P1 (contiene la oferta relevante en
      el 98 % de las consultas), entrenado con P1, con profundidad y árboles elegidos dentro de
      P1. Variante completa: variables de la LR oficial, actividad de la oferta, historial del
      candidato al estilo de Volkovs et al. 2017 y los puntajes de LR, CF, TF-IDF y perfil.
      Variante pura: sin esos puntajes.
    - MRR P2: mezcla A 0,523; completa 0,596, +0,074 [+0,058; +0,092] (con historial +0,069,
      nuevos +0,076); pura 0,524, +0,002 [−0,018; +0,022]. Con 5 semillas: completa
      0,593 ± 0,004, pura 0,521 ± 0,006. La mezcla aprendida lineal (C), también entrenada en
      P1, queda en 0,499.
    - Lectura: una capa no lineal sobre nuestras piezas promete una ganancia del tamaño del
      mayor escalón de la escalera. Sin nuestros puntajes no supera a la mezcla, y la diferencia
      completa menos pura (+0,072) se concentra en candidatos nuevos (+0,099), lo que respalda el
      diseño por piezas, en especial el perfil (la variable con más ganancia).
    - Advertencias para el texto: es solo validación, sin test; el pool viene de la mezcla en
      ambas variantes; no compite con el sistema final.
    - Para que el paper pueda citarlo, el notebook exploratorio y su módulo deben quedar en el
      repositorio (commit pendiente).
14. Ensambles: se declara el mecanismo de cada uno y su grilla (paso 0,05). La escalera
    anidada mide el aporte de cada componente; el sistema final se elige en P2 entre la mezcla
    ponderada con pesos libres, la mezcla por historial, la mezcla aprendida y el último
    escalón. Ver [`resultados.md`](resultados.md), §6.

15. Discusión: se amplía respecto del póster, que tenía 5 puntos ("por qué vemos los resultados
    que vemos": CF aporta en candidatos con historial, el perfil en los nuevos, el filtro vuelve
    útil al contenido, etc.). Se decide si bastan esos 5 o hacen falta más, y cada punto va con
    más detalle y con su cifra respaldada en un CSV del notebook (decisión del 2026-12-06).
16. Comentarios de la sesión de pósters (2026-12-03). Se cubren en el contenido, no como
    sección aparte. El único comentario del profesor: el desempeño frente a JTH es muy bueno,
    pero el proyecto parece relativamente simple. Respuesta que dimos, y que el profesor
    aceptó: JTH es un dataset nuevo y lo más avanzado que se había probado sobre él era la
    regresión logística. Preferimos mantenernos cerca de los principios y metodologías del
    curso, guiados por las señales del propio dataset (el tiempo domina) y por los próximos
    pasos que proponen los autores. El paper debe dejar ese argumento claro (introducción y
    discusión).
17. Contexto de la recomendación laboral, pedido en las entregas anteriores: por qué es
    distinta (ofertas y candidatos de vida corta, cold-start permanente, matriz muy dispersa) y
    trabajos recientes de recomendación de empleo y cold-start (feedback de la propuesta;
    secciones B1 y B2 de `docs/revision_bibliografica.md`).
18. Las figuras del póster se dibujaron en TikZ con valores de los CSV versionados, no desde el
    notebook. Se acepta así (decisión del 2026-12-06).

## Por definir

Lo primero que hace la sesión del paper (paper-jth), antes de redactar y sin alargarlo, porque
el póster y los resultados ya listos lo facilitan: acordar con el usuario las secciones del
paper, qué figuras y tablas van en cada una y cuáles van en anexos, y a grandes rasgos los
puntos de cada sección. Después: plantilla concreta, reparto del trabajo y orden de
redacción.
