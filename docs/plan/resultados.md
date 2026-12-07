# Plan de resultados finales (notebook v3)

Parte del [plan general](general.md). Describe qué se construye en el notebook v3, en qué orden
y con qué decisiones de diseño. Las secciones siguen el orden del notebook. Donde una
decisión es una opción por defecto que todavía se puede ajustar, se indica.

## Estado (2026-12-06)

El 2026-11-28 quedó un punto de control: bloques 1 a 3 en
`scripts/02_resultados_finales_v3.ipynb`, congelados y evaluados una vez en test (commit
`773077b`). El 2026-11-30 se decidió llevar el v3 a su versión final corrigiendo lo que estaba
mal y corriéndolo completo desde 0, con un congelamiento nuevo y una sola corrida de test al
final. Los cambios posteriores responden al protocolo y a este plan, no a esos números. El paper no
reporta las evaluaciones anteriores de test (`paper.md`, ítem 11, decisión del 2026-12-07). El plan de aplicación de
esa sesión, con su lista de trabajo, está en [`cierre_v3.md`](cierre_v3.md).

Hecho el 2026-11-30: el notebook se corrió completo desde 0, se congeló de nuevo
(`results/v3_frozen.json`, 30 sistemas, 11 escaleras, 7.445 configuraciones) y se evaluó una
vez en test (`results/v3_test.csv`, `results/v3_test_ladders.csv`). Cifras principales en test:

- Sistema final (mezcla ponderada con pesos libres, elegida en P2: LR 0,70, CF 0,10, TF-IDF
  0,05, perfil 0,15, filtro compartido): MRR 0,454 [0,415; 0,496] frente a 0,286 de LR, +0,168
  [+0,143; +0,193] (+0,182 con historial, +0,159 nuevos). Frente al último escalón anidado,
  −0,002 [−0,005; +0,001]. La mezcla por historial llega a 0,458 y la aprendida a 0,438.
- Escalera anidada en test: + CF +0,032, + TF-IDF +0,031, + perfil +0,065. Todos los
  componentes aportan donde tienen señal.
- Etapa 2: el GRU (coseno, estado 128, 6 épocas) queda bajo el perfil en P2 por −0,066
  [−0,088; −0,047], muy por sobre la variación entre 5 semillas (±0,003), así que entra el
  perfil. En test, −0,058. (Cifras del GRU reemplazadas el 2026-12-06, ver abajo.)
- Descomposición del CF en test: oficial 0,114 → empates fijos +0,007 → suma +0,002 → catálogo
  limpio −0,004 → 0,119.
- LR + SA frente a LR + SF en test: +0,005 [−0,001; +0,011].

Este estado fue el punto de control del póster.

Hecho el 2026-12-06 (rama `resultados-v3-cierre`, congelamiento en el commit `d60d7a8`), la
tercera evaluación de test del v3:
- Correcciones, todas por razones de validación: el GRU puntúa con su logit crudo (con la
  sigmoide, la tasa de su filtro quedaba en el borde de la grilla), la escalera del perfil usa
  la misma configuración (media, 30 días) en sus tres escalones, una prueba sintética del
  entrenamiento del GRU, nDCG@10 por candidatos con historial y nuevos en todas las tablas, y
  salidas para el paper (§9 del notebook: tablas del cuerpo, cifras citadas, evaluaciones de
  test anteriores).
- El congelamiento cambió solo los sistemas del GRU y el perfil sin filtro (7.476
  configuraciones). En test, los otros 26 sistemas repiten sus cifras exactas; el sistema final
  sigue en 0,454.
- GRU elegido: coseno, estado 128, 13 épocas en P1 y 17 con toda la validación; tasa del filtro
  fijo 0,0167 (interior). En P2 llega a 0,484 frente a 0,524 del perfil: −0,040 [−0,053;
  −0,028], 5 semillas −0,042 ± 0,003, así que sigue entrando el perfil. Frente a los perfiles
  "max" la diferencia ya no es clara (−0,003 y −0,012, intervalos con 0). En test: GRU + SF
  0,403 frente a 0,441 del perfil, −0,038 [−0,045; −0,031] (−0,020 con historial, −0,049
  nuevos); con filtro aprendido 0,414.
- Escalera del perfil en test, con 30 días en los tres escalones: sin filtro 0,393, + SF
  +0,048 [+0,042; +0,054], + SA +0,002 [−0,001; +0,006].

Cambios decididos el 2026-11-30, ya incorporados en las secciones de abajo:

- Escalera del ensamble anidada, con β por escalón en pasos de 0,05 (§6). La del punto de
  control rebalanceaba todos los pesos en cada escalón con pasos de 0,25, y su último escalón
  sacaba TF-IDF y agregaba el perfil a la vez.
- Sistema final elegido en P2 entre familias con los cuatro componentes: mezcla ponderada con
  pesos libres, mezcla por historial y mezcla aprendida (§6). Se revierte la decisión de no
  volver a correr las familias del v2.
- Modelo secuencial con entrenamiento en la dirección de la tarea y entropía cruzada (§5).
- Boosting fuera, como trabajo futuro (§7).
- Descomposición del CF limpio en código (§11).

Decisiones que se tomaron al implementar el punto de control y que el plan no fijaba:

- **Grilla de λ del filtro aprendido**: potencias de dos de 1/256 a 16, más 0 e ∞. Con la
  primera extensión (1/16 a 16) el óptimo de LR quedó en el borde inferior, y se extendió de
  nuevo antes de congelar, como indica §3.1. El óptimo final de LR es λ = 1/32.
- **Regla para pasar a test** (§3.2): un modelo base pasa con su escalera solo si su mejor
  versión filtrada alcanza en P2 el MRR de LR sin filtro. Pasan LR y TF-IDF. Las variantes de
  campos distintas de "sin `job_category` ni `expertise_area`" quedan en el anexo de validación.
- **Familias del v2** (fusión de rangos original, mezcla por historial, mezcla aprendida): no
  se volvían a correr. Revertida el 2026-11-30: la mezcla por historial y la aprendida se
  corren con los cuatro componentes (§6). El v3 sigue mostrando los resultados de test del v2
  tal como quedaron (`v2_test.csv`).
- **RRF limpio**: la grilla incluye la compuerta (LR solo para candidatos nuevos), como en el
  v2, además de α. Ambos se eligen en P1.
- **Escalera del ensamble**: cada escalón buscaba en todo el símplex (se permiten pesos cero).
  Reemplazada el 2026-11-30 por la escalera anidada (§6). El escalón "LR + suave fijo"
  conserva la fórmula de LR (log p); las mezclas usan min-max.
- **Perfil dinámico**: el máximo se pondera por el peso de recencia de cada proceso (ventana o
  decaimiento). La configuración que entra al ensamble se elige con el filtro suave fijo, que
  es el que el ensamble aplica después de combinar. Resultó promedio con ventana de 30 días.
- **Empates**: LR conserva el orden estable del código oficial; el resto usa la prioridad fija
  con semilla 42.

## 0. Preparación

- El notebook v3 parte del v2 (`scripts/01_datos_y_validacion_v2.ipynb`) y reutiliza su
  mecánica en `src/jth/` (`context`, `activity`, `activity_model`, `clean_cf`, `fusion`,
  `ranking`, `systems`, `uncertainty`, `features`). La mecánica nueva va en módulos de
  `src/jth/`, con pruebas sintéticas en `tests/`, y `uv run pytest` debe seguir en verde.
- Ubicación por defecto: `scripts/02_resultados_finales_v3.ipynb`.
- Idioma: inglés en texto, tablas y figuras. Las cifras usan punto decimal.
- Absorbe lo que hoy se calcula fuera del notebook. Por ahora es la ablación de campos de
  TF-IDF de `scripts/tfidf_campos.py`.
- Memoria disponible: el v2 evalúa por bloques porque había cerca de 3 GB libres. No se
  construyen matrices completas de consultas por ofertas sin necesidad.
- Dependencias nuevas solo cuando se usan, con `uv add`: PyTorch para el modelo secuencial. El
  boosting quedó fuera (§7), así que no se agrega XGBoost.
- Los resultados congelados de la Etapa 1 (`results/v2_frozen.json`, `results/v2_test.csv`)
  no se modifican. El v3 los muestra como registro y construye sus propios finalistas.

## 1. Datos y protocolo

Se trae del v2 (partes 1 y 2), traducido y ordenado.

- Partición oficial, evaluador oficial, top 1.000, MRR como métrica principal y nDCG@10 como
  secundaria, siempre separando candidatos con historial y nuevos.
- Validación: el último 12,5 % del entrenamiento oficial, desde el 2023-07-21 (4.208
  consultas), dividida en el tiempo en P1 (hasta el 2023-12-13, 2.098 consultas) para elegir
  parámetros y P2 (desde el 2023-12-14, 2.110 consultas) para comparar sistemas.
- Consultas con más de una oferta relevante. El evaluador oficial conserva, por cada par
  (candidato, día), solo el último proceso según el orden del archivo (`load_gold`). En test
  hay 102 consultas (1,2 %) con más de un proceso y 117 procesos que no cuentan como
  relevantes. Se calcula también para validación y se declara.
- La curva de cobertura del positivo según la ventana de actividad se ubica aquí, como dato
  que motiva el filtro. Antes era un panel de la Figura 5 del informe intermedio.
- Se mantienen las figuras de datos del v2: etapas registradas por proceso, escenarios de
  historial de candidato y oferta (el 59,1 % de las consultas de validación es un candidato
  nuevo con una oferta que tiene historial), volumen por mes con los bloques de datos, y
  cobertura de atributos (`job_category` pasa de 10,47 % a 98,38 %).

## 2. Modelos de referencia sin filtro

- Random, Most Popular, Recencia, LR oficial, CF oficial, CF limpio y TF-IDF, como en el v2.
- Variantes de campos de TF-IDF, traídas de `scripts/tfidf_campos.py`: todos los campos, sin
  `job_category` ni `expertise_area`, solo campos LLM y solo campos de reclutador. Los pesos
  IDF se ajustan solo con perfiles presentes en el entrenamiento.
- Ningún modelo usa atributos sensibles (`llm_sex`, `llm_nationality`, `llm_age_bucket`).

## 3. Filtro por actividad de la oferta

La actividad se define como en el v2. Los días sin actividad Δ(j, t) se cuentan desde el
último proceso anterior a t o, si la oferta no tiene procesos, desde su publicación. Un
evento del día t solo afecta a días posteriores.

### 3.1 Tres filtros

- Duro: conserva las ofertas con actividad en los últimos w días o publicadas hace a lo más g
  días. Misma grilla del v2.
- Suave fijo: `log s − λΔ/τ`. Como solo importa la tasa λ/τ, la grilla se define sobre la
  tasa y se extiende. El v2 dejó los óptimos en los bordes: LR + SF en la tasa más baja y
  TF-IDF + SF en la más alta (τ 7, λ 1). La grilla nueva es logarítmica, desde casi 0 hasta
  casi infinito. Sus dos límites son sistemas conocidos y se dibujan como referencias. Con
  tasa 0 queda el modelo base solo. Con tasa infinita se ordena por días sin actividad y el
  modelo solo desempata. Si el óptimo cae en un límite, eso es un resultado y no un problema
  de la grilla.
- Suave aprendido: `log s + λ log P_H(actividad)`, con P_H estimada por regresión logística
  sobre fotografías semanales de las ofertas, como en el v2, y H ∈ {7, 30}. Por la misma
  lógica, la grilla de λ se extiende de forma logarítmica cuando el óptimo queda en un borde
  (opción por defecto).
- Los scores que no son probabilidades se normalizan por consulta a (0, 1] antes del
  logaritmo, como en el v2. LR conserva su fórmula.

### 3.2 Filtro sobre todos los modelos de referencia

Los tres filtros se aplican a Random, Most Popular, Recencia, CF limpio, LR, TF-IDF y sus
variantes de campos, con parámetros elegidos en P1 y comparación en P2. Los resultados en P2
van como tabla anexo. Los que quedan muy bajo LR no pasan a test, y el texto lo dice así.

### 3.3 Controles de solo actividad

Cada control es el término del filtro aislado, aplicado sobre un score base constante.

- Actividad fija: ordena por Δ(j, t). No tiene parámetros, porque con un score constante λ y τ
  no cambian el orden.
- Actividad aprendida: ordena por P_H, usando el mismo H congelado del finalista con el que se
  pareará. No se vuelve a elegir H en P1.
- Los empates se resuelven con el mismo orden fijo de desempate del resto del pipeline.
- Se evalúan en P1 y P2. En test entran como controles pareados de los finalistas de TF-IDF:
  TF-IDF + SF contra actividad fija y TF-IDF + SA contra actividad aprendida. La diferencia
  mide cuánto aporta el contenido por sobre la actividad.
- La popularidad reciente del v2 queda solo como referencia en el anexo de validación. Random
  con filtro, que el v2 ya tiene, no es este control, porque el score aleatorio agrega ruido
  al término del filtro.

### 3.4 Escalera de cada modelo base

Para cada modelo base se reporta la escalera completa: sin filtro, con filtro fijo y con
filtro aprendido. Cada escalón responde una sola pregunta. El primero mide si sirve usar la
actividad, y el segundo si aprenderla mejora a fijarla. En la Etapa 1, LR + SA quedó bajo LR
+ SF por −0,040 [−0,050; −0,030], y debe leerse como un resultado negativo.

### 3.5 Escalera de TF-IDF en test

Junto con los controles, TF-IDF queda con tres escalones pareados en test:

1. Solo actividad.
2. TF-IDF sin `job_category` ni `expertise_area`, con filtro, usando los mismos parámetros
   congelados de su finalista. Se agrega la versión con filtro aprendido, que el v2 no corrió.
3. TF-IDF completo con filtro.

El tercer escalón mide cuánto aportan esos dos campos, pero no si son contenido real o una
señal de recencia, porque su presencia también delata ofertas recientes en test.

## 4. Etapa 2: perfil dinámico de la oferta

Cada oferta se representa con los candidatos que tuvo antes del día t, y cada candidato se
compara con esa representación. Es la referencia simple que pidió el ayudante antes de la
versión secuencial, y apunta al caso más frecuente: un candidato nuevo con una oferta que
tiene historial.

- Vectores de candidato: los mismos tokens del lado del candidato que usa TF-IDF (habilidades,
  área de experiencia y categoría, de reclutador y de LLM), con los mismos pesos IDF ajustados
  en entrenamiento, normalizados en L2. Los atributos numéricos quedan fuera.
- Agregación. El promedio de los vectores de los candidatos anteriores es la referencia. La
  similitud máxima con algún candidato anterior es su propia variante. El promedio pregunta si
  el candidato se parece al típico, y el máximo si se parece a alguno de los que el reclutador
  ya eligió.
- Qué cuenta como reciente. Se prueban una ventana fija y un decaimiento exponencial por la
  antigüedad de cada proceso, en paralelo con los filtros duro y suave, y se elige en P1. No
  hay versión aprendida. Por defecto, la ventana usa la misma grilla del filtro duro más todo
  el historial, y el decaimiento una grilla logarítmica de tasas.
- Comparación: coseno entre el vector del candidato y el perfil. Se normaliza para que la
  cohesión del perfil no infle a las ofertas con poco historial.
- Ofertas sin historial antes de t: score cero, sin reemplazo. Los atributos de la oferta ya
  los cubre TF-IDF.
- Quedan cuatro configuraciones: promedio o máximo, con ventana o decaimiento. Cada una se
  evalúa sola y con filtro, separando candidatos con historial y nuevos, y ofertas con y sin
  historial.
- Solo procesos anteriores al día t. Sin atributos sensibles.

## 5. Etapa 2: versión secuencial

Modelo estilo GRU4Rec (`hidasi_session-based_2016`) aplicado desde el lado de la oferta:
recorre en orden cronológico los candidatos de cada oferta y aprende a puntuar al siguiente.
Lo vimos en clases (`clases/s10_c1_secu_deep_learning.pdf` del repositorio del curso), y las
secuencias por oferta son cortas (mediana de 5 candidatos), así que la atención de SASRec
(`kang_self-attentive_2018`) aportaría poco.

### 5.1 Por qué hay que adaptarlo

GRU4Rec, tal como se publicó, recibe ids de ítem en codificación 1-de-N y termina en una capa
que da un score por id de un vocabulario fijo. Aquí los "ítems" de la secuencia son candidatos,
y la mayoría son nuevos: el 80 % de los candidatos de test no aparece en entrenamiento, y los
candidatos anteriores de una oferta también pueden haber llegado durante el período evaluado.
Un id no sirve ni en la entrada ni en la salida. La adaptación con contenido es necesaria, y
el plan y el paper lo dicen así.

La variante de GRU4Rec con features (p-RNN, `hidasi_parallel_2016`) no basta: usa texto e
imagen solo en la entrada, y su salida sigue siendo un score por id, así que no puntúa ítems
que no estaban en entrenamiento. El antecedente de contenido también en la salida es Recformer
(`li_text_2023`): representa cada ítem por el texto de sus atributos y puntúa con el coseno
entre la secuencia y el ítem, lo que le permite puntuar ítems nuevos. Nuestra adaptación sigue
esa idea con una GRU sobre vectores TF-IDF, en vez de un modelo de lenguaje.

### 5.2 Diseño

- Entrada: los vectores TF-IDF de los candidatos anteriores de la oferta (los mismos del
  perfil), reducidos a unas 64 dimensiones con una descomposición ajustada en entrenamiento y
  pasados por una proyección lineal aprendida.
- Salida: el score es el producto punto entre el estado de la GRU y el vector del candidato
  que se puntúa, proyectado con la misma proyección de la entrada (pesos compartidos). Así el
  modelo puede puntuar candidatos que nunca vio.
- Dirección del entrenamiento (decidido el 2026-11-30). GRU4Rec aprende a elegir al siguiente
  ítem de una sesión entre otros ítems, que aquí sería oferta → candidato. La tarea es la
  inversa (c2j), así que se entrena en su dirección: para cada proceso (c, j, t), el estado de
  j antes de t debe puntuar más alto con c que los estados de todas las demás ofertas creadas
  hasta t y con historial antes de t, el mismo conjunto que puntúa la evaluación. No se
  muestrean negativos: son a lo más 4.116 ofertas, y los de un batch del día serían unos 12.
  El flujo de eventos se recorre día a día, con retropropagación truncada cada 30 días.
- Pérdida: entropía cruzada sobre ese conjunto completo. Reemplaza a BPR o TOP1 con negativos
  del batch (`hidasi_recurrent_2018`), que son aproximaciones muestreadas de lo mismo. No se usa
  regresión sobre el vector del siguiente candidato: con error cuadrático lo óptimo es el
  promedio condicional, y el modelo se reduciría a un perfil promedio ponderado.
- Un paso por (oferta, día), con el promedio de los vectores de los candidatos de ese día: los
  datos solo traen la fecha y el orden dentro del día es el del archivo. Los procesos del día t
  se puntúan con el estado anterior y el paso del día t se aplica después. Se pierden la
  cantidad de candidatos del día y el tiempo entre pasos, y se declara como limitación.
- La representación de la oferta en el día t usa solo sus candidatos anteriores a t. En
  evaluación los pesos quedan fijos y los estados se actualizan con exactamente los mismos
  eventos que ve el perfil, así que GRU frente a perfil cambia solo el agregador. El perfil
  elegido usa 30 días y el GRU toda la historia, y esa diferencia se dice explícitamente.
- Score: sigmoide del puntaje, 0 para ofertas sin historial, como el perfil. Si la sigmoide se
  satura y produce empates masivos, se usa el logit crudo con un valor menor que todos para las
  ofertas sin historial (en desarrollo no hubo saturación).
- Ajustes del 2026-11-30, al implementar. Con producto punto, el GRU quedó en un MRR de 0,13 a
  0,20 en P1 con filtro fijo: la norma del estado de una oferta funciona como un puntaje por
  oferta, parecido a la popularidad. Por eso el puntaje (producto punto o coseno por una
  temperatura aprendida, la normalización que usa el perfil) se elige en P1 junto con el resto.
  Las entradas se normalizan en L2 después de la SVD, como los vectores del perfil. En
  desarrollo, incluso un agregador promedio con la proyección entrenada empeoró frente a la
  misma suma sin entrenar (0,408 → 0,379 en P1 con filtro fijo): entrenar la representación con
  el período de entrenamiento no se transfiere a validación, lo que es coherente con el cambio
  de cobertura de atributos entre períodos (§1).
- Para P1 y P2 se entrena con el entrenamiento reducido. En P1 se ajustan solo el puntaje, el
  tamaño del estado (64 o 128) y las épocas, con parada temprana por MRR en P1 (máximo 20). Fijos: Adam
  con tasa 0,001 y la descomposición a 64 dimensiones, ajustada con el entrenamiento de cada
  etapa. Para el congelamiento se re-elige con toda la validación. Para test se reentrena con
  el entrenamiento oficial y las mismas épocas, que ahí dan más pasos de optimización.
- CPU, con semilla fija, algoritmos deterministas y número de hilos fijo, para que el notebook
  sea reproducible. El GRU se corre con 5 semillas en P2 (3 si es muy lento) para ver si su
  diferencia con el perfil supera la variación entre semillas. La selección y el congelamiento
  usan la semilla 42.
- Ofertas sin historial y atributos sensibles: igual que en el perfil.

### 5.3 Comparación

Se compara directamente contra el perfil con decaimiento, que ya pondera por orden pero sin
aprender nada, y contra el perfil por máximo. Responde si aprender el orden aporta por sobre
una agregación simple. Con tan pocos datos es posible que no lo haga, y eso también es un
resultado: Ludewig y Jannach (`ludewig_evaluation_2018`) reportan que métodos simples, como
los vecinos cercanos, suelen igualar a GRU4Rec. Se reporta con las mismas divisiones que el
perfil: candidatos con historial y nuevos, y ofertas con y sin historial.

Regla para el ensamble, fijada antes de mirar P2: entra el componente de la Etapa 2 con mayor
MRR en P2 con el filtro suave fijo. Si la diferencia con el perfil cae dentro del intervalo,
entra el perfil, por ser más simple.

Se descartan los semantic IDs (TIGER, `rajput_recommender_2023`). Resuelven el cold-start
con códigos derivados del contenido, pero requieren un cuantizador y un modelo generativo, y
puntuar cada par oferta-candidato decodificando es caro. Están pensados para catálogos mucho
más grandes que este. Quedan como trabajo relacionado o futuro.

## 6. Ensambles

Componentes: LR, CF limpio, TF-IDF y el componente de la Etapa 2 (§5). Salvo la mezcla
aprendida, todas las mezclas normalizan los scores por consulta a [ε, 1] (min-max), los suman
con pesos que suman 1 y aplican el filtro compartido después de combinar. Sin compuerta: un
componente sin señal es una fila constante y no cambia el orden. CF no tiene señal en
candidatos nuevos y la Etapa 2 no la tiene en ofertas sin historial. Los pesos se buscan en
grillas de paso 0,05, que contienen a la grilla de 0,25 del v2 y del punto de control. El
notebook y el paper declaran cada mecanismo y su grilla.

- Filtro compartido. Todos los sistemas basados en LR usan los mismos parámetros de filtro,
  los que se elijan en P1 para LR + SF con la grilla extendida. Así las diferencias entre ellos
  miden solo la forma de combinar.
- RRF limpio. La comparación del v2 entre RRF + SF y LR + SF cambiaba tres cosas a la vez:
  el método, los parámetros del filtro (τ 30, λ 0,5 frente a τ 90, λ 0,25) y la versión del CF
  (oficial, con la fuga del catálogo). Además, el α de RRF se eligió con toda la validación y
  el de la mezcla en P1. El RRF limpio usa CF limpio, el filtro compartido y α elegido en P1.
  Queda con LR + CF, como referencia de otra forma de combinar, y se compara contra el escalón
  de LR + CF. No se extiende a cuatro listas: combina posiciones, y las ofertas sin señal de
  un componente quedan en un orden arbitrario que RRF lee como señal.

Los ensambles cumplen dos papeles separados (decidido el 2026-11-30).

### 6.1 Escalera anidada: el aporte de cada componente

Cada escalón toma el sistema anterior con sus proporciones internas fijas y lo mezcla con un
solo componente nuevo:

`escalón_k = (1 − β_k)·escalón_{k−1} + β_k·componente_k`

con β_k elegido en P1 en {0; 0,05; …; 1}, de forma secuencial. Orden: LR + SF → + CF → +
TF-IDF → + Etapa 2. Cada escalón responde una sola pregunta: dado el sistema anterior, ¿sirve
agregar este componente? Si no sirve, β = 0 y el escalón iguala al anterior. Un componente
incluido no puede desaparecer en escalones posteriores. La escalera no responde si un
componente anterior se vuelve redundante con uno posterior.

Cada escalón se reporta separado por candidatos con historial y nuevos. En la Etapa 1, toda la
ganancia de la mezcla sobre LR + SF vino de los candidatos con historial (0,287 → 0,366,
+0,079, que ponderado por el 38 % da el +0,030 global), porque en nuevos el ensamble es LR +
SF por construcción. TF-IDF y la Etapa 2 apuntan a los nuevos. La escalera completa va a test.

El escalón "LR + SF" usa log p de LR y las mezclas usan LR normalizado. Antes de correr se
verifica si eso cambia los rangos; si los cambia, el primer escalón de la escalera es LR
normalizado + SF y el notebook explica cómo se conecta con la escalera de filtros.

### 6.2 Sistema final: la mejor oportunidad

Para ganarle a LR, el sistema final no queda restringido a la escalera. Compiten, con los
cuatro componentes:

- A. Mezcla ponderada con todos los pesos libres en el símplex de paso 0,05 (1.771 vectores).
- B. Mezcla por historial: un vector de pesos por tramo de historial del candidato (0, 1 y 2
  o más procesos). Como el MRR es un promedio por consulta, cada tramo se elige por separado
  sobre las corridas de la grilla de A.
- C. Mezcla aprendida (FWLS, `sill_feature-weighted_2009`, con pérdida por pares): entradas
  normalizadas de LR (log p), CF, TF-IDF, Etapa 2 y −días sin actividad, con pesos que dependen
  de rasgos del candidato (constante, tiene historial, log(1 + historial)). Aprende su propia
  penalización por actividad, así que no comparte el filtro. La regularización se elige dentro
  de P1 (ajuste en sus primeros dos tercios, control en el último). Se ajusta en P1 y se evalúa
  en P2.
- El último escalón de la escalera anidada.

Cada familia elige su configuración en P1. La de mayor MRR en P2 es el sistema final. Su MRR en
P2 queda algo optimista por esa selección; test sigue limpio porque se congela antes. El
sistema final y la escalera van a test en la misma corrida, y la diferencia entre el último
escalón y el sistema final mide cuánto gana rebalancear los pesos.

## 7. Boosting (exploratorio, solo en validación)

Cambio del 2026-12-06: se prueba de forma exploratoria, solo en validación (P1 para elegir, P2
para comparar), sin compromiso de llevarlo a test ni al paper. Si vale la pena, el equipo
decide si entra en la corrida final junto con las correcciones del GRU (`cierre_v3.md`,
"Siguiente paso"), con una regla de entrada escrita antes de mirar P2.

Resultado exploratorio (2026-12-06; rama `boosting-exploratorio` del worktree v3, notebook
`scripts/03_boosting_exploratorio.ipynb`, módulo `src/jth/boosting.py`, pruebas en
`tests/test_boosting.py`). Un XGBoost (objetivo logístico) reordena el top 200 de la mezcla A
elegida en P1 (contiene la oferta relevante en el 98 % de las consultas). Se entrena con P1;
profundidad y árboles se eligen dentro de P1 (2/3 para ajustar, 1/3 de control). Dos variantes
sobre la misma tabla: completa (variables de la LR oficial, actividad, historial del candidato
al estilo de Volkovs y los puntajes de LR, CF, TF-IDF y perfil) y pura (sin esos puntajes).
MRR en P2: A 0,523; completa 0,596, +0,074 [+0,058; +0,092] (con historial +0,069, nuevos
+0,076); pura 0,524, +0,002 [−0,018; +0,022]. Completa menos pura: +0,072, casi todo en
candidatos nuevos (+0,099). Con 5 semillas: completa 0,593 ± 0,004, pura 0,521 ± 0,006. La
variable con más ganancia es el puntaje normalizado del perfil. Como referencia, la mezcla
aprendida lineal (C), también entrenada en P1, queda en 0,499. Decisión (2026-12-06): no entra en la corrida final;
el paper lo menciona en conclusiones o trabajo futuro (`paper.md`, ítem 13).

Decisión anterior (2026-11-30): no se construye y el paper lo declara como trabajo futuro. Respondería
si un solo modelo no lineal sobre atributos crudos (contenido, coincidencias, historial del
candidato, actividad) iguala o supera al diseño por piezas, y sería la versión mejorada de la
LR oficial (no lineal, con atributos que respetan el tiempo y con la actividad incluida). No es
necesario para las preguntas centrales, y su costo (lista de atributos, cálculo sin
información futura, datos de entrenamiento) ponía en riesgo cerrar el resto. No se agrega
XGBoost. El diseño que se había previsto queda abajo como referencia.


Sigue la solución ganadora del RecSys Challenge 2017 (`volkovs_content-based_2017`, leída en
texto completo; resumen en `docs/revision_bibliografica.md`, A5). No es un modelo que combina
los scores de nuestros componentes. Es un único gradient boosting (XGBoost, objetivo
logístico) sobre features crudas en cinco grupos, adaptados a nuestra tarea:

1. Contenido del candidato: sus atributos de perfil, con las categóricas en 1-de-n.
2. Contenido de la oferta, de la misma forma.
3. Coincidencias candidato-oferta: intersecciones de tokens y diferencias o igualdades de
   atributos comparables.
4. Interacción candidato-oferta: la similitud de contenido promedio entre la oferta y las
   ofertas que el candidato tuvo antes. Es el grupo que más pesa en el paper.
5. Temporal: el grupo 4, pero solo con la última oferta del candidato.

Dos cambios respecto del paper, por nuestro protocolo:

- Todas las features se calculan solo con datos anteriores a t. El paper calcula las de
  interacción con todo el entrenamiento, incluyendo interacciones posteriores al par.
- Se agrega la actividad de la oferta como sexto grupo (días sin actividad, popularidad
  reciente), porque en JTH el tiempo domina la señal.

Del paper se toman también el muestreo balanceado por oferta (hasta 40 positivos y 40
negativos por oferta; aquí los negativos se toman al azar entre candidatos sin proceso con
ella) y sus parámetros típicos como punto de partida (eta 0,1, max_depth 15, colsample 0,6,
entre 500 y 1.000 árboles).

Protocolo: se entrena en P1, se evalúa en P2 y para test se reentrena con toda la validación,
como la mezcla aprendida del v2. Se compara contra la escalera del ensamble. Requiere
XGBoost como dependencia.

## 8. Selección y congelamiento del v3

- Cada familia elige su configuración en P1. Los sistemas se comparan en P2 con diferencias
  pareadas contra LR y contra el escalón anterior de su escalera.
- Antes del congelamiento, los parámetros se vuelven a elegir con la validación completa,
  con la misma regla para todas las familias. El v2 mezcló reglas, y el v3 no.
- Se escribe `results/v3_frozen.json` antes de tocar test, con los finalistas, sus parámetros,
  los controles pareados, las variantes de los escalones y las referencias.
- Flujo (2026-11-30): el congelamiento del punto de control se reemplaza. El notebook se corre
  completo hasta el congelamiento, el nuevo `v3_frozen.json` se commitea (el notebook lo exige
  para habilitar test) y el notebook se corre completo otra vez desde 0, verificando que la
  selección no cambió y evaluando test una vez. Esa segunda corrida es la versión final.

## 9. Análisis de parámetros

Reemplaza las Figuras 5 y 6 del informe intermedio, que se calcularon sobre toda la
validación y, en el caso de la Figura 6, sin filtro.

- Una sola figura con dos o tres paneles. Primero, el filtro suave fijo según la tasa λ/τ,
  con LR y TF-IDF. El eje puede expresarse como vida media en días, ln 2 / tasa, y la tasa
  más baja del v2 equivale a unos 248 días. Segundo, MRR según α para la mezcla ponderada y el
  RRF limpio, con el filtro compartido aplicado. Tercero, si cabe, el filtro aprendido según H
  y λ.
- Cada panel muestra P1 y P2 y marca el valor elegido, y los límites conocidos se dibujan como
  referencias.
- Una función del notebook calcula estas curvas para cualquier familia desde el registro de
  configuraciones. Las grillas completas quedan como tablas en la misma sección.

## 10. Corrida de test

- Los modelos se reajustan con el entrenamiento oficial y la lista de `results/v3_frozen.json`
  se evalúa una sola vez.
- Incertidumbre: bootstrap pareado por bloques de 7 días, 2.000 remuestreos, semilla 42, como
  en el v2.
- Se reportan las diferencias pareadas de cada escalón, siempre separando candidatos con
  historial y nuevos.
- Es la tercera evaluación de test del v3, después de la de la Etapa 1, del punto de control
  del 2026-11-28 y del congelamiento del 2026-11-30 (qué cambió después de cada una, en
  § Estado). El paper no reporta las anteriores (`paper.md`, ítem 11). Los resultados congelados de la Etapa 1 se muestran aparte,
  tal como quedaron.

## 11. Sección auxiliar: descomposición del CF limpio

Era la tarea de menor prioridad. Decidido el 2026-11-30: se construye en código, va al notebook
y a un anexo del paper, no al póster.

El CF limpio difiere del oficial (`hybrid_recency_cf_baseline.py`) en tres cosas:

1. El catálogo. El oficial solo incluye ofertas con algún proceso en entrenamiento o test, lo
   que usa información futura. El limpio usa todas las ofertas publicadas hasta t. Se espera
   que esto baje el MRR, porque hay más competidores.
2. La agregación del historial. El oficial sobrescribe las similitudes con `dict.update` en
   vez de sumarlas, en un orden que depende del hash. El limpio suma. Se espera que esto suba
   el MRR en candidatos con historial.
3. Los empates. El oficial ordena por id y el limpio usa una prioridad fija con semilla 42.

El efecto neto es +0,005 (0,114 → 0,119). El 0,119 del paper viene del mismo código oficial,
que nuestra réplica deja en 0,114, así que la coincidencia con el CF limpio es casual.

La escalera en código: CF oficial → corregir solo la suma, manteniendo el catálogo oficial →
limpiar también el catálogo (igual al CF limpio), con los empates fijos en todos los
escalones. Concretamente: 0, CF oficial tal como lo corre su código; 1, reimplementación con
el catálogo oficial, sobrescritura en un orden fijo y empates fijos (mide empates y orden, y
valida la reimplementación); 2, sumar en vez de sobrescribir, con el catálogo oficial; 3,
catálogo limpio, que es exactamente el CF limpio. Son referencias sin parámetros, así que
corren en test junto con la corrida final.

## 12. Salidas para el póster y el paper

Todas se generan desde el notebook, en inglés.

- Tabla principal de test: MRR global, con historial y nuevos, nDCG@10 y diferencia con LR
  con su intervalo.
- Tabla de diferencias pareadas por escalón (filtros, escalera anidada del ensamble, sistema
  final frente al último escalón).
- Figura de análisis de parámetros.
- Figuras de datos de la sección 1.
- Anexos: filtro sobre todas las referencias en P2, variantes de campos de TF-IDF, grillas
  completas, validación frente a test, resultados congelados de la Etapa 1, GRU frente al
  perfil con sus semillas y descomposición del CF limpio.

## 13. Pendiente de definir

- Nada. Los hiperparámetros del modelo secuencial quedaron fijados en §5. El boosting se
  reabrió el 2026-12-06 como prueba exploratoria en validación (§7).
