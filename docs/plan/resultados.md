# Plan de resultados finales (notebook v3)

Parte del [plan general](general.md). Describe qué se construye en el notebook v3, en qué orden
y con qué decisiones de diseño. Las secciones siguen el orden del notebook. Donde una
decisión es una opción por defecto que todavía se puede ajustar, se indica.

## Estado (2026-11-28)

Bloques 1 a 3 hechos en `scripts/02_resultados_finales_v3.ipynb`, congelados en
`results/v3_frozen.json` y evaluados una vez en test. El modelo secuencial (§5), el boosting
(§7) y la descomposición del CF en código (§11) no se construyeron y esperan confirmación del
equipo. Decisiones que se tomaron al implementar y que el plan no fijaba:

- **Grilla de λ del filtro aprendido**: potencias de dos de 1/256 a 16, más 0 e ∞. Con la
  primera extensión (1/16 a 16) el óptimo de LR quedó en el borde inferior, y se extendió de
  nuevo antes de congelar, como indica §3.1. El óptimo final de LR es λ = 1/32.
- **Regla para pasar a test** (§3.2): un modelo base pasa con su escalera solo si su mejor
  versión filtrada alcanza en P2 el MRR de LR sin filtro. Pasan LR y TF-IDF. Las variantes de
  campos distintas de "sin `job_category` ni `expertise_area`" quedan en el anexo de validación.
- **Familias del v2** (fusión de rangos original, mezcla por historial, mezcla aprendida): no
  se vuelven a correr. El v3 muestra sus resultados de test tal como quedaron (`v2_test.csv`).
- **RRF limpio**: la grilla incluye la compuerta (LR solo para candidatos nuevos), como en el
  v2, además de α. Ambos se eligen en P1.
- **Escalera del ensamble**: cada escalón busca en todo el símplex (se permiten pesos cero). El
  escalón "LR + suave fijo" conserva la fórmula de LR (log p); las mezclas usan min-max.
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
- Dependencias nuevas solo cuando se usan, con `uv add`: PyTorch para el modelo secuencial y,
  si se llega al boosting, XGBoost.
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
- Pérdida: la de ranking de GRU4Rec (BPR o TOP1, o sus versiones -max de
  `hidasi_recurrent_2018`), con los demás candidatos del batch como negativos. No se usa
  regresión sobre el vector del siguiente candidato: con error cuadrático lo óptimo es el
  promedio condicional, y el modelo se reduciría a un perfil promedio ponderado.
- La representación de la oferta en el día t usa solo sus candidatos anteriores a t.
- Para P1 y P2 se entrena con el entrenamiento reducido. Para test se reentrena con el
  entrenamiento oficial. Los hiperparámetros parten de los del paper de GRU4Rec y solo se
  ajusta lo mínimo en P1.
- Ofertas sin historial y atributos sensibles: igual que en el perfil.

### 5.3 Comparación

Se compara directamente contra el perfil con decaimiento, que ya pondera por orden pero sin
aprender nada, y contra el perfil por máximo. Responde si aprender el orden aporta por sobre
una agregación simple. Con tan pocos datos es posible que no lo haga, y eso también es un
resultado: Ludewig y Jannach (`ludewig_evaluation_2018`) reportan que métodos simples, como
los vecinos cercanos, suelen igualar a GRU4Rec. El mejor modelo de la Etapa 2 entra al
ensamble.

Se descartan los semantic IDs (TIGER, `rajput_recommender_2023`). Resuelven el cold-start
con códigos derivados del contenido, pero requieren un cuantizador y un modelo generativo, y
puntuar cada par oferta-candidato decodificando es caro. Están pensados para catálogos mucho
más grandes que este. Quedan como trabajo relacionado o futuro.

## 6. Ensambles

- Se mantienen las familias del v2 como registro: fusión de rangos original, mezcla
  ponderada, mezcla por historial y mezcla aprendida.
- RRF limpio. La comparación del v2 entre RRF + SF y LR + SF cambiaba tres cosas a la vez:
  el método, los parámetros del filtro (τ 30, λ 0,5 frente a τ 90, λ 0,25) y la versión del CF
  (oficial, con la fuga del catálogo). Además, el α de RRF se eligió con toda la validación y
  el de la mezcla en P1. El RRF limpio usa CF limpio, el filtro compartido y α elegido en P1.
- Filtro compartido. Todos los sistemas basados en LR usan los mismos parámetros de filtro,
  los que se elijan en P1 para LR + SF con la grilla extendida (opción por defecto). Así las
  diferencias entre ellos miden solo la forma de combinar.
- Escalera del ensamble, un componente por escalón: LR + SF → + CF (mezcla ponderada) → +
  TF-IDF → + Etapa 2. Es la misma mezcla ponderada de scores normalizados, extendida a cuatro
  componentes, con pesos en una grilla de pasos de 0,25 elegida en P1 y el filtro compartido
  aplicado después de combinar.
- Sin compuerta. Un componente sin señal da cero y no aporta a la mezcla. CF da cero en
  candidatos nuevos y el perfil da cero en ofertas sin historial.
- Cada escalón se reporta separado por candidatos con historial y nuevos. En la Etapa 1, toda
  la ganancia de la mezcla sobre LR + SF vino de los candidatos con historial (0,287 → 0,366,
  +0,079, que ponderado por el 38 % da el +0,030 global), porque en nuevos el ensamble es LR +
  SF por construcción. TF-IDF y la Etapa 2 apuntan a los nuevos.

## 7. Boosting (objetivo secundario)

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

## 10. Segunda corrida de test

- Los modelos se reajustan con el entrenamiento oficial y la lista de `results/v3_frozen.json`
  se evalúa una sola vez.
- Incertidumbre: bootstrap pareado por bloques de 7 días, 2.000 remuestreos, semilla 42, como
  en el v2.
- Se reportan las diferencias pareadas de cada escalón, siempre separando candidatos con
  historial y nuevos.
- Se declara como segunda corrida de test. Los resultados congelados de la Etapa 1 se muestran
  aparte, tal como quedaron.

## 11. Sección auxiliar: descomposición del CF limpio

Es la tarea de menor prioridad. Para el paper basta, al principio, con explicarlo en palabras.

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
escalones. Son referencias, así que pueden correr en test junto con la segunda corrida.

## 12. Salidas para el póster y el paper

Todas se generan desde el notebook, en inglés.

- Tabla principal de test: MRR global, con historial y nuevos, nDCG@10 y diferencia con LR
  con su intervalo.
- Tabla de diferencias pareadas por escalón.
- Figura de análisis de parámetros.
- Figuras de datos de la sección 1.
- Anexos: filtro sobre todas las referencias en P2, variantes de campos de TF-IDF, grillas
  completas, validación frente a test y resultados congelados de la Etapa 1.

## 13. Pendiente de definir

- Los hiperparámetros concretos del modelo secuencial se fijan al implementarlo, partiendo de
  los valores del paper de GRU4Rec.
- La lista exacta de atributos de cada grupo de features del boosting se fija al
  implementarlo, porque el paper no la da completa.
