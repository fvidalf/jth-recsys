# Revisión bibliográfica: temas de método y de contexto

Revisión descriptiva hecha el 2026-11-28. Las entradas están en `references/revision.bib`:
43 referencias verificadas (40 iniciales y 3 agregadas después a pedido, en A4), ninguna repetida respecto de `references/recsys.bib` ni de
`references/candidatas.bib`. Cada trabajo se describe según lo que dice el propio trabajo, sin
evaluarlo ni compararlo con el proyecto.

**Verificación.** Cada referencia se comprobó contra Crossref (por DOI) o, si no tenía DOI,
contra arXiv, PMLR, CEUR-WS o los proceedings de NeurIPS. DBLP bloqueó el acceso automático con
una verificación anti-bots y ACM DL respondió 403, así que no se usaron. Los abstracts se
obtuvieron de OpenAlex, arXiv o Semantic Scholar.

**Nivel de lectura.** Cada referencia indica uno de estos niveles:
- *Texto completo*: se leyó el cuerpo entero.
- *Texto completo, lectura selectiva*: se leyó el texto disponible en las secciones indicadas
  (método, datos, conclusiones), no todo el artículo.
- *Solo abstract*.
- *Solo metadatos*: el abstract no estaba accesible. La descripción se basa en el título y en el
  resumen automático de Semantic Scholar, y así se indica.

Los temas A1, A2 y B3 se cruzan con referencias que ya están en los `.bib` existentes (Ding y Li
2005, Koren 2009, Burke 2002, Jahrer et al. 2010, Cormack et al. 2009, Wolpert 1992). No se
repiten aquí.

---

## A. Temas de método

### A1. Filtrado o ponderación por actividad reciente, frescura o disponibilidad

**`campos_time-aware_2014`**: Campos, Díez y Cantador (UMUAI, 2014).
Revisa los sistemas recomendadores que usan el tiempo (*time-aware recommender systems*) y
analiza los protocolos de evaluación offline que usan esos trabajos. Propone un marco
metodológico para describir esos protocolos (cómo se corta el tiempo, qué datos se usan para
entrenar y para evaluar) con el fin de que las evaluaciones sean justas y reproducibles.
*Lectura: solo metadatos (título y resumen automático de Semantic Scholar). El abstract está
restringido por la editorial y no se encontró una copia abierta.*

**`das_google_2007`**: Das, Datar, Garg y Rajaram (WWW 2007).
Describe el sistema de filtrado colaborativo de Google News, un entorno con millones de usuarios
y un catálogo de ítems que cambia continuamente. Combina tres métodos (clustering con MinHash,
PLSI y conteos de co-visitación) mediante un modelo lineal, sin usar el contenido de las
noticias, y reporta resultados en el tráfico real del sitio.
*Lectura: solo abstract.*

**`liu_personalized_2010`**: Liu, Dolan y Pedersen (IUI 2010).
Analiza registros de clics de usuarios de Google News para estudiar cómo cambian sus intereses
en el tiempo. A partir de eso propone un marco bayesiano que predice el interés actual de un
usuario combinando su propia actividad con las tendencias de noticias de todos los usuarios.
Ese recomendador de contenido se combina con el filtrado colaborativo existente, y el híbrido se
evalúa en tráfico real.
*Lectura: solo abstract.*

**`chu_personalized_2009`**: Chu y Park (WWW 2009).
Aborda la recomendación de contenido dinámico (noticias del módulo *Today* de la portada de
Yahoo!), donde hay que identificar a tiempo los ítems nuevos de buena calidad y servir a usuarios
nuevos. Mantiene perfiles de contenido cuyas características temporales (popularidad y frescura)
se actualizan en tiempo real, junto con perfiles de usuario. Sobre ambos ajusta modelos de
regresión bilineal que puntúan ítems nuevos para usuarios existentes y nuevos.
*Lectura: solo abstract.*

**`ji_re-visit_2020`**: Ji, Sun, Zhang y Li (SIGIR 2020, short paper).
Revisa cómo se define la línea base de popularidad (MostPop) en 12 artículos y 6 librerías.
Observa que suele contar interacciones en todo el conjunto de entrenamiento, lo que no refleja
la popularidad en el momento de la consulta y puede recomendar ítems publicados después de ella.
En MovieLens, una popularidad calculada en el momento de cada interacción mejora la línea base
en 70% o más.
*Lectura: solo abstract.*

### A2. Híbridos de contenido y filtrado colaborativo: mezcla de scores, fusión de rankings, normalización

Ver también en C: `sill_feature-weighted_2009` (stacking lineal ponderado por meta-features) y
`bruch_analysis_2023` (combinación convexa frente a RRF).

**`lee_analyses_1997`**: Lee (SIGIR 1997).
Estudia por qué combinar varias fuentes de evidencia (distintos sistemas o representaciones de
una consulta) mejora la recuperación de documentos, y cómo conviene combinarlas. Propone un
método de combinación coherente con esa explicación y compara el uso de rangos frente al uso de
scores de similitud, sobre colecciones de recuperación de información.
*Lectura: solo abstract.*

**`montague_relevance_2001`**: Montague y Aslam (CIKM 2001).
Descompone la metabúsqueda (combinar las listas de varios buscadores) en tres subproblemas:
normalizar los scores de cada sistema, estimar los scores de documentos que un sistema no
recuperó, y combinar. Propone dos técnicas nuevas de normalización y estimación, y muestra
empíricamente que esa elección cambia de forma importante el rendimiento de algoritmos de
combinación conocidos.
*Lectura: solo abstract.*

**`rendle_factorization_2010`**: Rendle (ICDM 2010).
Introduce las Factorization Machines, un predictor general sobre cualquier vector de features
reales que modela las interacciones entre variables con parámetros factorizados. Así puede
estimar interacciones en datos muy dispersos, que es el caso de los recomendadores. El modelo se
evalúa en tiempo lineal, y el artículo muestra que puede imitar modelos de factorización
específicos (MF, SVD++, PITF, FPMC) cambiando solo la codificación de las features.
*Lectura: solo abstract.*

**`cheng_wide_2016`**: Cheng et al. (DLRS 2016).
Propone Wide & Deep, que entrena de forma conjunta un modelo lineal ancho sobre productos
cruzados de features dispersas (memorización) y una red profunda con embeddings densos
(generalización). Se evaluó en Google Play con experimentos online sobre adquisición de apps,
frente a variantes solo-ancha y solo-profunda.
*Lectura: solo abstract.*

### A3. Representaciones de un ítem a partir de los usuarios que interactuaron con él

**`sarwar_item-based_2001`**: Sarwar, Karypis, Konstan y Riedl (WWW 2001).
Estudia el filtrado colaborativo basado en ítems: primero se analiza la matriz usuario-ítem para
calcular relaciones entre ítems y luego se usan para recomendar. Cada ítem queda descrito por el
vector de usuarios que lo calificaron. Compara varias medidas de similitud ítem-ítem y varias
formas de generar la predicción.
*Lectura: solo abstract.*

**`yan_interview_2019`**: Yan, Le, Song, Zhang, Zhang y Zhao (KDD 2019).
Aborda el emparejamiento entre ofertas y currículums. Propone aprender la preferencia latente de
una oferta a partir del historial de todos los candidatos que fueron entrevistados para ella, y
la de un candidato a partir de sus postulaciones anteriores. Esto se implementa con un módulo de
memoria (*profiling memory*) dentro de una red de matching entrenada de extremo a extremo, con
datos reales de la plataforma de reclutamiento Boss Zhipin.
*Lectura: solo abstract.*

**`pizzato_recon_2010`**: Pizzato, Rej, Chung, Koprinska y Kay (RecSys 2010).
Define los recomendadores recíprocos, donde las personas son a la vez sujeto y objeto de la
recomendación (citas, mentorías, empleo). Presenta RECON, un recomendador recíproco para citas en
línea evaluado con datos de un sitio australiano. Tener en cuenta la reciprocidad sube la tasa de
éxito del top-10 de 23% a 42%, y llega a 26% para usuarios nuevos. El abstract no detalla cómo se
construye la representación de cada usuario, y ese punto no se verificó.
*Lectura: solo abstract.*

**`barkan_item2vec_2016`**: Barkan y Koenigstein (MLSP 2016).
Formula el filtrado colaborativo basado en ítems como un problema de embeddings neuronales al
estilo word2vec (skip-gram con negative sampling). Los conjuntos de ítems que aparecen juntos
hacen el papel de contexto. El método, item2vec, aprende embeddings de ítems sin necesitar la
identidad del usuario y se compara con SVD.
*Lectura: solo abstract.*

### A4. Recomendación secuencial (GRU4Rec, SASRec)

**`hidasi_session-based_2016`**: Hidasi, Karatzoglou, Baltrunas y Tikk (ICLR 2016). *GRU4Rec.*
Aplica redes recurrentes con GRU a la recomendación basada en sesiones, donde no hay perfil de
usuario de largo plazo.
- **Arquitectura.** La entrada es el ítem actual en codificación 1-de-N; probaron también un
  embedding y les funcionó peor. Siguen una o más capas GRU y capas feedforward opcionales, y la
  salida es un score para cada ítem.
- **Entrenamiento.** Introduce mini-batches paralelos por sesión, con el estado oculto
  reiniciado cuando una sesión termina. Los negativos son los ítems de los otros ejemplos del
  mini-batch, lo que equivale a muestrear por popularidad. Usa pérdidas de ranking por pares: BPR
  y una nueva, TOP1.
- **Datos y evaluación.** RecSys Challenge 2015 (clics de e-commerce) y un servicio de video, con
  entrenamiento y prueba separados por tiempo (el último día como prueba). Las métricas son
  recall@20 y MRR@20, y se compara con POP, S-POP, item-KNN y BPR-MF.

*Lectura: texto completo, lectura selectiva (introducción, método, datos y líneas base).*

**`hidasi_recurrent_2018`**: Hidasi y Karatzoglou (CIKM 2018).
Continuación de GRU4Rec. Propone nuevas funciones de pérdida de ranking para RNN en
recomendación (las variantes "top-k gains", como BPR-max y TOP1-max) y más muestras negativas,
además de otros ajustes. Reporta mejoras de hasta 35% en MRR y Recall@20 sobre la versión
anterior, y una prueba A/B online.
*Lectura: solo abstract. Los nombres de las pérdidas se comprobaron en el texto de arXiv
(1706.03847).*

**`kang_self-attentive_2018`**: Kang y McAuley (ICDM 2018). *SASRec.*
Propone un modelo secuencial de autoatención para predecir el siguiente ítem de un usuario.
- **Arquitectura.** Usa los n ítems más recientes, con embedding de ítem más un embedding de
  posición aprendido. Apila bloques de autoatención causal (no mira ítems futuros) con red
  feedforward por posición, conexiones residuales, normalización de capa y dropout. El score
  final es el producto con el embedding compartido de los ítems.
- **Entrenamiento.** Entropía cruzada binaria con un negativo muestreado por paso.
- **Datos y evaluación.** Amazon Beauty, Amazon Games, Steam y MovieLens-1M, con partición
  *leave-one-out* por usuario (último ítem para prueba, penúltimo para validación). Se compara
  con modelos de cadenas de Markov, CNN y RNN (incluido GRU4Rec).

*Lectura: texto completo, lectura selectiva (método y configuración experimental).*

**`li_time_2020`**: Li, Wang y McAuley (WSDM 2020). *TiSASRec.*
Extiende la autoatención secuencial para que modele, además de la posición de cada interacción,
el intervalo de tiempo entre interacciones. La mayoría de los modelos secuenciales usan solo el
orden. Estudia el efecto de distintas codificaciones de posición e intervalo, y compara con
modelos secuenciales en datos dispersos y densos.
*Lectura: solo abstract.*

**`ludewig_evaluation_2018`**: Ludewig y Jannach (UMUAI, 2018).
Compara a fondo algoritmos de recomendación por sesiones en varios conjuntos de datos y
métricas: GRU4Rec, modelos de Markov factorizados (FISM, Fossil) y métodos simples, como vecinos
cercanos sobre sesiones. Reporta que los métodos simples a menudo igualan o superan a los basados
en redes profundas.
*Lectura: solo abstract (más la introducción).*

**`hidasi_parallel_2016`**: Hidasi, Quadrana, Karatzoglou y Tikk (RecSys 2016). *p-RNN.*
Extiende GRU4Rec para usar features de los ítems clickeados en la sesión.
- **Features.** Imagen: vector de 1.024 dimensiones de GoogLeNet preentrenada en ImageNet,
  extraído de la miniatura del video y normalizado L2, sin fine-tuning. Texto: bolsa de unigramas
  y bigramas del título y la descripción, ponderada con TF-IDF. Ambas entran directo a la red,
  sin capa de embedding, porque agregarla les funcionó peor.
- **Arquitecturas.** Hay una GRU por representación (ID 1-de-N, imagen, texto) y sus estados
  ocultos se combinan de tres maneras: concatenados (*parallel*), con una matriz de salida
  compartida (*shared-W*) o multiplicando elemento a elemento el estado de la subred de features
  con el de la subred de ID (*interaction*). Se comparan con usar solo ID, solo features o la
  entrada concatenada.
- **Salida.** Sigue siendo un score por id de ítem. Las features entran solo por la entrada; la
  matriz de salida (oculto a salida) es una matriz de parámetros por ítem que el artículo llama
  *item feature matrix*. En la evaluación se quitan del conjunto de prueba los ítems que no
  estaban en entrenamiento.
- **Pérdida y entrenamiento.** TOP1 con negativos tomados de las otras sesiones del mini-batch,
  optimizada con adagrad. Propone estrategias de entrenamiento distintas de la simultánea:
  alternada por época, residual (cada subred se entrena sobre el error residual de las
  anteriores) e intercalada por mini-batch.
- **Datos.** Dos conjuntos propietarios: VIDXL (videos, con miniaturas) y CLASS (sitio de
  avisos clasificados, con texto). El último día queda como prueba, con recall@20 y MRR@20, y se
  compara con item-kNN y con GRU4Rec de 100 y 200 unidades.

*Lectura: texto completo, lectura selectiva (método, extracción de features y configuración
experimental), en la copia del primer autor. La cita está verificada en Crossref.*

**`li_text_2023`**: Li, Wang, Li, Fu, Shen, Shang y McAuley (KDD 2023). *Recformer.*
Modelo secuencial sin ids de ítem. Cada ítem se escribe como una "oración" que aplana sus pares
atributo-valor en texto, y la secuencia del usuario pasa a ser una secuencia de oraciones.
- **Arquitectura.** Un Transformer bidireccional al estilo Longformer codifica tanto la
  secuencia como cada ítem por separado. El score del siguiente ítem es la similitud coseno
  entre la representación de la secuencia y la del ítem, que sale de su texto, así que el
  contenido está también en la salida. No hay tabla de embeddings por ítem.
- **Entrenamiento.** Pre-entrenamiento con modelado de lenguaje enmascarado y una tarea
  contrastiva ítem-ítem, seguido de un fine-tuning en dos etapas que mantiene una matriz de
  features de ítem recalculada con el propio modelo.
- **Datos.** Seis categorías de Amazon como dominios objetivo, en escenarios supervisado,
  zero-shot y cold-start. Para cold-start separa los ítems de prueba que nunca aparecieron en
  entrenamiento y compara con SASRec, que solo usa ids.

*Lectura: texto completo, lectura selectiva (formulación, predicción, entrenamiento y sección de
cold-start), en arXiv:2305.13731. La cita está verificada en Crossref.*

**`rajput_recommender_2023`**: Rajput et al. (NeurIPS 2023). *TIGER.*
Recuperación generativa para recomendación secuencial: un modelo Transformer
encoder-decoder (T5X, 4 capas en cada lado) genera de forma autorregresiva el *Semantic ID* del
siguiente ítem.
- **Asignación de IDs.** El texto de cada ítem se codifica con Sentence-T5 (768 dimensiones).
  Un RQ-VAE (codificador de 512-256-128 a una latente de 32) cuantiza esa latente en 3 niveles
  residuales, cada uno con un codebook de 256 vectores inicializado con k-means. El resultado
  es una tupla de 3 códigos, de grueso a fino. A los ítems que comparten los tres códigos se les
  agrega un cuarto token que los distingue (0 si no hay colisión), así que cada ítem queda con un
  ID de longitud 4. La entrada al modelo es un token de usuario (hashing a 2.000 tokens) seguido
  de los Semantic IDs del historial.
- **Ítems nuevos.** Se simulan sacando del entrenamiento el 5% de los ítems de prueba de Amazon
  Beauty. Después de entrenar, el RQ-VAE asigna Semantic IDs a todos los ítems, incluidos los no
  vistos. Ante un ID predicho se recupera el ítem visto con ese ID, y también los no vistos que
  comparten los tres primeros códigos. Un hiperparámetro ε fija la proporción máxima de ítems no
  vistos en el top-K. Se compara con un kNN sobre el mismo espacio semántico.
- **Otros datos.** Amazon Beauty, Sports and Outdoors y Toys and Games.

*Lectura: texto completo, lectura selectiva (construcción de Semantic IDs, detalles de
implementación y sección de cold-start), en arXiv:2305.05065 v3. La cita está verificada en
Crossref: NeurIPS 36, pp. 10299–10315.*

### A5. Solución ganadora del RecSys Challenge 2017 (XING)

**Cita verificada.** Volkovs, M., Yu, G. W. y Poutanen, T. (2017). *Content-based Neighbor
Models for Cold Start in Recommender Systems.* Proceedings of the Recommender Systems Challenge
2017, ACM, pp. 1–6. DOI 10.1145/3124791.3124792. Crossref confirma el título, los autores, las
páginas y el DOI. El texto se leyó de la copia del primer autor
(`https://www.cs.toronto.edu/~mvolkovs/recsys2017_challenge.pdf`), cuyo pie de página remite a ese
mismo DOI. El equipo se llamó *layer6.ai* y ganó la fase offline y la online. El desafío lo
describe `abel_recsys_2017` (ya en `candidatas.bib`).

**`volkovs_content-based_2017`**. *Lectura: texto completo.*

**Tarea y datos.** XING publicó interacciones usuario-oferta de su red profesional.
- **Fase offline.** 1.497.020 usuarios, 1.306.054 ofertas y 322.776.002 interacciones en cuatro
  meses, de seis tipos: *impression*, *click*, *bookmark*, *reply*, *delete* y *recruiter*. La
  última es interés del reclutante. Hay que producir, para cada una de las 46.559 ofertas
  objetivo, un ranking top-100 entre 74.840 usuarios objetivo. Todas las ofertas objetivo son
  cold start, y el conjunto de prueba está adelantado en el tiempo.
- **Puntaje oficial.** Por par recomendado: 1 por click, 5 por bookmark o reply, 20 por
  recruiter y −10 si solo hubo delete. Se suman bonos por usuario premium (×2) y por oferta con
  al menos un acierto (50 si es pagada, 25 si no).
- **Fase online.** 1M de usuarios, 853.058 ofertas y 92.949.361 interacciones. Cada día llegan
  usuarios y ofertas objetivo nuevos. Hay que recomendar como máximo 1 oferta por usuario y 250
  usuarios por oferta, las recomendaciones se envían al sistema en producción y el feedback se
  publica al día siguiente.

**Formulación.**
- **Etiqueta.** Las interacciones *impression, click, bookmark, reply* y *recruiter* se tratan
  como un único tipo "positivo". El modelo predice P(y_uv = 1), la probabilidad de que el usuario
  u interactúe positivamente con la oferta v.
- **Matrices de interacción.** Hay una matriz por tipo de interacción. Las interacciones
  repetidas del mismo par se agregan en un conteo, y se guarda la fecha de la más reciente.

**Features (5.416 en total, en cinco categorías).**
1. **Contenido del usuario.** Todos sus atributos de perfil. Las variables categóricas pasan a
   1-de-n, eliminando categorías que aparecen en menos de 500 usuarios.
2. **Contenido de la oferta.** Igual que el anterior, con umbral de 500 ofertas.
3. **Contenido usuario-oferta** (coincidencias):
   - intersect(jobroles(u), tags(v)) e intersect(jobroles(u), title(v));
   - career_level(u) − career_level(v);
   - indicadores de igualdad de career_level, discipline_id, industry_id, country y region.
4. **Interacción usuario-oferta.** Es la similitud promedio de contenido entre v y las ofertas
   v′ con que u interactuó, excluyendo v: (1/|V(u)\v|) Σ sim(v, v′). sim es un vector de 12
   features:
   - cuatro intersecciones entre tags y title de v y v′;
   - la diferencia de career_level;
   - indicadores de igualdad de career_level, discipline, industry, employment, country y region;
   - la distancia en km entre las coordenadas de v y v′.

   Se calcula por separado para cada uno de los seis tipos de interacción y los resultados se
   concatenan. Los autores lo describen como el análogo del vecino por ítems de Sarwar et al.
   (`sarwar_item-based_2001`), con similitud de contenido en vez de similitud de interacción. Las
   features análogas por usuario se omiten porque no aplican a ofertas cold start.
5. **Temporal usuario-oferta.** Las mismas features que en (4), pero usando solo la última
   oferta con que u interactuó en cada tipo. Probaron un promedio ponderado por tiempo, pero el
   factor de suavizado era difícil de ajustar y no mejoró los resultados.

En todas las features, intersect es el tamaño de la intersección de conjuntos e I es un
indicador binario. Si falta información, la feature vale 0. Parte de las features se inspira en
la solución de 2016 de Pacuk et al. (`pacuk_recsys_2016`).

**Modelo.**
- **Elección.** Gradient boosting (GBM) con XGBoost (`chen_xgboost_2016`) y objetivo logístico.
  Probaron redes densas de 1 a 5 capas ocultas y las descartaron por ser difíciles de entrenar con
  entradas dispersas y de rangos muy distintos.
- **Parámetros típicos.** eta = 0,1, max_depth = 15, colsample_bytree = 0,6 y entre 500 y 1.000
  árboles. No observaron sobreajuste.
- **Envío final offline.** Una mezcla de dos GBM entrenados con distintos parámetros.

**Entrenamiento y validación.**
- **Partición.** Adelantada en el tiempo: las últimas dos semanas forman la validación.
- **Objetivos de validación.** Se eligen al azar 20.000 ofertas con al menos una interacción
  positiva en ese periodo. Sus usuarios (unos 50.000) son los usuarios objetivo. Todas las
  interacciones de esas ofertas se quitan del entrenamiento para simular cold start.
- **Muestreo orientado a la oferta.** Por cada oferta se muestrean hasta 40 usuarios positivos y
  40 negativos:
  - los positivos se muestrean según el peso del puntaje (recruiter 4 veces más que
    bookmark/reply y 20 veces más que click);
  - los negativos salen de usuarios que solo eliminaron la oferta;
  - si no hay suficientes eliminaciones, los negativos se toman al azar entre todos los usuarios
    que no interactuaron con ella.

  Antes de muestrear se eliminan los usuarios y ofertas cold start. El muestreo balanceado por
  oferta busca reducir el sesgo hacia ofertas populares, y los autores reportan una mejora
  relativa de más de 10% en generalización. El conjunto resultante tiene más de 20M de
  tripletas.
- **Pérdida.** Log-loss por oferta sobre las muestras positivas y negativas (ecuación 2 del
  artículo).
- **Conjunto de validación.** Todos los positivos de cada oferta objetivo más negativos
  muestreados entre los usuarios objetivo. La métrica es AUC, que según los autores se
  correlaciona con el leaderboard.
- **Corte temporal de las features.** Las features de interacción no se cortan en el tiempo: se
  calculan con todos los datos de entrenamiento, incluidas interacciones posteriores al par
  (u, v). Los autores lo justifican por la escasez de datos y por el periodo corto de cuatro
  meses.

**Generación de candidatos e inferencia.**
- **Filtros descartados.** Probaron filtros por oferta (misma industria, disciplina) y por
  ubicación, pero los descartaron porque perdían demasiados relevantes.
- **Fase offline.** Se puntúan todos los pares (74.840 × 46.559 ≈ 3.500M) y se toma el top-100
  de usuarios por oferta.
- **Fase online.**
  1. Se calcula el top-100 de ofertas por usuario.
  2. Se poda cada lista con un umbral de probabilidad.
  3. Se ordena la lista global de pares por probabilidad.
  4. Se asignan pares de forma voraz, respetando 1 oferta por usuario y 250 usuarios por oferta.

  El mismo modelo se re-entrena sobre los datos de la fase online.
- **Cómputo.** Las features de contenido se precalculan y el resto se extrae al vuelo, en un
  servidor de 20 núcleos Xeon. La fase offline tarda menos de 12 horas y la online entre 0,5 y
  1,5 horas por día. Los post-procesos probados (priorizar usuarios y ofertas pagadas, diversidad)
  dieron ganancias demasiado pequeñas.

**Resultados reportados.**
- **Ablación offline** (AUC de validación, puntaje en el leaderboard), por categorías de
  features:

  | Categorías | AUC | Leaderboard |
  |---|---|---|
  | 1-2 | 0,8873 | 17.708 |
  | 1-2-3 | 0,8951 | 21.605 |
  | 1-2-3-4 | 0,9497 | 70.072 |
  | 1-2-3-4-5 | 0,9522 | 71.995 |

  La mezcla de dos GBM llega a 75.782.
- **Importancia de features.** La categoría de interacción usuario-oferta pesa casi tres veces
  más que la siguiente (contenido de la oferta). Entre las features individuales más importantes
  están la distancia y la intersección de tags con las ofertas clickeadas.
- **Fase online.** Ganó cuatro de las cinco semanas.

**Lo que el artículo no especifica:**
- la lista exacta de atributos de perfil;
- las semillas;
- qué ocurre cuando una oferta tiene menos de 40 positivos;
- los parámetros exactos de cada uno de los dos GBM mezclados.

No se encontró un repositorio público de esta solución (la búsqueda en GitHub no devolvió
ninguno).

**`pacuk_recsys_2016`**: Pacuk, Sankowski, Węgrzycki, Witkowski y Wygocki (RecSys Challenge
2016).
Solución que quedó segunda en el RecSys Challenge 2016, también con datos de XING: predecir las
30 ofertas con que cada usuario interactuará en la semana siguiente. Es un algoritmo en dos
fases. Primero selecciona candidatos por usuario: sus interacciones e impresiones recientes,
ofertas de usuarios similares por Jaccard e ítems populares, con 60 por categoría, unos 300 por
usuario y 37% de cobertura de los positivos de entrenamiento. Luego los ordena con GBDT
(XGBoost) optimizando log-loss. El conjunto de entrenamiento se arma dejando fuera la última
semana disponible como verdad de referencia.
*Lectura: texto completo, lectura selectiva (datos, selección de candidatos y entrenamiento).*

**`chen_xgboost_2016`**: Chen y Guestrin (KDD 2016).
Describe XGBoost, un sistema escalable de *tree boosting*. Incluye un algoritmo que aprovecha la
dispersión de los datos, un *weighted quantile sketch* para aprendizaje aproximado de árboles, y
optimizaciones de acceso a caché, compresión y particionado que le permiten escalar a miles de
millones de ejemplos.
*Lectura: solo abstract.*

---

## B. Temas de contexto

### B1. Recomendación de empleo reciente (2023–2026)

**`mashayekhi_challenge-based_2024`**: Mashayekhi, Li, Kang, Lijffijt y De Bie (ACM Computing
Surveys, 2024).
Revisión de los recomendadores de reclutamiento electrónico (ofertas para candidatos y
candidatos para reclutadores), organizada por desafíos en vez de por familias de algoritmos.
Identifica los desafíos principales del dominio, resume cómo los trató la literatura y propone
líneas de investigación futuras.
*Lectura: solo abstract.*

**`du_enhancing_2024`**: Du, Luo, Yan, Wang, Liu, Zhu, Song y Zhang (AAAI 2024).
Propone LGIR, que usa un LLM para completar currículums de baja calidad antes de recomendar
ofertas. Para reducir las invenciones del LLM, le entrega propiedades explícitas extraídas del
currículum y características implícitas inferidas del comportamiento del usuario. Para usuarios
con poca interacción usa una red generativa adversaria que alinea las representaciones de
currículums pobres con las de currículums de calidad. Se evalúa en tres conjuntos reales de
reclutamiento, con autores afiliados a Boss Zhipin.
*Lectura: solo abstract (más el encabezado del texto completo).*

**`zheng_exploiting_2026`**: Zheng, Qiu, Zhu, Hu, Wu, Song, Zhu y Xiong (Frontiers of Computer
Science, 2026).
Recomendación generativa de empleo: un LLM ajustado con fine-tuning supervisado genera una
descripción de oferta adecuada al currículum de un candidato. Luego se refina con aprendizaje por
refuerzo (PPO), usando como recompensa un modelo que estima el grado de ajuste entre currículum y
oferta, para alinear el generador con las preferencias de los reclutadores. Es la versión de
revista de la preprint GIRL (arXiv:2307.02157).
*Lectura: solo abstract, el de la preprint de arXiv. La editorial no expone el abstract de la
versión de revista.*

**`yu_confit_2024`**: Yu, Zhang y Yu (RecSys 2024).
Aborda la dispersión de las interacciones en emparejamiento currículum-oferta. Formula los datos
como un grafo bipartito disperso y genera datos aumentados parafraseando secciones de currículums
y ofertas. Después ajusta codificadores preentrenados con aprendizaje contrastivo, lo que aumenta
los pares de entrenamiento por batch. Se evalúa en dos conjuntos reales y se compara con BM25 y
con embeddings de OpenAI (text-ada-002), con nDCG@10 para ordenar ofertas y currículums.
*Lectura: solo abstract.*

**`shen_learning_2024`**: Shen et al. (preprint arXiv, 2024).
Describe la aplicación de *learning-to-retrieve* en la búsqueda y recomendación de empleo de
LinkedIn. Para ofertas promocionadas construye un grafo de calificación a partir de datos de
contrataciones confirmadas y recupera mediante enlaces aprendidos. Para ofertas orgánicas entrena
embeddings para recuperación personalizada con reglas derivadas del feedback de los miembros.
Incluye una implementación en GPU que soporta KNN y coincidencia de términos.
*Lectura: solo abstract. Solo se verificó la versión de arXiv; no se encontró en Crossref una
versión revisada por pares.*

### B2. Cold-start de usuarios e ítems

**`volkovs_dropoutnet_2017`**: Volkovs, Yu y Poutanen (NeurIPS 2017).
Propone DropoutNet, un modelo latente neuronal para cold start. En vez de agregar términos de
contenido a la función objetivo, entrena la red aplicando dropout a la entrada de preferencias,
de modo que aprenda a funcionar cuando esa entrada falta y deba apoyarse en el contenido. Puede
aplicarse sobre cualquier modelo latente existente. Se evalúa en CiteULike y en el conjunto del
RecSys Challenge 2017, en escenarios warm y cold.
*Lectura: texto completo, lectura selectiva (introducción y datos).*

**`kula_metadata_2015`**: Kula (CBRecSys 2015, CEUR).
Presenta LightFM, una factorización matricial híbrida donde usuarios e ítems se representan como
combinaciones lineales de los factores latentes de sus features de contenido. Así puede puntuar
usuarios e ítems nuevos a partir de sus metadatos. Se evalúa en MovieLens (denso) y
CrossValidated (disperso), y compara con modelos colaborativos y de contenido en escenarios cold
start y warm.
*Lectura: texto completo, lectura selectiva (abstract, introducción y datos).*

**`lee_melu_2019`**: Lee, Im, Jang, Cho y Chung (KDD 2019).
Propone MeLU, un estimador de preferencias de usuario con meta-aprendizaje que se adapta a un
usuario nuevo con pocos ítems consumidos. Además propone una estrategia para elegir qué ítems
mostrar al inicio (*evidence candidates*) para identificar mejor las preferencias. Se valida en
dos conjuntos de referencia con error absoluto medio, y con un estudio de usuarios para la
selección de evidencia.
*Lectura: solo abstract.*

**`cai_user_2023`**: Cai, Qian, Fang, Hu y Xu (TOIS, 2023).
Aborda el cold start de usuarios cuando sus atributos son dispersos. Convierte usuarios nuevos,
ítems y su información multimodal en un grafo heterogéneo, y recolecta vecinos de los usuarios
nuevos mediante caminatas aleatorias. Luego agrega esa información con atención jerárquica
intra- e inter-tipo en una red neuronal de grafos inductiva (IHGNN). El paper de JTH cita este
trabajo.
*Lectura: solo abstract.*

### B3. Fugas de información en la evaluación offline

**`ji_critical_2023`**: Ji, Sun, Zhang y Li (TOIS, 2023).
Analiza la fuga de datos en la evaluación offline de recomendadores cuando la partición no sigue
una línea de tiempo global. Por ejemplo, con *leave-last-one-out* el modelo aprende de
interacciones posteriores al instante de prueba. Con BPR, NeuMF, SASRec y LightGCN sobre
MovieLens-25M, Yelp, Amazon-music y Amazon-electronic, muestra que los modelos recomiendan ítems
que aún no existían en el momento de prueba, y que el orden relativo de los modelos cambia según
cuánta información futura se filtre. Propone un esquema de evaluación por línea de tiempo.
*Lectura: texto completo, lectura selectiva (introducción, motivación y definición de
particiones).*

**`sun_take_2023`**: Sun (SIGIR 2023, perspectives paper).
Reexamina cómo se calculan las métricas de evaluación en recomendación, en particular las
particiones entrenamiento/prueba más comunes (aleatoria, *leave-one-out*), y por qué la línea
base de popularidad queda mal definida bajo ellas. Discute dos consecuencias de ignorar la línea
de tiempo global: la fuga de datos y la simplificación excesiva del modelado de preferencias.
Propone formas de evaluar más cercanas al uso real.
*Lectura: solo abstract.*

**`meng_exploring_2020`**: Meng, McCreadie, Macdonald y Ounis (RecSys 2020, short paper).
Muestra que no hay una estrategia estándar de partición de datos en la evaluación de
recomendadores. Compara tres estrategias comunes sobre siete modelos y dos conjuntos de datos, y
encuentra que la partición elegida puede alterar el orden de los modelos, lo que hace que muchos
resultados publicados no sean comparables entre sí.
*Lectura: solo abstract.*

**`kaufman_leakage_2012`**: Kaufman, Rosset, Perlich y Stitelman (TKDD, 2012).
Define formalmente la fuga (*leakage*) en minería de datos: la entrada, en el modelo, de
información sobre el objetivo que no estaría legítimamente disponible al predecir. Usa ejemplos
de competencias públicas (INFORMS 2010, IJCNN 2011) y de proyectos industriales. A partir de
definir explícitamente los objetivos de modelado, deriva una metodología para detectar y evitar
fugas: un manejo específico de los datos seguido de una separación entre aprendizaje y
predicción (*learn-predict separation*). También presenta formas de detectar fugas cuando no se
controla cómo se recolectaron los datos.
*Lectura: solo abstract.*

**`hidasi_widespread_2023`**: Hidasi y Czapp (RecSys 2023).
Discute cuatro fallas frecuentes en la evaluación offline de recomendadores y las demuestra con
recomendadores secuenciales (GRU4Rec y vecinos por sesión) en conjuntos de e-commerce:
- desajuste entre el conjunto de datos y la tarea;
- conclusiones generales sobre datos muy preprocesados;
- fuga de información a través del tiempo, con particiones aleatorias o *leave-one-out* que
  solapan entrenamiento y prueba;
- muestreo de ítems negativos en la evaluación.

*Lectura: texto completo, lectura selectiva (introducción y sección de fuga temporal).*

---

## C. Referencias puntuales

**`sill_feature-weighted_2009`**: Sill, Takács, Mackey y Lin (preprint arXiv, 2009).
Propone el *Feature-Weighted Linear Stacking* (FWLS). Los pesos con que se mezclan las
predicciones de varios modelos no son constantes, sino funciones lineales de meta-features del
ejemplo, como el número de calificaciones del usuario o del ítem. Así, la mezcla
b(x) = Σ_i Σ_j v_ij f_j(x) g_i(x) se ajusta con regresión lineal regularizada (ridge) sobre los
productos modelo × meta-feature, e incluye una meta-feature constante. Fue parte de la solución
del equipo que quedó segundo en el Netflix Prize, y se evalúa en ese conjunto de datos frente al
stacking lineal estándar.
*Lectura: texto completo, lectura selectiva (introducción, formulación del algoritmo y
entrenamiento).*

**`rendle_bpr_2009`**: Rendle, Freudenthaler, Gantner y Schmidt-Thieme (UAI 2009).
Propone BPR-Opt, un criterio de optimización para rankings personalizados con feedback implícito,
derivado como estimador máximo a posteriori de un análisis bayesiano sobre pares (ítem positivo,
ítem no observado). También propone un algoritmo de aprendizaje genérico: descenso de gradiente
estocástico con muestreo de pares con reemplazo (bootstrap). Lo aplica a factorización matricial
y a kNN adaptativo.
*Lectura: solo abstract.*

**`bruch_analysis_2023`**: Bruch, Gai e Ingber (TOIS, 2023).
Estudia funciones de fusión para recuperación híbrida, combinando scores léxicos y semánticos.
Compara la combinación convexa (CC) con Reciprocal Rank Fusion (RRF) mediante análisis teórico y
experimentos en MS MARCO y ocho conjuntos de BEIR. Encuentra que:
- RRF es sensible a sus parámetros;
- el aprendizaje de la CC es casi indiferente a la normalización (min-max, z-score u otra
  transformación lineal), aunque normalizar es necesario;
- la CC supera a RRF dentro y fuera de dominio;
- ajustar su único parámetro requiere pocos ejemplos etiquetados.

*Lectura: texto completo, lectura selectiva (introducción, planteamiento y análisis de la
combinación convexa).*

**`kunsch_jackknife_1989`**: Künsch (Annals of Statistics, 1989).
Extiende el jackknife y el bootstrap para estimar errores estándar cuando las observaciones
forman una secuencia estacionaria general, sin reducirlas a valores i.i.d. Las réplicas bootstrap
se construyen eligiendo al azar, con reemplazo, bloques de l observaciones consecutivas (*block
bootstrap*). Se obtiene consistencia si l → ∞ y l/n → 0. Se ilustra con las manchas solares y
con datos simulados.
*Lectura: solo abstract.*

**`smucker_comparison_2007`**: Smucker, Allan y Carterette (CIKM 2007). Referencia estándar de
significancia estadística en IR.
Compara cinco pruebas de significancia para diferencias de MAP entre pares de sistemas: t
pareada, Wilcoxon, signo, bootstrap y aleatorización de Fisher. Usa las corridas ad hoc
enviadas a TREC 3 y 5–8. Encuentra poca diferencia práctica entre aleatorización, bootstrap y
t, mientras que Wilcoxon y signo detectan peor la significancia y pueden dar falsos positivos.
*Lectura: solo abstract.*

---

## Referencias no verificadas o no incluidas

### No verificadas (fuera del `.bib`)

- **Paginación original de BPR en UAI 2009.** Suele citarse como pp. 452–461, pero no se pudo
  confirmar en una fuente primaria. La reedición de PMLR (vol. R7) da pp. 460–469. Por eso la
  entrada `rendle_bpr_2009` no lleva páginas.
- **Versión revisada por pares de Shen et al. 2024 ("Learning to Retrieve for Job Matching").**
  No se encontró en Crossref, así que se cita como preprint de arXiv. El mismo grupo tiene otro
  artículo en CIKM 2024, "Learning Links for Adaptable and Explainable Retrieval" (DOI
  10.1145/3627673.3679953), pero es otro trabajo.
- **Fox y Shaw, "Combination of Multiple Searches"** (CombSUM/CombMNZ). Crossref devuelve varios
  registros del NIST con el mismo título (TREC-2, SP 500-215, en dos tracks, 1993; TREC-3, SP
  500-225, 1994), sin páginas, y no fue posible fijar cuál es la versión canónica. Queda fuera
  hasta elegir la versión.
- **Código de Volkovs et al. 2017.** No se encontró un repositorio público. La URL
  `github.com/layer6ai-labs/RecSys2017` responde 404. El repositorio de DropoutNet sí existe,
  pero es de otro trabajo.

### Verificadas en Crossref o arXiv pero no incluidas

Quedaron fuera por el límite de 40 o porque solo era accesible su metadato. Se pueden agregar
después.

- Pazzani y Billsus (2007), "Content-Based Recommendation Systems", *The Adaptive Web*, LNCS
  4321, pp. 325–341, DOI 10.1007/978-3-540-72079-9_10. El abstract no está accesible.
- Kenthapadi, Le y Venkataraman (RecSys 2017), "Personalized Job Recommendation System at
  LinkedIn: Practical Challenges and Lessons Learned", DOI 10.1145/3109859.3109921.
- Lacic et al. (UMUAI, 2020), "Using Autoencoders for Session-Based Job Recommendations", DOI
  10.1007/s11257-020-09269-1. Usa los datos de XING (RecSys 2017) y CareerBuilder.
- Sun et al. (CIKM 2019), "BERT4Rec", DOI 10.1145/3357384.3357895.
- Gantner et al. (ICDM 2010), "Learning Attribute-to-Feature Mappings for Cold-Start
  Recommendations", DOI 10.1109/ICDM.2010.129.
- Sakai (SIGIR 2006), "Evaluating Evaluation Metrics Based on the Bootstrap", DOI
  10.1145/1148170.1148261.
- Sedhain et al. (WWW 2015 Companion), "AutoRec", DOI 10.1145/2740908.2742726.
- Frej, Knezevic y Käser (2024), "Graph Reasoning for Explainable Cold Start Recommendation",
  arXiv:2406.07420. Lo cita el paper de JTH.
