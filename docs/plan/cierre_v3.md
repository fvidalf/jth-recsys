# Plan de aplicación: cierre del notebook v3 (sesión del 2026-11-30)

Complementa a [`resultados.md`](resultados.md), que es el registro de qué se planeó y qué se
hizo. Este archivo es la lista de trabajo de la sesión que lleva el v3 desde el punto de control
de Rodrigo (congelamiento y test del 2026-11-28, commit `773077b`) hasta su versión final.

Rama: `resultados-v3-final`, desde `origin/Entrega-Final-renco`.

## Decisiones tomadas

- El v3 de Rodrigo es un punto de control, no un registro cerrado. Lo que esté mal se corrige y
  el notebook se corre completo desde 0, con un congelamiento nuevo y una sola corrida de test
  al final. El paper declara que test se evaluó en un punto de control intermedio y que los
  cambios posteriores responden al protocolo y al plan, no a esos números.
- Ensambles: dos papeles separados.
  - Escalera anidada, para medir el aporte de cada componente:
    `escalón_k = (1 − β_k)·escalón_{k−1} + β_k·componente_k`, con β elegido en P1 en una grilla
    de 0 a 1 con paso 0.05. Orden: LR + SF → + CF → + TF-IDF → + Etapa 2. Va completa a test.
  - Sistema final, con la mejor oportunidad: A (mezcla ponderada con todos los pesos libres en
    el símplex de paso 0.05, que contiene a la grilla de 0.25), B (un vector de pesos por tramo
    de historial 0, 1 y 2+, elegido por tramo sobre la grilla de A) y C (FWLS con pérdida por
    pares, entradas LR, CF, TF-IDF, Etapa 2 y −días sin actividad). Cada familia elige en P1; la
    mejor en P2 es el sistema final. Su MRR en P2 queda algo optimista por esa selección.
  - A, B y la escalera usan el filtro compartido después de combinar. C aprende su propia
    penalización por actividad y no comparte el filtro.
  - RRF limpio queda con LR + CF, como referencia de otra forma de combinar.
  - La grilla y el mecanismo de cada familia se declaran en el notebook y en el paper.

- GRU (§5 de `resultados.md`; revisado con la sesión driver-jth):
  - Entrenamiento en la dirección de la tarea (c2j): para cada proceso (c, j, t), el estado de
    j antes de t debe puntuar más alto con c que los estados de todas las demás ofertas creadas
    hasta t y con historial antes de t. Sin muestreo de negativos. Se recorre el flujo de
    eventos día a día, con retropropagación truncada cada 30 días. Se declara como adaptación
    de GRU4Rec.
  - Pérdida: entropía cruzada sobre ese conjunto completo (cambia §5.2, que decía BPR/TOP1
    con negativos del batch).
  - Un paso por (oferta, día), con el promedio de los vectores de los candidatos de ese día.
    Los procesos del día t se puntúan con el estado anterior y el paso se aplica después.
    Limitación declarada: se pierden la cantidad de candidatos del día y el tiempo entre pasos.
  - En evaluación, los pesos quedan fijos y los estados se actualizan con exactamente los
    mismos eventos que ve el perfil. GRU frente a perfil cambia solo el agregador. El perfil
    usa 30 días y el GRU toda la historia, y se dice explícitamente.
  - En P1 se ajustan solo el tamaño del estado (64 o 128) y las épocas, con parada temprana por
    MRR en P1 (máximo 20). Fijos: Adam con tasa 0.001 y SVD a 64 dimensiones. La SVD y el
    TF-IDF se ajustan con el train de cada etapa. En el congelamiento se re-elige con toda la
    validación. Para test se reentrena con el train oficial y esas épocas, que ahí dan más
    pasos (se declara).
  - Score: sigmoide del puntaje, 0 para ofertas sin historial. Al implementar: el puntaje
    (producto punto o coseno por una temperatura aprendida) se elige en P1, porque con producto
    punto la norma del estado actúa como popularidad (MRR 0,13 a 0,20 en P1 con filtro); las
    entradas se normalizan en L2 después de la SVD, como el perfil.
  - CPU con semilla fija, algoritmos deterministas y número de hilos fijo. PyTorch se instala
    con `uv add torch` (ruedas con CUDA; no estaba en el ambiente del proyecto).
  - Semillas: 5 en P2 si el entrenamiento no es muy lento (si no, 3), para ver si la
    diferencia con el perfil supera la variación entre semillas. Selección y congelamiento con
    la semilla 42.
  - Se reporta con las mismas divisiones que el perfil: candidatos con historial y nuevos, y
    cantidad de historial de la oferta.
  - Regla escrita antes de mirar P2: entra a la escalera el componente de la Etapa 2 con mayor
    MRR en P2 con el filtro compartido. Si la diferencia cae dentro del intervalo, entra el
    perfil, por ser más simple.

- Boosting (§7 de `resultados.md`): queda fuera del plan y se declara en el paper como trabajo
  futuro. Respondería si un solo modelo no lineal sobre atributos crudos (contenido,
  coincidencias, historial del candidato, actividad) iguala o supera al diseño por piezas, y
  sería la versión mejorada de la LR oficial. No es necesario para las preguntas centrales, y
  su costo (lista de atributos, cálculo sin información futura, datos de entrenamiento) pone en
  riesgo cerrar el resto hoy. No se agrega XGBoost.

- Descomposición del CF limpio (§11 de `resultados.md`): entra, como escalera de un cambio por
  escalón. 0: CF oficial tal como lo corre su código. 1: reimplementación con el catálogo
  oficial, sobrescritura en orden fijo y empates fijos (mide empates y orden, y valida la
  reimplementación). 2: sumar en vez de sobrescribir, catálogo oficial. 3: catálogo limpio (=
  CF limpio). Sin parámetros: va a test en la corrida final. Destino: notebook y anexo del
  paper, no el póster.

## Decisiones pendientes (todas cerradas)

4. (Hecho) Commit local del merge de main.
5. (Hecho) Commit local del congelamiento nuevo antes de test.

## Trabajo, en orden

- [x] 1. Merge de main y sacar `.plan.txt`.
- [x] 2. Documentos: decisiones en `resultados.md`; `paper.md` ítem 3 y `poster.md` §6.5
      (−0.040 → +0.005, provisional hasta la corrida final).
- [x] 3. Mecánica de ensambles en `src/jth/` con pruebas sintéticas.
- [x] 4. Verificar que LR + SF → mezcla no cambie también la normalización de LR. Con la tasa
      compartida los rangos son idénticos en el 100 % de las consultas de validación; el
      notebook lo asegura con una aserción.
- [x] 5. GRU: módulo, `uv add torch`, pruebas, sección del notebook.
- [x] 6. Descomposición del CF (§11).
- [x] 7. Notebook: §5 rehecha, §7 congelamiento, §8 y §9 salidas.
- [x] 8. Corrida completa desde 0 hasta el congelamiento.
- [x] 9. Commit del congelamiento y corrida de test, una vez.
- [x] 10. Cierre: `pytest` verde; Estado de `resultados.md`, `general.md` §2 y AGENTS.md;
      resumen para la verificación antes del PR.

## Siguiente paso: para el paper final, no para el póster (hecho el 2026-12-06)

La verificación de la sesión driver-jth (2026-11-30) encontró problemas que no alcanzan a
corregirse antes del póster. El estado de este archivo queda como punto de control para el
póster: congelamiento `results/v3_frozen.json` y su evaluación de test. Para el paper:

1. GRU: la sigmoide comprime el puntaje frente al filtro (temperaturas cercanas a 12) y la tasa
   del filtro fijo queda en 10⁻⁴, el borde inferior de la grilla; el filtro aprendido también
   queda en el borde (λ = 1/256). Corrección: usar el logit crudo, con un valor menor que todos
   para las ofertas sin historial (el respaldo que ya preveía §5.2 de `resultados.md`).
   Chequeo en validación con los modelos del caché, sin reentrenar: la tasa elegida pasa a ser
   interior (0,011 a 0,017) y el GRU coseno/128 sube de 0,458 a 0,484 en P2, todavía bajo el
   perfil (0,524), así que se espera que la regla siga eligiendo el perfil y que la escalera y
   el sistema final no cambien.
2. Escalera del perfil: usar la misma configuración (la del ensamble, ventana de 30 días) en
   sus tres escalones. Hoy "Profile" usa 14 días y "Profile + fixed soft" 30, y el primer
   escalón mezcla ventana y filtro.
3. Una prueba sintética del entrenamiento del GRU: los procesos del día t se puntúan con el
   estado anterior y el índice del objetivo dentro del conjunto es el correcto.
4. Volver a correr el notebook completo desde 0, congelar de nuevo y evaluar test una vez. El
   paper declara que el GRU y la escalera del perfil se corrigieron después de una evaluación
   de test anterior, por razones de validación (filtro en el borde de la grilla, escalón con dos
   cambios), junto con la del punto de control del 2026-11-28.
5. Menores: el GRU coseno/64 y los de producto punto eligen la última época (20) en su grupo;
   mencionarlo. Para el póster, la sesión del póster decide si pide figuras del resultado
   principal y de las escaleras (irían en §9).

Correcciones de texto ya hechas en el notebook sin volver a correrlo: referencias a §3.4,
cantidad de configuraciones del perfil, dato de candidatos nuevos dentro de §4, y avisos de que
las cifras del GRU y el primer escalón de la escalera del perfil son provisionales.

Hecho el 2026-12-06 en la rama `resultados-v3-cierre` (congelamiento en `d60d7a8`): los puntos
1 a 4, más nDCG@10 por grupo y las salidas para el paper. Cifras y detalle en
[`resultados.md`](resultados.md), § Estado.
