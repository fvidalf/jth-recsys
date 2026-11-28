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
   un error de presentación que rompía la lógica de las preguntas. LR + SA frente a LR + SF
   (−0,040 [−0,050; −0,030]) se presenta como un resultado negativo claro.
4. De dónde sale la ganancia del ensamble. No es una debilidad. En candidatos nuevos el
   ensamble es LR + SF por construcción, porque el score de CF es constante. En candidatos con
   historial, CF agrega señal que LR no capta (0,287 → 0,366).
5. TF-IDF sin `job_category` ni `expertise_area` en test, con la advertencia de que ese
   escalón mide cuánto aportan los campos, no si son contenido o recencia. Se recupera la
   advertencia sobre `job_category` como posible señal de recencia, que se recortó del cuerpo
   del informe intermedio.
6. CF limpio. El 0,119 del paper sale del código oficial, que nuestra réplica deja en 0,114.
   El CF limpio corrige dos cosas que empujan en sentidos opuestos: el catálogo completo baja
   el MRR y sumar las similitudes lo sube. El efecto neto es +0,005, y la coincidencia con el
   paper es casual. Detalle en [`resultados.md`](resultados.md), §11.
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
11. Toda corrida nueva de test se declara como segunda corrida, separada de los resultados
    congelados de la Etapa 1.

12. La versión secuencial adapta GRU4Rec, que usa ids de ítem, a candidatos mayormente nuevos:
    entrada y salida por contenido, con la pérdida de ranking original. Se dice explícitamente.
    p-RNN (Hidasi et al. 2016) usa contenido solo en la entrada; Recformer (Li et al. 2023) es
    el antecedente de puntuar ítems nuevos por contenido. Los semantic IDs (TIGER, Rajput et
    al. 2023) se mencionan como alternativa descartada o trabajo futuro. Ver
    [`resultados.md`](resultados.md), §5.

## Por definir

Plantilla concreta, estructura, reparto del trabajo y orden de redacción.
