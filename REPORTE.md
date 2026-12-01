# Reporte técnico — TPI Comprensión visual de escenas (Grupo 11)

**Cátedra Inteligencia Artificial — UTN FRC · Primavera 2026**

**Grupo 11**

**Notebook de Kaggle:** `TPI_IA_2026P_11`

**Fecha de entrega:** 1 de noviembre de 2026

## Resumen

El sistema final obtiene un F1 de cajas de **0,730** en desarrollo y un PipelineScore de **0,7503** en la competencia. La línea base, con YOLO-World solo, obtenía 0,493 de F1 y 0,5420 de puntaje.

La pipeline recibe una imagen y, sin consultar anotaciones, detecta los objetos con tres detectores open-vocabulary (YOLO-World, OWLv2 y SAM3) combinados con Weighted Boxes Fusion. Después los segmenta con SAM2, construye un SceneJSON con propiedades y relaciones espaciales, y responde preguntas consultando solo ese JSON, en un modo determinista y en un modo con LLM (Qwen2.5-7B). Cada ejecución deja una traza que permite reconstruir cómo se obtuvo cada resultado.

| Etapa | Métrica | Resultado |
| --- | --- | --- |
| Detección | F1 de cajas (IoU ≥ 0,5, política LVIS) | 0,730 |
| Segmentación | F1 de máscaras | 0,692 |
| SceneJSON | Escenas válidas y consistentes | 120 de 120 |
| Preguntas, modo determinista | Exactitud en preguntas cerradas | 80 % |
| Preguntas, modo con LLM | Exactitud en preguntas cerradas | 75 % |
| Competencia | PipelineScore | 0,7503 (primer envío: 0,5420) |

La conclusión que atraviesa todo el trabajo es que la calidad del sistema la determina la percepción. Los cambios de detector, sin tocar ninguna otra etapa, subieron el F1 de máscaras de 0,473 a 0,692 y la exactitud de las preguntas de 57,5 % a 80 %.

## Dataset y análisis exploratorio

El principal desafío del dataset es el tamaño de los objetos: el 54 % de las instancias de desarrollo mide menos de 32 × 32 píxeles. El conjunto de desarrollo tiene 1.790 objetos anotados en 120 imágenes de hasta 640 píxeles de lado, con un vocabulario de 120 categorías. El test tiene 60 imágenes, y el benchmark de preguntas, 60 consignas sobre 20 imágenes de desarrollo.

Cada hallazgo del EDA se tradujo en una decisión del pipeline:

| Hallazgo | Decisión |
| --- | --- |
| 54 % de objetos pequeños | Análisis de recall por tamaño; experimentos dirigidos a objetos chicos |
| Vocabulario balanceado: las 10 categorías más frecuentes reúnen el 20 % de las instancias | Vocabulario completo de 120 clases y análisis de recall por categoría |
| Escenas de hasta 66 instancias; solo 19 de 3.836 pares de la misma clase con IoU > 0,5 | NMS por clase con umbral 0,7 y hasta 300 detecciones por imagen |
| 9 % de cajas muy finas (cuchillos, postes, esquíes) | Análisis específico de objetos alargados en la segmentación |
| 94 % de los pares imagen-categoría no verificados (política LVIS) | La precisión se reporta siempre junto con su cobertura |
| Desarrollo y test con distribuciones de tamaño y orientación similares | Los parámetros ajustados en desarrollo se aplican en test |

La política LVIS condiciona toda la evaluación. Una predicción sin pareja solo cuenta como falso positivo si su categoría está verificada en la imagen; en caso contrario se ignora. Por eso reportamos la cobertura, es decir, la fracción de predicciones que efectivamente se pueden evaluar.

## Arquitectura de la pipeline

La pipeline procesa cada imagen en tres etapas visuales (detección, segmentación y construcción del SceneJSON), y después responde las preguntas consultando solo el SceneJSON. Nunca consulta las anotaciones: se usan únicamente para evaluar.

```
Imagen (dev o test, sin anotaciones)
  → Detección: YOLO-World, OWLv2 y SAM3, fusión con WBF
  → Segmentación: SAM2 con la caja como prompt, máscara en RLE
  → SceneJSON: propiedades y relaciones espaciales, validado contra el schema

Pregunta (texto y campos estructurados)
  → Modo determinista (type, class_en y patrones en el texto)
    o modo con LLM (Qwen2.5-7B, recibe solo el texto)
  → Consulta intermedia validada (operación, clases, predicado y salida)
  → Motor determinista: ejecuta la consulta sobre el SceneJSON
  → Respuesta (answer, evidence y confidence)

Todo queda registrado en la traza de la corrida (traza.jsonl y run_config.json).
```

Cada etapa es una función que recibe la salida de la anterior, y la misma función de pipeline procesa las imágenes de desarrollo y de test. El modo con LLM no reemplaza al motor: solo traduce el texto de la pregunta a la consulta intermedia, que se valida y se ejecuta igual que en el modo determinista.

## Detección open-vocabulary

El detector final combina YOLO-World, OWLv2 y SAM3 con Weighted Boxes Fusion (WBF) y obtiene un F1 de cajas de 0,730 en desarrollo, contra 0,493 de la línea base. SAM3 solo obtiene prácticamente lo mismo (0,729): es el detector que más aporta. Todas las métricas se calculan sobre las anotaciones de desarrollo, con IoU ≥ 0,5 y respetando la política LVIS.

### Línea base y análisis de errores

La línea base usa YOLO-World v2 (`yolov8x-worldv2`) con resolución 640, las 120 categorías como vocabulario y NMS por clase con IoU 0,7. Con umbral de confianza 0,15 su F1 es de 0,493. Su limitación es el recall, que no supera 0,47 ni con el umbral más permisivo.

El análisis de errores encontró dos causas:

- **Tamaño.** El recall cae de 0,642 en objetos grandes a 0,267 en pequeños, y en los pequeños el error típico es que el detector no propone ninguna caja.
- **Confusión entre clases cercanas.** En objetos medianos y grandes, una parte importante de los errores son objetos bien ubicados pero con otra categoría, como `baseball cap` → `hat`, `drawer` → `cabinet` o prendas que se predicen como `person`.

### Experimentos controlados

Cada experimento cambia un solo elemento y se evalúa con la misma función y el mismo conjunto.

| Experimento | Hipótesis | F1 | Efecto principal | Costo | Resultado |
| --- | --- | --- | --- | --- | --- |
| Línea base | — | 0,493 | — | 0,08 s/img | Referencia |
| Resolución 1280 | Más resolución mejora los objetos pequeños | 0,488 | Recall *small* +0,008; recall *large* −0,053 | Más del doble de tiempo | Rechazada |
| Vocabulario revisado (12 nombres) | Nombres más claros reducen las confusiones | 0,503 | Recall de las categorías modificadas de 0,142 a 0,295 | Ninguno | Confirmada |
| OWLv2 | Otro detector propone objetos que YOLO-World no encuentra | 0,643 | Recall de 0,393 a 0,570, con más precisión | 8 veces más tiempo | Confirmada |
| Fusión YOLO-World + OWLv2 (NMS) | Los dos detectores se complementan | 0,661 | Recall 0,641; recall *small* de 0,284 a 0,518 | 0,52 s/img | Confirmada |
| SAM3 | Un modelo entrenado para encontrar todas las instancias de un concepto detecta más objetos | 0,729 | Precisión de 0,682 a 0,845 con el mismo recall | 26 s/img | Confirmada |
| WBF en lugar de NMS | Premiar el acuerdo entre detectores mejora la precisión | **0,730** (tres detectores) | Con dos detectores no mejora (0,659); con tres empata con SAM3 solo | Despreciable | Confirmada solo con tres detectores |

Dos intentos no mejoraron el sistema y los dejamos documentados. La resolución 1280 descartó la hipótesis inicial del EDA. Y, sobre la configuración final, darle más peso a SAM3 en WBF o elegir los umbrales por el F1 máximo en lugar de la regla de tolerancia mejora el F1 menos de 0,01. Es una diferencia de 10 a 15 objetos sobre 1.790, dentro de la variación esperable, así que no se adoptaron para no sobreajustar al conjunto de desarrollo.

Los cambios de detector fueron mucho más efectivos que los ajustes sobre YOLO-World, porque los modelos encuentran objetos distintos. YOLO-World y OWLv2 detectan juntos 571 objetos, y 450 solo OWLv2. Frente a la fusión de esos dos, SAM3 detecta 138 objetos propios (96 de ellos pequeños) y la fusión, 137. Aun así, 505 objetos (28 %) no los detecta ninguno de los tres.

### Cómo funcionan SAM3 y WBF

SAM3 recibe un texto corto y devuelve todas las instancias de ese concepto, cada una con caja, máscara y puntaje. El puntaje combina la probabilidad de que la caja sea una instancia y la de que el concepto esté presente en la imagen. Procesa un concepto por pasada, así que la imagen se codifica una sola vez, los 120 textos una sola vez para todas las imágenes, y las categorías se evalúan en 12 lotes de 10. Usamos solo sus cajas: la segmentación sigue a cargo de SAM2, como pide el enunciado.

WBF agrupa las cajas de distintos detectores que se superponen y son de la misma clase, y las promedia en lugar de quedarse con una. El puntaje final se multiplica por la fracción de detectores que propusieron el objeto, así que una caja que propone un solo detector de tres queda con un tercio de su puntaje. Por eso el umbral final se vuelve a elegir con un barrido.

### Configuración final

| Elemento | Elección | Justificación |
| --- | --- | --- |
| Detectores | YOLO-World v2, OWLv2 (`owlv2-base-patch16-ensemble`) y SAM3 (`facebook/sam3`) | La combinación obtiene el mejor F1, empatada con SAM3 solo |
| Combinación | WBF con pesos iguales, IoU 0,55 y umbral final 0,20 | Con tres detectores premia el acuerdo y mantiene la precisión de SAM3 |
| Vocabulario | 120 categorías con 12 nombres revisados, el mismo para los tres | Duplica el recall de las categorías modificadas |
| Umbrales de cada detector | 0,15 (YOLO-World), 0,20 (OWLv2) y 0,575 (SAM3) | F1 cercano al máximo de cada barrido con menos predicciones dudosas |
| Resolución de YOLO-World | 640 | 1280 no mejora el F1 y duplica el tiempo |
| Supresión de duplicados | NMS por clase dentro de cada detector: IoU 0,7 en YOLO-World y 0,5 en OWLv2 y SAM3 | Pocos pares reales de la misma clase superan esos valores |

Para elegir los umbrales usamos una regla: entre los umbrales con F1 a menos de 0,01 del máximo, se toma el más alto. Para YOLO-World la regla da 0,10, porque el F1 en 0,15 (0,503) queda justo por fuera de la tolerancia; mantuvimos 0,15 porque bajar a 0,10 agrega 649 predicciones, 464 de ellas en categorías no verificadas. Es una excepción documentada.

El detector se eligió por el F1 máximo, un criterio fijado antes de ver los resultados. Como la fusión le gana a SAM3 solo por un objeto, las dos opciones son equivalentes, y elegir SAM3 solo por ser más simple habría sido igual de defendible. La mejora tiene un costo claro: la detección pasó de 0,06 a 26,6 segundos por imagen, casi todo por SAM3.

## Segmentación con SAM2

SAM2 (`sam2.1_b`) sube el F1 de máscaras a 0,692, contra 0,444 si se usa la caja rellena como máscara. Cada caja del detector final se usa como prompt, y SAM2 devuelve la máscara del objeto que contiene. SAM3 también calcula máscaras, pero solo usamos sus cajas: la segmentación queda a cargo de SAM2, como pide el enunciado.

Las máscaras se codifican como RLE no comprimido en orden column-major, con `size` = \[alto, ancho\], como exige `scene_schema.json`. La codificación se verificó de tres formas: ida y vuelta sin pérdida con máscaras de prueba, resultado idéntico al de `pycocotools` y orden de `size` comparado con el ejemplo de la entrega. Los polígonos del ground truth se rasterizan con `pycocotools`, que reproduce exactamente el área anotada.

| Medida | Verdaderos positivos | F1 | Precisión | Recall |
| --- | --- | --- | --- | --- |
| Cajas (detección) | 1.153 | 0,730 | 0,842 | 0,644 |
| Máscaras SAM2 | 1.093 | **0,692** | 0,799 | 0,611 |
| Caja como máscara | — | 0,444 | — | — |

El F1 de máscaras queda acotado por el de cajas, porque SAM2 solo segmenta lo que recibe. De los 1.790 objetos anotados, 697 no tienen una máscara correcta: 637 (91 %) ya se habían perdido en la detección y 60 (9 %) se pierden en la segmentación.

Cuando la caja es correcta, el IoU medio de máscara es 0,803, contra 0,532 con la caja como máscara, y la máscara es correcta en el 93 % de los casos. La calidad baja en objetos pequeños (0,732, contra 0,859 en medianos y 0,868 en grandes), donde un error de uno o dos píxeles en el borde pesa más. Los tres valores mejoraron un poco respecto de la fusión anterior porque las cajas de SAM3 están mejor ajustadas y SAM2 parte de un prompt más preciso.

SAM2 aporta más en objetos de contorno irregular (`cat`, `handbag`, `blanket`, entre +0,43 y +0,50 de IoU) y en objetos finos en diagonal: en `ski pole` el IoU pasa de 0,105 con la caja a 0,639. En objetos casi rectangulares, como `mirror` o `television set`, la caja ya describe bien la forma y la ganancia es casi nula.

A lo largo del trabajo, el F1 de máscaras pasó de 0,473 a 0,614 y a 0,692 sin tocar la segmentación: todo el cambio vino de los detectores.

## Representación estructurada (SceneJSON)

Las 120 escenas de desarrollo son válidas respecto de `scene_schema.json` y no tienen problemas de consistencia interna. La construcción no usa anotaciones, así que se aplica igual a test. Los criterios están definidos en una sola configuración (`PROPS_CONFIG`), registrada en cada corrida.

| Propiedad o relación | Criterio |
| --- | --- |
| Área y área relativa | Píxeles de la máscara y su fracción del área de la imagen |
| Centroide | Centro de masa de la máscara |
| Posición | Celda de una grilla de 3 × 3 que contiene el centroide |
| Tamaño | `small` por debajo del 1 % del área, `large` por encima del 10 %, `medium` en el medio |
| Color dominante | Mediana RGB de los píxeles de la máscara, convertida a HSV y asignada a uno de 11 nombres de color |
| `left_of`, `right_of`, `above`, `below` | Diferencia entre centroides mayor al 2 % del ancho (o del alto) de la imagen; cada relación se guarda con su inversa |
| `overlaps` | Intersección de máscaras de al menos el 1 % de la máscara más chica |

Las escenas tienen en promedio 31 objetos (máximo 126) y unas 2.400 relaciones, y se construyen en 0,07 segundos por imagen. La cantidad de relaciones crece con el cuadrado de los objetos, porque se calculan para cada par y cada relación direccional se guarda junto con su inversa. Una escena superó el límite de 20.000 del schema: se recortó conservando las relaciones entre los objetos de mayor confianza, y el recorte quedó registrado en la traza.

La validación usa `Draft202012Validator`, la versión de JSON Schema que declara el schema. La consistencia se verifica con un chequeo propio: identificadores únicos, relaciones que solo referencian objetos existentes, área relativa coherente con el área, centroides dentro de sus cajas, posición y tamaño coherentes con la geometría, y ausencia de relaciones contradictorias. Lo probamos también con escenas modificadas a propósito, y detectó cada error introducido.

Para medir la exactitud de las propiedades comparamos, en los 1.153 objetos bien detectados, las calculadas con la máscara predicha contra las calculadas con la máscara real. La posición coincide en el 98,2 % de los casos y el tamaño en el 96,7 %; los errores se concentran en los bordes entre clases (por ejemplo, 22 objetos pequeños cerca del umbral del 1 % clasificados como medianos). Cuando un objeto se detecta bien, la segmentación casi no afecta a sus propiedades: la calidad del SceneJSON depende de qué objetos contiene.

## Preguntas y descripción de la escena

El modo determinista acierta el 80 % de las preguntas cerradas y el modo con LLM el 75 %. Los dos usan el mismo motor sobre el mismo SceneJSON, así que la diferencia se debe solo a cómo se interpreta la pregunta.

Ambos siguen la arquitectura del enunciado: pregunta → consulta intermedia validada → ejecución determinista sobre el SceneJSON → verbalización. La consulta tiene la forma `{operation, classes, predicate, output}`. Antes de ejecutarla se valida que la operación esté soportada, que las categorías existan en el vocabulario y que su cantidad corresponda a la operación. Cada respuesta incluye `answer`, `normalized_answer`, `evidence` (los objetos que la sustentan) y `confidence`.

El motor maneja tres casos de forma explícita:

- **Información insuficiente.** Si falta un objeto necesario, responde `unsupported` con una nota, en lugar de adivinar.
- **Ambigüedad.** Si hay varias instancias con respuestas distintas, usa la de mayor confianza, baja la confianza en proporción a las instancias que coinciden y marca la respuesta como ambigua.
- **Ausencia.** Un conteo de 0 o un `no` basado en no haber detectado nada lleva confianza 0,5, porque no detectar un objeto no prueba que no esté.

### Modo determinista

La consulta se arma con los campos estructurados de la pregunta (`type`, `class_en`). El predicado de las relaciones se extrae del texto con un conjunto fijo de patrones. Las 60 respuestas son fieles al SceneJSON: lo verificamos de forma independiente del motor, revisando que cada evidencia exista, sea de la categoría preguntada y sea coherente con la respuesta.

Como el dataset no trae las respuestas esperadas, la exactitud se mide contra una escena de referencia construida con las anotaciones de desarrollo y respondida con el mismo motor. Las anotaciones se usan solo para evaluar, nunca para responder.

| Tipo | Correctas | Exactitud | Fusión YOLO-World + OWLv2 | Línea base |
| --- | --- | --- | --- | --- |
| Existencia | 10 de 10 | 100 % | 90 % | 100 % |
| Posición | 5 de 5 | 100 % | 100 % | 100 % |
| Conteo | 7 de 10 | 70 % | 50 % | 40 % |
| Relación | 7 de 10 | 70 % | 70 % | 10 % |
| Tamaño | 3 de 5 | 60 % | 80 % | 60 % |
| **Total** | **32 de 40** | **80 %** | **75 %** | **57,5 %** |

El motor de preguntas no cambió entre versiones: toda la mejora viene del detector. Sobre las 35 preguntas que el sistema pudo responder, la exactitud es de 32 de 35 (91 %).

Los 8 errores vienen de la percepción, y ahora son todos del mismo tipo: objetos o instancias que faltan en la escena. Hay 5 respuestas `unsupported` por objetos no detectados (`strap`, `awning`, `tablecloth`, `banner` y `elephant`) y 3 conteos por debajo (`doorknob` 0 de 2, `trousers` 2 de 4 y `fork` 2 de 3). Los dos errores por objetos de más que tenía la fusión anterior (`handbag` y `napkin`) desaparecen gracias a la mayor precisión del detector final. El tamaño baja de 4 a 3 correctas porque en `DEV-24-Q2` falta ahora el mantel que la fusión anterior sí detectaba.

### Modo con LLM

Usamos Qwen2.5-7B-Instruct cuantizado a 4 bits, para que entre en la memoria de una GPU T4. Recibe solo el texto de la pregunta y genera la consulta intermedia; no ve la imagen, los campos estructurados ni el SceneJSON. El prompt incluye un glosario español-inglés de las 120 categorías, con aclaraciones para los pares que se confunden (`clock` y `watch`, `trousers` y `jean`, `hat` y `baseball cap`, entre otros). La generación es determinista (sin muestreo). Si la consulta no es válida, se le devuelve el error y se le pide que la corrija una vez; si sigue siendo inválida, la respuesta es `unsupported`. La consulta generada se guarda en `interpreted_query`.

| Medida | Versión anterior (3B, sin glosario) | Versión final (7B, con glosario) |
| --- | --- | --- |
| Interpretación correcta | 47 de 60 (27 de 40 cerradas) | 56 de 60 (36 de 40 cerradas) |
| Exactitud de las preguntas cerradas | 57,5 % | **75 %** (determinista: 80 %) |
| Oraciones de respuesta del LLM aceptadas | — (plantilla) | 34 de 34 |
| Descripciones del LLM aceptadas | 17 de 20 | 20 de 20 |
| Tiempo | unos 10 s por consigna | unos 9 s por consigna |

El modelo más grande y el glosario atacaron la causa principal de los errores, la traducción de los nombres de las categorías, y redujeron la distancia con el modo determinista de 17,5 a 5 puntos. Quedan 4 interpretaciones distintas de la determinista: `trousers` interpretado como `jean`, "reloj" como `watch` en lugar de `clock` (una ambigüedad real del español), `handle` como `banana` (un error aislado del modelo) y una pregunta sobre `spectacles` declarada no soportada.

El LLM también redacta la oración de cada respuesta cerrada a partir del resultado que ya calculó el motor. El prompt incluye seis ejemplos armados por nosotros, con objetos distintos de los del benchmark, y cada oración se verifica antes de aceptarla: tiene que ser completa, nombrar el objeto y comunicar exactamente el resultado (el número en los conteos, "Sí" o "No" al principio en existencia y relaciones, la zona o el tamaño en las demás). Si falla, se usa la plantilla. Las 34 oraciones pasaron la verificación. La verificación controla el contenido, no la calidad del español, y quedan algunos errores de concordancia ("se detectaron ninguna instancia").

Para las descripciones, el LLM recibe una lista de hechos extraída del SceneJSON y redacta un texto en español. La respuesta se verifica antes de aceptarla: los objetos citados deben existir y las categorías nombradas deben estar en la escena. Si falla, se usa una descripción de plantilla. Las 20 pasaron la verificación, pero la revisión manual encontró afirmaciones sin sustento: cantidades incorrectas ("una persona" donde hay 8), información que el SceneJSON no puede contener ("un baño", "un ventanal"), traducciones equivocadas (la servilleta como "fregona") y el color dominante aplicado a una persona ("una persona negra", tomado de la ropa o la sombra). La verificación garantiza que no se nombren objetos ausentes, pero no que la descripción sea fiel.

## Trazabilidad y evaluación integrada

La pipeline integrada procesó las 120 imágenes de desarrollo y las 60 de test sin ningún error, y reproduce exactamente los resultados obtenidos etapa por etapa. Cada corrida tiene un identificador único y guarda tres artefactos: su configuración completa (`run_config.json`), una traza JSONL con un registro por etapa e imagen, y los SceneJSON que produce. Cada registro de la traza tiene el estado, el tiempo, los parámetros, un resumen de la salida y el error si lo hubo.

| Medida | Resultado |
| --- | --- |
| Errores en la ejecución | 0 |
| Reproducibilidad | 120 de 120 escenas y 60 de 60 respuestas idénticas en cada modo, dentro de la corrida y entre dos corridas completas |
| Tiempo por imagen | ≈ 27 s: detección 97,7 % (26,6 s), segmentación 1,6 % (0,44 s), resto de las etapas menos del 1 % |
| Tiempo total | unos 55 minutos para desarrollo y unos 27 para test |
| Tiempo del LLM | unos 9 s por consigna (unos 9 minutos para las 60 del benchmark) |

En el modo con LLM, la coincidencia dentro de una corrida se explica en parte por un caché que evita volver a generar las respuestas. Por eso verificamos también la reproducibilidad entre corridas: ejecutamos la notebook completa dos veces en sesiones distintas y obtuvimos las mismas detecciones, métricas y respuestas, con diferencias solo en los tiempos.

El costo de SAM3 es la principal contraparte de la mejora en la detección: busca cada una de las 120 categorías por separado y, aun procesándolas en lotes de 10, hace 12 pasadas por imagen. El F1 de cajas subió de 0,661 a 0,730, pero el tiempo por imagen pasó de 1,2 a 27 segundos. Para esta entrega la corrida entra cómodamente en el tiempo de Kaggle; para una aplicación en tiempo real no sería viable.

### Origen de los errores

La traza registra, para cada imagen, cuántas detecciones de cada categoría quedaron por encima y por debajo del umbral, y cuántos objetos llegaron al SceneJSON. Con eso seguimos cada respuesta incorrecta hacia atrás y le asignamos la etapa más temprana en la que se perdió la información.

| Origen | Detector final | Fusión YOLO-World + OWLv2 | Línea base |
| --- | --- | --- | --- |
| Detección: el objeto nunca fue propuesto | 0 | 0 | 13 |
| Umbral: el objeto fue propuesto con confianza baja y descartado | 6 | 5 | 2 |
| Umbral: algunas instancias fueron descartadas | 2 | 3 | 2 |
| Objetos de más en la escena | 0 | 2 | 0 |
| Segmentación, SceneJSON o motor de preguntas | 0 | 0 | 0 |
| **Total** | **8** | **10** | **17** |

Cada cambio de detector modificó el perfil de los errores. Con YOLO-World solo, 13 de los 17 errores eran objetos que el detector nunca había propuesto. Con la fusión de YOLO-World y OWLv2, todos los objetos preguntados fueron propuestos por al menos un modelo, pero aparecieron errores por objetos de más. Con el detector final esos desaparecen, y los 8 errores que quedan tienen el mismo origen: el objeto, o algunas de sus instancias, fue propuesto por algún detector con una confianza menor al umbral. Ningún error se origina en la segmentación, en el SceneJSON ni en el motor de preguntas.

Bajar el umbral podría recuperar estas 8 respuestas, pero no lo garantiza. En los conteos depende de cuántas propuestas descartadas sean instancias reales: en `fork` hay 2 instancias sobre el umbral y 12 propuestas por debajo para 3 reales, así que el conteo podría pasarse de largo. Además, bajar el umbral volvería a agregar objetos de más: el barrido de la sección 2.9 muestra que lo que se gana en recall se pierde en precisión.

## Resultados en la competencia

El tercer envío obtuvo un PipelineScore de 0,7503, un 38 % más que el primero (0,5420). Cada envío mejoró al anterior, y en los tres casos la mejora vino sobre todo del detector.

| Envío | Configuración | F1 cajas (dev) | F1 máscaras (dev) | Preguntas, determinista / LLM (dev) | PipelineScore |
| --- | --- | --- | --- | --- | --- |
| 1 | YOLO-World + vocabulario revisado, SAM2, SceneJSON, preguntas deterministas | 0,503 | 0,473 | 57,5 % / — | 0,5420 |
| 2 | Fusión YOLO-World + OWLv2, SAM2, SceneJSON, preguntas con Qwen2.5-3B | 0,661 | 0,614 | 75 % / 57,5 % | 0,6875 |
| 3 | WBF YOLO-World + OWLv2 + SAM3, SAM2, SceneJSON, preguntas con Qwen2.5-7B, glosario y verbalización | 0,730 | 0,692 | 80 % / 75 % | **0,7503** |

El PipelineScore pondera el F1 de cajas (40 %), el F1 de máscaras (35 %), la consistencia (15 %) y las preguntas (10 %), y el componente de preguntas promedia los dos modos. Aplicamos esos pesos a las métricas de desarrollo, suponiendo consistencia perfecta (la que medimos en las 120 escenas) y contando como cero el modo con LLM ausente en el primer envío. Las estimaciones son 0,546, 0,696 y 0,762, y los puntajes reales quedaron entre 0,004 y 0,012 por debajo. Es una estimación aproximada, porque no sabemos exactamente cómo calcula el evaluador cada componente, pero la coincidencia indica que el conjunto de desarrollo es un buen estimador del comportamiento en test.

El primer envío fue rechazado al principio porque las cajas estaban en formato COCO `[x, y, ancho, alto]` y el evaluador espera `[xmin, ymin, xmax, ymax]`. Internamente la pipeline sigue usando COCO, y la conversión se hace solo al armar la entrega, con una verificación de que ninguna caja quede inválida.

## Extensión: SAM3 como detector y fusión con Weighted Boxes Fusion

### Motivación e hipótesis

Con la fusión de YOLO-World y OWLv2 el sistema ya superaba el F1 de promoción (0,661), pero tenía dos problemas visibles en el análisis de errores. La precisión era baja (0,682): la escena tenía objetos de más, y dos respuestas del benchmark fallaban por eso. Y la fusión con NMS comparaba las confianzas de dos modelos que no están calibradas entre sí, así que la caja que sobrevive depende de la escala de puntajes de cada detector y no de cuántos la proponen.

Planteamos dos hipótesis, que evaluamos por separado:

1. **SAM3 mejora la precisión sin perder recall.** SAM3 está entrenado para encontrar todas las instancias de un concepto dado por texto, e incorpora un puntaje de presencia del concepto en la imagen, así que debería proponer menos objetos inexistentes.
2. **WBF combina mejor que NMS.** Al promediar las cajas que coinciden y bajar el puntaje de las que propone un solo detector, WBF debería premiar el acuerdo entre modelos y descartar las predicciones dudosas.

### Evaluación cuantitativa

Todas las variantes se evaluaron con la misma función, el mismo conjunto de desarrollo y el mismo criterio de umbral, cambiando un solo elemento por vez.

| Variante | F1 | Precisión | Recall |
| --- | --- | --- | --- |
| Fusión YOLO-World + OWLv2 con NMS (punto de partida) | 0,661 | 0,682 | 0,641 |
| Fusión YOLO-World + OWLv2 con WBF | 0,659 | — | — |
| SAM3 solo | 0,729 | 0,845 | 0,641 |
| Fusión de los tres con NMS | 0,697 | — | — |
| **Fusión de los tres con WBF (final)** | **0,730** | **0,842** | **0,644** |

La primera hipótesis se confirma: SAM3 solo sube la precisión de 0,682 a 0,845 con el mismo recall, y el F1 de 0,661 a 0,729. La segunda se confirma solo en parte: con dos detectores WBF no mejora a NMS (0,659 contra 0,661), y con tres sí (0,730 contra 0,697), porque con más modelos el acuerdo entre ellos es más informativo.

La mejora se propagó a todas las etapas posteriores sin modificarlas:

| Medida | Antes de la extensión | Con la extensión |
| --- | --- | --- |
| F1 de cajas | 0,661 | 0,730 |
| F1 de máscaras | 0,614 | 0,692 |
| Exactitud de las preguntas (determinista) | 75 % | 80 % |
| Errores en las preguntas | 10 | 8 |
| Errores por objetos de más | 2 | 0 |

En la competencia el puntaje pasó de 0,6875 a 0,7503. Ese envío también incluía las mejoras del modo con LLM, así que separamos los aportes con los pesos del PipelineScore: la detección y las máscaras explican unos 0,055 puntos (0,40 × 0,069 + 0,35 × 0,078) y las preguntas unos 0,011 (0,10 × 0,1125). La estimación total, 0,066, es cercana a la mejora real de 0,063.

### Análisis crítico

**Qué mejora.** La mejora viene casi entera de SAM3: la fusión de los tres detectores le gana a SAM3 solo por un objeto. WBF es lo que permite agregar YOLO-World y OWLv2 sin perder la precisión de SAM3 (con NMS, la combinación de los tres queda en 0,697, por debajo de SAM3 solo). Probamos también darle más peso a SAM3 en WBF y elegir los umbrales por el F1 máximo, y ninguna de las dos variantes mejoró el F1 en más de 0,01, así que no las adoptamos para no sobreajustar al conjunto de desarrollo.

**Qué limitaciones conserva.** El recall casi no cambió (0,641 a 0,644): 505 objetos anotados (28 %) siguen sin ser detectados por ninguno de los tres modelos, sobre todo objetos pequeños, apilados o en estantes. Los 8 errores que quedan en las preguntas son objetos que algún detector propuso con confianza menor al umbral, y bajar el umbral cambia recall por precisión sin ganancia neta.

**Qué costo introduce.** El tiempo de detección pasó de 0,52 a 26,6 segundos por imagen, porque SAM3 busca cada una de las 120 categorías por separado. La pipeline completa pasó de 1,2 a 27 segundos por imagen, y la corrida completa de la notebook tarda unas 2,5 horas. Además, SAM3 es un modelo con acceso restringido que exige un token de Hugging Face y una versión más nueva de `transformers`. Como SAM3 solo obtiene prácticamente el mismo F1, una versión más simple del sistema podría usar solo SAM3 y ahorrarse los otros dos detectores, con un costo similar.

### Extensión complementaria: modo con LLM

En el mismo envío mejoramos el modo con LLM con tres cambios: un modelo más grande (Qwen2.5-7B cuantizado a 4 bits en lugar de Qwen2.5-3B), un glosario español-inglés de las 120 categorías en el prompt y la verbalización de las respuestas por el LLM con verificación. La hipótesis era que la mayoría de los errores venían de traducir los nombres de las categorías (12 de 13 en la versión anterior). La interpretación correcta pasó de 47 a 56 de 60 consignas y la exactitud de las preguntas cerradas de 57,5 % a 75 %, a 5 puntos del modo determinista. El costo es menor: unos 9 segundos por consigna, similar al modelo anterior. Las descripciones siguen sin ser siempre fieles, como se detalla en la sección de preguntas.

## Conclusiones y trabajo futuro

Construimos un sistema que, a partir de una imagen, detecta los objetos con un vocabulario abierto, los segmenta, los organiza en una representación estructurada válida y responde preguntas consultando solo esa representación, con una traza que permite reconstruir cada resultado.

La conclusión que se repite en todas las etapas es que la calidad del sistema la determina la percepción. Una vez que un objeto está bien detectado, la máscara, las propiedades y las respuestas son correctas en la gran mayoría de los casos. Por eso las mejoras más importantes fueron los cambios de detector: OWLv2 y luego SAM3 subieron el F1 de cajas de 0,503 a 0,730, y esa mejora se trasladó al F1 de máscaras (de 0,473 a 0,692), a la exactitud de las preguntas (de 57,5 % a 80 %) y al puntaje de la competencia (de 0,5420 a 0,7503), sin modificar ninguna otra etapa.

Las mejoras tuvieron costos que también medimos: el tiempo de detección pasó de 0,06 a 26,6 segundos por imagen, y el umbral de confianza concentra un compromiso entre encontrar más objetos y agregar objetos de más. En el modo con LLM, la arquitectura con consulta intermedia validada evitó que los errores de interpretación se convirtieran en respuestas inventadas; en las descripciones, el LLM produce textos más naturales pero no siempre fieles, lo que muestra la importancia de verificar todo lo que un LLM afirma sobre la escena.

### Limitaciones y trabajo futuro

La limitación principal sigue en la detección: 505 de los 1.790 objetos anotados (28 %) no los detecta ninguno de los tres modelos, y el recall del detector final es de 0,644.

| Limitación | Evidencia | Línea de trabajo |
| --- | --- | --- |
| Objetos que ningún detector encuentra | 505 objetos sin detectar; toldos, libros en estantes y platos apilados | Detección por recortes superpuestos (*tiling*) con SAM3, o mayor resolución de entrada |
| Propuestas descartadas por el umbral | Los 8 errores de preguntas son objetos propuestos con confianza menor al umbral; bajar el umbral cambia recall por precisión | Calibrar los puntajes o decidir con información adicional, no solo con un umbral global |
| Costo de cómputo | La detección pasó de 0,06 a 26,6 s por imagen; SAM3 solo obtiene el mismo F1 que la fusión | Usar SAM3 solo, o lotes de categorías más grandes si la memoria lo permite |
| Máscaras de objetos pequeños | IoU 0,732 en pequeños contra 0,868 en grandes; 60 objetos perdidos en la segmentación | Variante grande de SAM2 (`sam2.1_l`) o usar las máscaras que ya calcula SAM3 |
| Interpretación del LLM | 4 de 60 consignas mal interpretadas (`trousers`/`jean`, `clock`/`watch`, `handle`, `spectacles`) | Ejemplos en el prompt para los pares que se confunden |
| Descripciones del LLM no siempre fieles | Cantidades, tipo de lugar y traducciones incorrectas, y color aplicado a personas, que pasan la verificación | Verificar cantidades y relaciones contra el SceneJSON y no pasarle al LLM el color de las personas |
| Calidad del español en las respuestas del LLM | Errores de concordancia ("se detectaron ninguna instancia") | Controlar la concordancia o ampliar los ejemplos del prompt |

## Reproducibilidad

La notebook se ejecuta completa en Kaggle, sin archivos externos, y conserva todas sus salidas. Los modelos (`yolov8x-worldv2`, `owlv2-base-patch16-ensemble`, `facebook/sam3`, `sam2.1_b` y `Qwen2.5-7B-Instruct`) se descargan desde la propia notebook. SAM3 es un modelo con acceso restringido en Hugging Face: hay que aceptar sus condiciones con una cuenta y guardar un token de lectura como secreto de Kaggle con el nombre `HF_TOKEN` (Add-ons → Secrets). El token nunca se escribe en la notebook. Hace falta la GPU T4 y el acceso a Internet activados. La semilla está fijada en 42 y la generación del LLM es sin muestreo; dos corridas completas dieron resultados idénticos.

Para ejecutarla hay que agregar los datos de la competencia como input y correr todas las celdas en orden (Save & Run All). La celda de instalación actualiza `transformers` a la versión 5, que SAM3 necesita. La corrida completa, con todos los experimentos, tarda unas 2,5 horas.

Cada tema del reporte tiene su código y sus salidas en la notebook:

| Tema del reporte | Sección de la notebook |
| --- | --- |
| Dataset y análisis exploratorio | 1 |
| Detección open-vocabulary | 2 (experimentos en 2.3 a 2.9, elección final en 2.10) |
| Segmentación con SAM2 | 3 |
| Representación estructurada (SceneJSON) | 4 |
| Arquitectura y registro de la traza | 5 |
| Preguntas y descripción de la escena | 6 (determinista en 6.1 a 6.7, con LLM en 6.8 a 6.11) |
| Trazabilidad y evaluación integrada | 7.1 a 7.7 |
| Resultados en la competencia | 7.8 |
| Extensión: SAM3 y WBF | 2.8 a 2.10 (modo con LLM: 6.8 a 6.11) |

| Artefacto | Ubicación |
| --- | --- |
| Configuración de la corrida | `runs/<run_id>/run_config.json` |
| Traza de etapas | `runs/<run_id>/traza.jsonl` |
| SceneJSON por imagen | `runs/<run_id>/scene_json/` |
| Archivo de entrega | `submission.csv` (80 filas: 60 de test y 20 de desarrollo con `questions` y `questions_llm`) |
| Respuestas y evaluación de las preguntas | `preguntas/` |

Todas las rutas son relativas a `/kaggle/working/`. Cada ejecución genera su propio `run_id` a partir de la fecha y la hora, así que el identificador cambia de una corrida a otra; las métricas y las respuestas no.

## Modelos, recursos externos y código reutilizado

No usamos datos externos ni etiquetamos imágenes: los modelos se usan preentrenados, sin ajuste fino, y las anotaciones de desarrollo se usan solo para evaluar.

| Recurso | Uso en el trabajo | Origen |
| --- | --- | --- |
| YOLO-World v2 (`yolov8x-worldv2`) | Detector open-vocabulary | Ultralytics |
| OWLv2 (`google/owlv2-base-patch16-ensemble`) | Detector open-vocabulary | Google, vía Hugging Face `transformers` |
| SAM3 (`facebook/sam3`) | Detector por concepto de texto (solo cajas) | Meta, vía Hugging Face `transformers` (acceso restringido) |
| SAM2 (`sam2.1_b`) | Segmentación con la caja como prompt | Meta, vía Ultralytics |
| Qwen2.5-7B-Instruct | Interpretación de preguntas, verbalización y descripciones | Alibaba, vía Hugging Face `transformers`, cuantizado con `bitsandbytes` |
| `ensemble-boxes` | Implementación de Weighted Boxes Fusion (`weighted_boxes_fusion`) | Librería pública (PyPI) |
| `pycocotools` | Rasterización de los polígonos del ground truth y verificación de la codificación RLE | Librería pública (PyPI) |
| `jsonschema` | Validación de los SceneJSON contra `scene_schema.json` (`Draft202012Validator`) | Librería pública (PyPI) |
| `ultralytics`, `CLIP` (fork de Ultralytics), `transformers`, `accelerate`, `bitsandbytes` | Carga y ejecución de los modelos | Librerías públicas (PyPI y GitHub) |
| `numpy`, `pandas`, `matplotlib`, `torch` | Cálculo, análisis y gráficos | Librerías públicas |

El resto del código (evaluación con política LVIS, propiedades y relaciones, motor de preguntas, verificaciones del LLM y trazabilidad) fue escrito para este trabajo.
