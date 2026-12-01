# Comprensión visual de escenas con IA

Trabajo práctico integrador de **Inteligencia Artificial** — Ingeniería en Sistemas de Información, UTN Facultad Regional Córdoba (primavera 2026). Proyecto en equipo de 4 integrantes, presentado en una competencia de Kaggle de la cátedra.

## Qué hace

A partir de una imagen, sin mirar anotaciones, el sistema:

1. **Detecta objetos** de un vocabulario abierto de 120 categorías con tres modelos preentrenados (YOLO-World, OWLv2 y SAM3), combinados con Weighted Boxes Fusion.
2. **Segmenta** cada objeto con SAM2, usando su caja como guía.
3. **Arma un SceneJSON** con los objetos, sus propiedades (posición, tamaño, color) y sus relaciones espaciales, validado contra un JSON Schema.
4. **Responde preguntas** sobre la escena consultando solo ese JSON, en dos modos: uno basado en reglas y otro donde un LLM (Qwen2.5-7B cuantizado a 4 bits) interpreta la pregunta.

Cada ejecución deja una traza con la configuración y el resultado de cada etapa, y dos corridas completas dan resultados idénticos.

## Resultados

| Etapa | Métrica | Primer envío | Final |
| --- | --- | --- | --- |
| Detección | F1 de cajas | 0,503 | **0,730** |
| Segmentación | F1 de máscaras | 0,473 | **0,692** |
| Preguntas, modo con reglas | Exactitud | 57,5 % | **80 %** |
| Preguntas, modo con LLM | Exactitud | — | **75 %** |
| Competencia | PipelineScore | 0,5420 | **0,7503** |

La conclusión principal: la calidad de todo el sistema depende de la detección. Cambiar los detectores, sin tocar ninguna otra etapa, mejoró también las máscaras y las respuestas. Cada mejora se probó como experimento controlado, cambiando un solo elemento por vez.

El reporte técnico completo, con el análisis exploratorio, los experimentos y las limitaciones, está en [`REPORTE.md`](REPORTE.md).

## Cómo ejecutarlo

La notebook `pipeline_comprension_escenas.ipynb` está pensada para Kaggle:

1. Agregá como input los datos de la competencia de la cátedra (no se incluyen en este repositorio).
2. Activá la GPU T4 e Internet.
3. Pedí acceso al modelo `facebook/sam3` en Hugging Face y guardá un token de lectura como secreto de Kaggle con el nombre `HF_TOKEN`.
4. Ejecutá todas las celdas en orden. La corrida completa tarda unas 2,5 horas.

**Tecnologías:** Python, PyTorch, Hugging Face Transformers, Ultralytics (YOLO-World, SAM2), OWLv2, SAM3, Qwen2.5, pandas, NumPy, Matplotlib, Kaggle.
