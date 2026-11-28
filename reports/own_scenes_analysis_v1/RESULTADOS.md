# Prueba con escenas propias de Kaylla

Las nueve fotos y los tres videos de visiondataset/cositas **sirven para detectar problemas reales del modelo**. Se procesaron nueve fotos y 58 fotogramas únicos de video, en total 67 muestras por umbral.
Las escenas incluyen interiores, calle, noche y personas al aire libre. No se incorporaron al entrenamiento ni se usó el test reservado.

## Qué se observó

- Reconoce vehículos y algunas personas; también detecta una silla de la cafetería.
- Confunde una mesa con una cama en una de las fotos de cafetería.
- Omite varias sillas, mesas y un poste cercano con confianza 0,45.
- En muestras del partido reconoce jugadores, pero también produce falsos avisos de vehículo y de señal sobre personas/ropa.
- Perros, plantas/macetas, puertas, bolsas y desniveles no están entre las once clases. La asistencia general tiene por tanto una limitación de alcance, además de los errores del detector.

## Comparación de umbrales

| Confianza mínima | Muestras | Cajas producidas | Mediana de inferencia YOLO en CPU |
|---|---:|---:|---:|
| 0.45 | 67 | 69 | 18.4 ms |
| 0.25 | 67 | 131 | 19.8 ms |

La cantidad de cajas no es una métrica de exactitud. A 0,25 aparecen detecciones útiles adicionales del poste y de una persona, pero también más avisos incorrectos. El error mesa→cama persiste. No se cambió el umbral de la aplicación.
Los tiempos corresponden solo a la inferencia del detector en esta computadora, no al Galaxy A34, a la red, a la profundidad ni al recorrido completo de navegación.

## Alcance de la revisión

Se revisaron visualmente las nueve fotos y una lámina de inicio/mitad/final de cada video. La inferencia recorre las 67 muestras; no es una revisión de todos los fotogramas originales ni de todas las cajas producidas.
El muestreo final utiliza índices de fotograma únicos y acotados, distribuidos a lo largo de cada clip. Los tiempos se estiman desde el FPS medio; no son marcas exactas de videos con FPS variable. Las ejecuciones preliminares v1/v2 quedan como diagnóstico del muestreo; los resultados de referencia son own_scenes_v3_conf045 y own_scenes_v3_conf025.
No hay etiquetas exhaustivas propias para calcular precisión, recall o una matriz de confusión objetiva sobre estas escenas. Las observaciones anteriores son cualitativas y se registran por archivo en review.json.
No se midieron distancias ni se comprobó el límite de tres metros. El conjunto demuestra fallos que requieren mejorar antes de reemplazar el detector activo.

## Evidencia

- photos_comparison_1.jpg a photos_comparison_3.jpg: fotos comparadas a confianza 0,45 y 0,25.
- ../own_scenes_v3_conf045/video_samples_sheet.jpg: ejemplos de inicio, mitad y final de los videos.
- ../own_scenes_v3_conf045/predictions.json y ../own_scenes_v3_conf025/predictions.json: cajas, clases, confianza, muestras y huellas.
- review.json: observaciones por archivo y resumen de alcance.

## Siguiente paso

Mantener el modelo actual de la app mientras se mejora el candidato. Definir primero qué obstáculos deben cubrirse (incluidas las categorías ausentes que aparecieron aquí) y reforzar la representación de interiores y postes cercanos. Bajar el umbral por sí solo no resuelve las confusiones observadas.
Conservar estas capturas como evaluación de desarrollo. Si después se usan para entrenar, necesitarán nuevas escenas separadas para la evaluación, evitando presentar resultados sobre las mismas imágenes como generalización.
