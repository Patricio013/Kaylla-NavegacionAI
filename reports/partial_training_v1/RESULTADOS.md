# Entrenamiento adaptado a anotaciones parciales

## Cambio aplicado

Se usa una máscara por dataset sobre la pérdida de clasificación de YOLOv8.
Las clases que una fuente no anota no generan ejemplos negativos. Las cajas
positivas explícitas se conservan, incluidas las 25 adiciones manuales y las
correcciones de clases previas. No se necesita esperar una reanotación completa
para ejecutar este experimento con etiquetas parciales.

COCO aporta supervisión positiva y negativa para persona, vehículo, semáforo,
silla, mesa, sofá y cama. Sus señales aportan solo positivos. Mapillary aporta
persona, vehículo, poste, cono, semáforo, señal y barrera temporal. BDD100K aporta
persona, vehículo, semáforo y señal. El resto se ignora como negativo según la fuente.

La validación filtra predicciones y referencias a las clases cubiertas por cada
dataset. El filtrado de puntuaciones ocurre antes de NMS. Su mAP se interpreta
con esa cobertura: no representa una evaluación completa de once clases en
todas las imágenes. No resuelve errores de anotación dentro de clases cubiertas.

## Verificación terminada

- Ocho pruebas: gradientes ignorados/cubiertos, positivos manuales, señales COCO,
  preparación sin test y con exclusiones, filtrado de referencias y predicciones,
  límite de detecciones y un paso de pérdida/backpropagación real en YOLOv8.
- Piloto completo a 320 px: 96 imágenes, 24 de validación, una época; 13,36 s
  desde el inicio del entrenamiento hasta la validación final.
- Piloto completo a 640 px: el mismo tamaño de muestra y una época; 34,69 s.
- Se recargó best.pt como DetectionModel estándar: once clases, política guardada
  como metadato, sin criterio personalizado serializado.

Estos pilotos verifican funcionamiento y recursos. Sus métricas no permiten
afirmar una calidad final. El primer intento de 320 px detectó una diferencia
entre las salidas tuple/list al recargar el checkpoint; se corrigió y los pilotos
posteriores completaron la validación y recarga.

## Entrenamiento completo iniciado

Ejecución: **partial_full_v1**, iniciada el 18 de octubre de 2026 a las
21:51:28 UTC (18:51:28 en Buenos Aires).

- 2.997 imágenes de entrenamiento: COCO 997, Mapillary 1.000, BDD100K 1.000.
- 600 de validación: 200 por fuente.
- Test reservado: no se usa y no figura en el YAML de esta ejecución.
- YOLOv8n con ajuste fino desde yolov8n.pt local; once clases.
- Máximo 50 épocas, 640 px, lote 2, CPU con cuatro hilos, AdamW y semilla 42.
- Mosaic, MixUp, CutMix y Copy-Paste desactivados.
- Parada temprana: paciencia de diez épocas según la métrica de validación con
  cobertura por fuente.
- Pesos guardados por época en runs/partial/partial_full_v1/weights/.

La ejecución se confirmó avanzando por los lotes de la primera época. **Este
informe no afirma que el entrenamiento completo haya terminado.** El estado
actual se consulta en datasets/partial_experiments/partial_full_v1/job_status.json;
se actualiza al finalizar cada época y al terminar/fallar. El progreso por lotes
está en reports/vision_sources_v1/partial_full_v1.stderr.log. La salida general
está en partial_full_v1.log en esa misma carpeta.

El manifiesto se comprueba al finalizar cada época: no modificar las anotaciones
durante la ejecución. Los resultados de entrenamiento no se publican automáticamente
en la app. La detección activa y la estimación de profundidad siguen sin cambios.

## Archivos principales

- train.py / train_partial.py: preparación y ejecución explícita de piloto/completo.
- partial_training/policy.py: cobertura y restricciones de fuente.
- partial_training/adapter.py: pérdida, validación y checkpoints portátiles.
- partial_training/README.md: uso, límites y fundamento bibliográfico.
- datasets/partial_experiments/partial_full_v1/preparation.json: huellas, listas y política.
- runs/partial/partial_full_v1/partial_validation_scope.json: alcance de la evaluación,
  disponible después de cada validación.

La adaptación es una implementación sencilla de ignorado por cobertura, coherente
con el problema de categorías sin anotar descrito en
[Object Detection with a Unified Label Space from Multiple Datasets](https://arxiv.org/abs/2008.06614).
No reproduce todo el método de ese artículo ni incorpora pseudoetiquetas como verdad.

## Actualización: entrenamiento finalizado y evaluación

El 19/10/2026 terminó la época 50 y la validación final, con estado complete y 27.033,89 segundos de ejecución (aproximadamente 7 h 30 min). El test reservado no se usó y el modelo de la app no cambió. El análisis por clase, por tamaño y a umbral fijo está en reports/partial_model_analysis_v3/RESULTADOS.md. Las pruebas sobre capturas propias están pendientes de recibir su ruta.
