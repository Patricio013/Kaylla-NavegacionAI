# Detector de navegación v2: ejecución en curso

Inicio: 19/10/2026, 10:26 (Argentina).

- Entrenamiento: 3.622 imágenes; COCO 1.622, Mapillary 1.000 y BDD100K 1.000.
- Validación: 678 imágenes. Se conservan las 600 anteriores y se añaden 78 para evaluar perros y plantas en maceta.
- Clases: las 11 anteriores más perro y planta en maceta. No incluye cualquier tipo de planta.
- Selección de COCO: favorece objetos de mayor tamaño, con cuotas por presencia de clase. Se conservan todas las cajas de cada imagen seleccionada, incluso las pequeñas.
- Mapillary y BDD100K conservan su selección y las correcciones previas; sus imágenes no se han vuelto a anotar manualmente.
- Entrenamiento con supervisión según cobertura de cada fuente, resolución 640, lotes de 2, cuatro hilos de CPU, máximo 50 épocas y detención temprana con paciencia de 10 épocas.
- Inicialización: se conservan las características del clasificador COCO y se copian explícitamente sus salidas compatibles. Las clases nuevas sin equivalencia se aprenden en este entrenamiento. Es ajuste de un modelo preentrenado, no entrenamiento desde cero.

El piloto de una época terminó y permitió guardar, cargar y evaluar el modelo de 13 clases. Pasaron 18 pruebas automatizadas del adaptador, la selección y el muestreo de videos. La verificación abrió las 4.300 imágenes exportadas y comprobó sus etiquetas; no equivale a una revisión manual exhaustiva.

Las 600 imágenes comunes conservan sus bytes, etiquetas de las 11 clases anteriores y orden de entrada. La comparación utilizará esas clases, resolución 640, lotes de validación de 4 y el mismo tratamiento de la cobertura de fuentes. El promedio de 13 clases se informará por separado.

Después del entrenamiento se ejecutarán la evaluación común, la evaluación extendida y la inferencia sobre las escenas propias a umbrales 0,45 y 0,25. Estas escenas son ejemplos de desarrollo sin anotación exhaustiva; no constituyen una prueba ciega ni permiten calcular precisión o distancia real.

Todavía no hay resultados finales ni una mejora demostrada. No se modificaron los pesos activos de la aplicación, los originales ni el test reservado. Este entrenamiento no enseña distancia métrica ni garantiza un corte exacto a tres metros.

Estado: `pipeline_status.json`. Avance de entrenamiento: `training.log` y `../../datasets/partial_experiments/balanced_v2_full_v1/job_status.json`. Al terminar, el proceso reemplazará este documento por la comparación de métricas.
