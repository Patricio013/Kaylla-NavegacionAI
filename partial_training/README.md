# Entrenamiento con anotaciones parciales por fuente

El adaptador usa las cajas existentes de COCO, Mapillary Vistas y BDD100K y las
correcciones visuales registradas. No exige completar manualmente las clases que
cada fuente omite ni convierte predicciones de otro modelo en etiquetas verdaderas.

Se modifica únicamente la pérdida de clasificación de YOLOv8: las categorías no
cubiertas por una fuente no reciben penalizaciones negativas. Las cajas positivas
explícitas siempre se conservan, incluidas las adiciones manuales. La asignación de
objetivos, la regresión de cajas y su normalización siguen siendo las de Ultralytics.
La pérdida total no se renormaliza por cantidad de clases supervisadas.

| Fuente | Clases con supervisión positiva y negativa |
|---|---|
| COCO | Persona, vehículo, semáforo, silla, mesa, sofá y cama |
| Mapillary | Persona, vehículo, poste, cono, semáforo, señal y barrera temporal |
| BDD100K | Persona, vehículo, semáforo y señal |

Las señales COCO (principalmente STOP) solo aportan positivos; no permiten asumir
que las demás señales estén anotadas. La clase `barrier` representa instancias de
barreras temporales; no incluye automáticamente cercos, guardarraíles ni paredes.

La validación filtra tanto las referencias como las predicciones a las clases
cubiertas por cada fuente, y filtra las puntuaciones **antes** de NMS y del límite
de detecciones. Su mAP describe esa cobertura parcial, no el rendimiento de las
11 clases en todas las escenas. El alcance queda escrito en
`partial_validation_scope.json` en cada ejecución. No se toca el test reservado.

Esto no corrige instancias omitidas dentro de una clase cubierta ni errores de
categoría como los encontrados durante la revisión. Tampoco elimina las diferencias
de definición de vehículos entre fuentes. Sigue siendo necesario evaluar Kaylla
con escenas representativas antes de publicar el detector en la aplicación.
Estas anotaciones no enseñan distancia métrica.

Se desactivan Mosaic, MixUp, CutMix y Copy-Paste para conservar una única fuente
por imagen. Un nombre de fuente desconocido, un split de prueba, una taxonomía
distinta o una versión de Ultralytics no probada detienen la ejecución. El adaptador
se probó con **Ultralytics 8.3.253**, PyTorch 2.13.0+cpu y YOLOv8n.

## Uso desde la raíz de Kaylla

```powershell
# Pruebas de gradientes, validación, preparación y pérdida real YOLOv8:
& NavegacionAI/venv/Scripts/python.exe -m unittest discover -s NavegacionAI -p test_partial_training.py

# Sin --pilot ni --train, solo prepara listas/configuración. Usar un nombre nuevo.
& NavegacionAI/venv/Scripts/python.exe NavegacionAI/train.py --name partial_prepared_v1

# Piloto acotado: 96 imágenes, 24 de validación, una época.
& NavegacionAI/venv/Scripts/python.exe NavegacionAI/train.py --pilot --name partial_pilot_example --imgsz 640

# Entrenamiento completo con el criterio adaptado; no despliega el modelo.
& NavegacionAI/venv/Scripts/python.exe NavegacionAI/train.py --train --name partial_full_v1 --epochs 50 --imgsz 640 --batch 2 --threads 4
```

Cada nombre es único y se rechaza sobrescribir ejecuciones existentes. Ya existe
`partial_full_v1`: comprobar su estado antes de intentar otro entrenamiento.
El proceso usa ajuste fino desde los pesos locales `yolov8n.pt`; entrena un detector
propio con las fuentes seleccionadas, con inicialización preentrenada. No parte de
pesos aleatorios ni sustituye automáticamente el detector activo de la aplicación.

Los estados y huellas quedan en `datasets/partial_experiments/<nombre>/`. Los pesos,
política y resultados quedan en `runs/partial/<nombre>/`. Los checkpoints son
`DetectionModel` estándar sin el criterio personalizado serializado; conservan la
política como metadato para inferencia portátil. Para volver a entrenar se debe
emplear este adaptador; cargar pesos con el entrenador genérico no conserva la
semántica de anotaciones parciales. No modificar etiquetas/manifiesto durante una
ejecución; el proceso comprueba la huella del manifiesto al finalizar cada época.

## Fundamento

La distinción entre categorías ausentes de las anotaciones y negativos reales está
estudiada en [Object Detection with a Unified Label Space from Multiple Datasets](https://arxiv.org/abs/2008.06614)
y [Object Detection as a Positive-Unlabeled Problem](https://arxiv.org/abs/2002.04672).
Este código implementa una máscara sencilla por fuente sobre YOLOv8; no reproduce
íntegramente esos métodos ni incorpora sus mecanismos de pseudoetiquetado.
