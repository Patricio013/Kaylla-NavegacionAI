# Reconstrucción del dataset de navegación

## Estado actual: entrenamiento adaptado

Se implementó un entrenamiento que ignora negativos de clases no cubiertas por
cada fuente, con validación del mismo alcance. No se exige completar manualmente
todas las etiquetas para este experimento. Pasaron ocho pruebas y pilotos completos
a 320 y 640 px. La ejecución `partial_full_v1` inició el entrenamiento completo;
consultar su estado actual y los resultados en `reports/partial_training_v1/RESULTADOS.md`.

`ready_for_training=false` en la preparación original sigue indicando que el
dataset no tiene anotaciones completas para el entrenador convencional. La
preparación del nuevo experimento declara `ready_for_partial_training=true` y
`fully_annotated_dataset=false`, con su política registrada. El punto de entrada
actual es `train.py` / `train_partial.py`; la app no cambia de pesos automáticamente.
La descripción técnica y los límites están en `partial_training/README.md`.

Las secciones siguientes conservan el historial de auditoría y revisión.

Fuentes locales: `visiondataset/COCO`, `visiondataset/Mapillary/mapillarydataset`
y `visiondataset/BDD100K`, relativas a la raíz de Kaylla.

## Etapa completada: auditoría de fuentes

Desde la raíz del proyecto:

```powershell
& NavegacionAI/venv/Scripts/python.exe NavegacionAI/dataset_tools/audit_sources.py
& NavegacionAI/venv/Scripts/python.exe -m unittest discover -s NavegacionAI -p test_source_audit.py
```

El informe se guarda en `NavegacionAI/reports/vision_sources_v1/`:

- `RESULTADOS.md`: lectura breve y decisiones pendientes.
- `class_coverage.csv`: cobertura de las 14 clases del modelo anterior por fuente y split.
- `audit.json`: inventario, rutas, categorías nativas, conteos, geometría y SHA-256 de las anotaciones.

La auditoría mantiene los originales, el dataset anterior, los pesos y la
configuración activa de la app. No usa el antiguo fusionador ni inicia entrenamiento.
Verifica referencias a archivos y geometría; no sustituye una revisión visual ni
una búsqueda completa de imágenes duplicadas.

## BDD100K: formatos e incidencia del primer ZIP

El archivo local `bdd100k_det_20_labels.zip` contiene 2.000 JPEG y ningún JSON.
El problema está reportado en el repositorio del dataset:
https://github.com/bdd100k/bdd100k/discussions/364

La alternativa `bdd100k_det_20_labels_trainval.zip` mencionada allí no pudo
descargarse desde este entorno por resolución de DNS. Si se obtiene el paquete
`Labels` anterior, la auditoría reconoce `bdd100k_labels_images_train.json` y
`bdd100k_labels_images_val.json` como la edición de detección 2018 según sus nombres.
No los presenta como etiquetas 2020. También reconoce `det_train.json` y
`det_val.json`, nombres documentados para Detection 2020; conserva hashes locales
para registrar la versión usada. Si aparecen ambas, exige elegir una versión.
`Info` aporta datos de los videos y no sustituye anotaciones de detección.

El paquete `bdd100k_labels/100k/{train,val}` descargado después contiene un JSON
por imagen, con `name`, `frames[0].objects` y `attributes`. El nuevo lector
`bdd_records.py` admite esa estructura y el formato agregado `labels`. Agrega
`.jpg` al nombre únicamente cuando falta la extensión; no altera las coordenadas
`box2d` ni interpreta polígonos como cajas. Rechaza múltiples fotogramas ambiguos.
No se afirma que este paquete sea la revisión 2020 solo por el nombre del ZIP.

La auditoría lee únicamente train y val, verifica nombres, cajas, atributos y
una muestra determinista de tamaños de imagen. Genera una huella SHA-256 del
conjunto de JSON de cada split. Del test cuenta nombres de archivos, sin abrir
sus anotaciones ni emplearlas para elegir clases o entrenar. La correspondencia
de etiquetas e imágenes no equivale a haber revisado visualmente todos los ejemplos.

## Subconjunto candidato reproducible

Las etiquetas locales de BDD100K ya están disponibles y auditadas. Para generar
una preparación nueva desde la raíz (se rechaza sobrescribir una carpeta existente):

```powershell
& NavegacionAI/venv/Scripts/python.exe NavegacionAI/dataset_tools/build_subset.py
& NavegacionAI/venv/Scripts/python.exe NavegacionAI/dataset_tools/verify_subset.py NavegacionAI/datasets/navigation_candidate_v1
& NavegacionAI/venv/Scripts/python.exe -m unittest discover -s NavegacionAI -p test_subset_builder.py
```

La configuración predeterminada selecciona hasta 1.000 imágenes de entrenamiento,
200 de validación y 200 de prueba local por fuente, con semilla 42 y prioridad a
las clases menos representadas. Exporta copias de hasta 640 px y etiquetas YOLO
sin alterar los originales. `manifest.jsonl` permite rastrear cada selección.
Las 11 clases excluyen puerta (sin ejemplos), vereda (contexto semántico) y bache
(regiones que requieren revisión para convertirse en instancias).

**No es todavía un dataset aprobado para entrenar.** La cobertura de etiquetas
es distinta entre fuentes: por ejemplo, COCO no etiqueta postes y conos aunque
puedan aparecer. Hay que revisar y completar las etiquetas del conjunto unificado.
También debe revisarse la representación de interiores, condiciones de captura,
escenas relacionadas y ejemplos negativos; la selección actual exige al menos
un objeto objetivo y no aporta un muestreo específico de fondos sin obstáculos.
Los hashes idénticos se descartan, pero no sustituyen una revisión de escenas
similares. Las láminas de `revision/` son una muestra de control de conversión.
`data.candidate.yaml` conserva ese estado provisional; no se lanza entrenamiento
ni se modifica el detector activo de la app.

## Controles y pasos posteriores

### Revisión realizada sobre navigation_candidate_v1

`review_subset.py` controla objetos diminutos, redundancias y pares similares
sin convertir predicciones en etiquetas. La búsqueda pHash/RMSE produce candidatos,
no una garantía de separación completa de escenas. Las muestras por tamaño se
seleccionan únicamente de train/val.

La primera ejecución revisó automáticamente las 4.200 imágenes y se inspeccionaron
visualmente 57 de ellas. Se corrigió una caja idéntica repetida y tres categorías
de BDD100K que señalaban autos como persona, señal o semáforo; esos errores también
estaban en los JSON originales. Tres imágenes de COCO se excluyeron del listado
propuesto de entrenamiento por representaciones en cuadros/pantallas o edición de
dominio. El listado conserva 2.997 imágenes; las copias excluidas permanecen intactas.

`apply_visual_review.py` aplica decisiones explícitas con motivo, hash de imagen
y geometría esperada; rechaza cambios sobre test y conserva respaldos. No se
reaplican los comandos sobre una revisión ya ejecutada. Los resultados están en
`datasets/navigation_candidate_v1/review_v1/RESULTADOS.md` y `review.json`.

**La revisión visual es una muestra, no una aprobación completa de las 4.200
anotaciones.** En BDD100K se confirmaron postes visibles que su fuente no etiqueta.
Las cajas faltantes requieren anotación visual individual o un entrenamiento
adaptado para ignorar clases no anotadas según la fuente; el entrenador YOLO
convencional no ofrece esa garantía con estas etiquetas mezcladas. No se creó
un entrenador de ese tipo ni se inició entrenamiento. No se agregaron cajas
supuestas ni fondos negativos sin comprobar.

### Controles generales

### Objetos faltantes: primer lote

Se añadieron visualmente 25 cajas en siete imágenes de entrenamiento: 14 postes,
seis conos y cinco señales. Cada decisión conserva coordenadas en píxeles y
normalizadas, motivo, hash de la imagen original, hash de la copia exportada y
hash de las etiquetas anteriores. La superposición se inspeccionó antes de
aplicarla. No se generaron mediante predicciones de otro detector.

`apply_visual_review.py` admite ahora `add_box` y `--batch-name`, preserva las
exclusiones anteriores y respalda cada lote por separado. Rechaza cajas fuera
de imagen, huellas o dimensiones que no coinciden y modificaciones del test.
El primer lote está en `review_v1/batches/missing_boxes_001/`; su descripción,
en `review_v1/OBJETOS_FALTANTES_001.md`.

Las siete imágenes permanecen parcialmente anotadas. La cola de revisión no
marca una adición puntual como aprobación completa. El subconjunto continúa
con `ready_for_training=false`; no se inició entrenamiento.

### Lista general de controles

1. Resolver las etiquetas de BDD100K y seleccionar una única edición.
2. Confirmar las clases del detector: puerta no está anotada en estas fuentes;
   vereda debe tratarse como contexto de orientación. Bache tiene regiones semánticas
   en Mapillary y requiere revisar cómo obtener ejemplos adecuados.
3. Usar categorías nativas por nombre y sus IDs reales. En Mapillary los IDs de
   panoptic no deben confundirse con índices del archivo config. Una banca no se
   debe renombrar como sofá ni una grieta como bache automáticamente.
4. Para objetos de Mapillary, partir de instancias/cajas visibles documentadas.
   Las regiones semánticas no se convierten automáticamente en instancias.
5. Seleccionar un subconjunto representativo para CPU. Revisar categorías poco
   frecuentes y la cobertura desigual de etiquetas entre fuentes; anotar los objetos
   objetivo omitidos cuando corresponda para no entrenarlos como fondo.
6. Reservar validación y prueba antes de entrenar, respetando los splits de origen
   y separando duplicados y escenas relacionadas. Los tests oficiales sin etiquetas
   no permiten calcular métricas locales.
7. Exportar YOLO con geometría válida, sin truncar polígonos a cuatro coordenadas;
   revisar visualmente una muestra de cada clase y fuente.
8. Ejecutar un piloto breve en CPU, medir tiempos y evaluar por clase antes del
   entrenamiento completo. Publicar el nuevo modelo en la app solo después de validarlo.

Estas anotaciones no proporcionan por sí solas distancias reales en metros.
Reconocer objetos y aprender profundidad métrica son problemas diferentes.
El README de Mapillary Research incluye restricciones de uso comercial; su
licencia y hash quedan identificados en la auditoría para distinguir investigación
y una futura operación comercial.
