# Auditoría de fuentes de navegación

No se modificaron los originales ni se inició entrenamiento.

| Fuente | Entrenamiento | Validación | Estado |
|---|---:|---:|---|
| COCO | 118287 | 5000 | Anotaciones leídas; ver auditoría de geometría y archivos |
| Mapillary | 18000 | 2000 | Anotaciones leídas; ver auditoría de geometría y archivos |
| BDD100K | 70000 imágenes | 10000 imágenes | JSON de detección localizados y correspondencia comprobada |

## Decisiones pendientes

- Una vereda es contexto de orientación, no un obstáculo que deba disparar la alerta.
- Puerta no tiene etiquetas en el mapeo de estas fuentes. No prometer esa clase sin otros datos o anotación propia.
- Bache es una categoría de regiones semánticas en Mapillary 2.0; no confundir sus regiones con instancias individuales.
- Al unir fuentes, revisar objetos objetivo sin etiquetar en cada origen: podrían convertirse en falsos fondos durante el entrenamiento.
- Las fuentes consultadas no aportan por sí solas la distancia métrica para ajustar el límite de tres metros.
- El README de Mapillary Research indica restricciones de uso comercial; conservar su licencia junto al conjunto de investigación.

## Geometría

Se identifican cajas de área nula o no convertibles, incluidas regiones de máscara de un píxel. No se las debe exportar como cajas YOLO de tamaño cero ni interpretar automáticamente como corrupción del dataset original.
Las celdas vacías de BDD100K en el CSV significan etiquetas todavía no disponibles, no ausencia comprobada de objetos.

## Alcance de la comprobación

Se cuentan nombres de archivos, categorías, referencias y geometría de anotaciones. No se afirma haber decodificado todas las imágenes, verificado cada máscara o eliminado duplicados visuales.

Detalles: `audit.json` y `class_coverage.csv`.
