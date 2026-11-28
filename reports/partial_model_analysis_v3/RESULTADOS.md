# Evaluación del detector entrenado

El modelo se carga y ejecuta correctamente, pero **no está listo para reemplazar el detector de Kaylla**. La validación muestra omisiones y confusiones importantes, incluidas escenas con objetos grandes.

## Alcance y reproducibilidad

Se evaluó best.pt de partial_full_v1 sobre 600 imágenes de validación, a 640 px, batch 4 y rect=True, con la misma cobertura de clases por fuente que el entrenamiento. Se reprodujeron las métricas finales: mAP@50 24.61% y mAP@50–95 13.13%.
La interpretación sigue limitada a las clases anotadas por cada fuente. Las cajas de clases no cubiertas se excluyen de referencias y predicciones para las métricas. Las comprobaciones de inferencia normal no aplican ese filtro.
Los diagnósticos preliminares v1/v2 usaron padding cuadrado; v3 restablece el padding rectangular y el batch de la validación final, y es el informe de referencia. No se entrenó otra vez ni se eligieron parámetros usando el test.
Las correspondencias TP del diagnóstico se contrastaron con el evaluador de Ultralytics para cada imagen y cada uno de los dos umbrales. Pasaron tres pruebas específicas de correspondencias y tamaños.
No se usó el test reservado, no se modificaron los pesos activos de la app y no se validó distancia en metros.

## Resultados por clase

| Clase | Referencias | AP@50 | Recall con confianza ≥ 0,45 | TP / FP / FN a 0,45 |
|---|---:|---:|---:|---:|
| Vehículo | 4386 | 57.7% | 39.6% | 1736 / 160 / 2650 |
| Persona | 1618 | 34.5% | 18.2% | 294 / 37 / 1324 |
| Cama | 52 | 29.6% | 17.3% | 9 / 8 / 43 |
| Semáforo | 2146 | 29.5% | 12.6% | 270 / 40 / 1876 |
| Sofá | 66 | 25.7% | 7.6% | 5 / 1 / 61 |
| Cono | 247 | 24.7% | 12.1% | 30 / 6 / 217 |
| Señal | 2986 | 20.3% | 10.9% | 325 / 82 / 2661 |
| Barrera temporal | 292 | 15.8% | 6.8% | 20 / 7 / 272 |
| Mesa | 61 | 13.2% | 9.8% | 6 / 9 / 55 |
| Silla | 115 | 10.0% | 0.9% | 1 / 0 / 114 |
| Poste | 4585 | 9.7% | 2.3% | 104 / 34 / 4481 |

AP@50 resume la curva precisión–recall; no es un porcentaje de aciertos en el celular. El recall de esta tabla usa el umbral fijo 0,45 que actualmente figura en api.py y coincidencia de clase e IoU ≥ 0,50. La precisión y el recall globales impresos por Ultralytics no corresponden necesariamente a ese umbral fijo.

## Tamaño de los objetos

| Lado menor de la caja en la entrada al modelo | Referencias | Recall a confianza 0,25 | Recall a confianza 0,45 |
|---|---:|---:|---:|
| Menos de 3 px | 3567 | 0.0% | 0.0% |
| De 3 a menos de 16 px | 8788 | 16.5% | 8.2% |
| Al menos 16 px | 4199 | 59.1% | 49.4% |

12355 de 16554 referencias (74.6%) tienen menos de 16 píxeles en su lado menor. Esta distribución afecta el recall global. Aun entre cajas de al menos 16 píxeles, se detecta aproximadamente la mitad con confianza 0,45.
El tamaño en píxeles no equivale a una distancia de tres metros. Este análisis no demuestra la precisión del filtro de distancia ni el rendimiento de navegación completa.

## Revisión visual

Las láminas validation_examples_1.jpg a validation_examples_3.jpg comparan referencias y predicciones: verde indica referencia emparejada, rojo referencia omitida y azul predicción. Se eligieron ejemplos dirigidos de fallos y detecciones por fuente; no constituyen una muestra aleatoria para estimar porcentajes.
- Vehículos: en la escena del colectivo y en tráfico urbano se reconocen numerosos vehículos grandes y medianos.
- Interior COCO coco_306139: se omiten varias personas y sillas y mesas. La revisión confirma que no todos los fallos son objetos diminutos. La confusión mesa→cama se confirmó después en una captura propia de cafetería, no en esta lámina v3.
- Mapillary: se omiten postes, señales y parte de los objetos de escenas urbanas concurridas; se detectan algunas personas, vehículos y semáforos.
- BDD100K: funcionan varias detecciones de vehículos y personas, pero quedan señales y semáforos omitidos, tanto de día como de noche.
La inferencia normal sin filtrar categorías por fuente también se ejecutó sobre los ejemplos seleccionados; sus salidas están en analysis.json. Una clase sin referencia en una fuente no puede declararse automáticamente falsa positiva solo por esa ausencia.

## Integración y pruebas propias

No se cambió el modelo en la aplicación. El modelo nuevo tiene once clases y el actual tiene catorce: por ejemplo, el ID 2 nuevo significa poste y el mapeo actual lo interpreta como vereda. Reemplazar el archivo de pesos sin corregir ese mapeo produciría nombres incorrectos.
La inferencia sobre capturas propias se completó después de recibir visiondataset/cositas: nueve fotos y 58 fotogramas de tres videos. El informe separado está en reports/own_scenes_analysis_v1/RESULTADOS.md. Las láminas de validación de este directorio siguen siendo de los datasets, no del celular.
Se preparó probe_detector.py para ejecutar inferencia normal sobre fotos/videos propios, guardar cajas y registrar confianza y tiempos. No utiliza las etiquetas del test ni informa métricas de exactitud sin referencias propias.
Ejemplo desde la raíz de Kaylla, reemplazando la carpeta por una ruta real y usando una salida nueva:

```powershell
& NavegacionAI/venv/Scripts/python.exe NavegacionAI/probe_detector.py "C:/ruta/a/escenas_propias" --output NavegacionAI/reports/prueba_escenas_propias_v1
```

La prueba de YOLO no incluye OCR, descripción, profundidad, latencia de red ni rendimiento en el Galaxy A34. Esas verificaciones siguen siendo necesarias para evaluar el flujo de navegación completo.

## Próximo paso recomendado

Probar capturas propias, primero sin reemplazar el detector activo. Revisar especialmente postes, sillas y obstáculos cercanos grandes, junto con falsos avisos en interiores. Los datos ya muestran que bajar el umbral aumenta recall, pero también puede aumentar falsos positivos: no se cambió ese umbral automáticamente.
Con esas escenas se podrá decidir qué categorías y ejemplos requieren mejorar. Los resultados actuales no justifican afirmar que solo agregar épocas vaya a resolver las debilidades.

## Archivos

- per_class.csv: AP y resumen por clase.
- fixed_thresholds.csv: TP/FP/FN, precisión y recall a 0,25 y 0,45, globales y por fuente.
- size_recall.csv: detección por tamaño.
- analysis.json y per_image.json: trazabilidad y ejemplos.
- diagnostico.png: gráfico de los resultados.

SHA-256 de los pesos evaluados: `3083331c9a9af2e871ea829e2f3484a7d1de26ee5fa158ed8eb40dfe4045eaf8`.

## Actualización: capturas propias recibidas y probadas

Se completó la prueba cualitativa sobre 67 muestras a confianza 0,45 y 0,25. Se confirmaron omisiones y falsos positivos en escenas reales del usuario. No se cambió el modelo ni el umbral de la app. Véase reports/own_scenes_analysis_v1/RESULTADOS.md.
