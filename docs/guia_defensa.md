# Guía de defensa — `vision-aerea-movilidad`

> Documento de apoyo para la defensa técnica (12 min + 8 min de preguntas).
> Todo lo que aparece aquí se puede verificar en el repositorio o en `docs/defensa.pdf`.
> **Regla:** si un número no está en esta guía, no lo inventes en la defensa.

---

## 0. Resumen en 30 segundos

Sistema de visión por computadora que detecta **10 clases de movilidad urbana** (peatones, bicicletas, coches, furgonetas, camiones, buses, motos, triciclos…) desde **perspectiva aérea de dron**. Se hace **fine-tuning de YOLOv8n** sobre **VisDrone2019-DET** con una partición **por secuencia** (sin fuga), se evalúa con **mAP@0.5 = 0.366** en un test ciego de 1,294 imágenes y se despliega en una **app FastAPI + MJPEG** que corre a **2.9 ms/frame (345 FPS)** en una RTX 4060 de 8 GB.

**La idea que debes transmitir:** el valor no está solo en el modelo, está en **medir bien** (split sin fuga, métricas por clase y por tamaño) y en **reconocer el límite** (objetos pequeños).

---

## 1. Datos que debes memorizar

| Dato | Valor | Dónde está |
|---|---|---|
| Imágenes del dataset | 8,619 (6,471 train + 548 val + 1,610 test-dev) | `docs/datasheet.md` |
| Clases | 10 | `src/inference/yolo_inference.py` |
| Instancias anotadas | 457,066 | `docs/datasheet.md` |
| Nuestro split | 6,040 / 1,295 / 1,294 imágenes | `eval/split.json` |
| Secuencias | 119 / 101 / 101 (321 total) | `eval/split.json` |
| Fuga del split oficial | 24 secuencias train↔val | `docs/datasheet.md` |
| Fuga de nuestro split | **0** | `python src/split.py --verify-only` |
| Cajas < 32² px | 60.4 % (25.9 % < 16² px) | `notebooks/01_eda.ipynb` |
| Desbalance | ≈ 45:1 | `eval/data/class_distribution.json` |
| Modelo | YOLOv8n fine-tuned, 3.2 M params, 8.7 GFLOPs | `MODEL_CARD.md` |
| Entrenamiento | 100 épocas, batch 8, 640 px, AMP, seed 42 | `configs/yolo.yaml` |
| Duración | ≈ 67 min (≈ 40 s/época) | `README.md` §4.3 |
| VRAM pico | 3.3 GB / 8 GB | `README.md` §4.3 |
| mAP@0.5 val | 0.339 | `eval/model/metricas_val.json` |
| mAP@0.5 test | **0.366** | `eval/model/metricas_test.json` |
| mAP@0.5:0.95 test | 0.205 | `eval/model/metricas_test.json` |
| Precision / Recall test | 0.483 / 0.376 | `eval/model/metricas_test.json` |
| Latencia GPU | 2.9 ms (345 FPS) | `docs/robustez_y_despliegue.md` |
| Latencia CPU | 340 ms (2.9 FPS) | `docs/robustez_y_despliegue.md` |
| OOD (con GT) | 50 frames, 2,424 objetos, mAP@0.5 0.364 | `eval/ood_results/metricas_ood.json` |
| Revisión de etiquetas | 25 imágenes, 2,017 objetos, 0.40 % error | `docs/datasheet.md` §6 |
| Demo | 120 s, 1280×720, 1,175 frames | `demo_video.mp4` |

**Si te preguntan “¿cuál es el número más importante?”:** `mAP@0.5 = 0.366` en test ciego, con `mAP@0.5:0.95 = 0.205`. El segundo es bajo porque el 60 % de los objetos mide menos de 32 px.

---

## 2. Guion minuto a minuto (15 diapositivas, 12–14 min)

> Ajusta el ritmo: si vas justo, recorta la diapositiva 10 (interpretabilidad) y la 12 (OOD) a una frase cada una.

### Diapositiva 1 — Portada (0:00–0:30)
**Di:** “Buenos días. Presento un detector aéreo de peatones y vehículos para movilidad urbana. Son tres cifras: 0.366 de mAP@0.5 en test ciego, 2.9 milisegundos por frame en una GPU de 8 GB y 10 clases de movilidad. El objetivo es dar a un ayuntamiento datos granulares de flujo sin enviar vídeo crudo.”

**No digas:** “es el mejor modelo” ni “resuelve el problema”. Di “es un MVP validado”.

### Diapositiva 2 — Problema y usuario (0:30–1:45)
**Di:** “Hoy la movilidad se decide con conteos manuales, cámaras fijas y sensores inductivos: cobertura parcial y datos tardíos. Un dron ve la escena completa. El usuario primario es planificación de movilidad; el secundario, emergencias. La restricción de diseño es inferencia en el borde: solo metadatos, no vídeo.”

**Pregunta probable:** “¿Por qué un dron y no una cámara fija?” → “Cobertura temporal y espacial: una cámara fija solo ve su esquina; un dron cubre un cruce, una plaza o un evento, y se despliega sin obra civil.”

### Diapositiva 3 — Dataset (1:45–3:15)
**Di:** “VisDrone2019-DET: 8,619 imágenes, 10 clases, 3.7 GB, licencia académica. El punto técnico es la partición. El split oficial comparte 24 secuencias entre train y val: frames casi idénticos del mismo vuelo caen en ambos lados y la métrica se infla. Agrupamos por `sequence_id` y repartimos secuencias completas con semilla 42. Resultado: 6,040 / 1,295 / 1,294 imágenes, 0 secuencias compartidas. El test no se toca hasta el final.”

**Pregunta probable:** “¿Cómo extraes la secuencia?” → “El nombre es `0000001_02999_d_0000005.jpg`; el prefijo antes del primer guion bajo es la secuencia. Agrupamos todas las imágenes de esa secuencia, vengan del split oficial que vengan.”

### Diapositiva 4 — EDA (3:15–4:15)
**Di:** “Dos hechos mandan el diseño: el 60.4 % de las cajas mide menos de 32 px, y el desbalance es de 45 a 1. Por eso uso mosaic y mixup, y por eso reporto métricas por clase y por tamaño, no solo la media. No sobremuestreo clases raras: prefiero reportar el fallo.”

**Pregunta probable:** “¿Por qué no oversampling?” → “Con 45:1, replicar clases raras multiplica el coste y no garantiza generalización; el problema real es la resolución, no solo el conteo. Lo que hago es medir por clase y declarar el límite.”

### Diapositiva 5 — Arquitectura (4:15–5:30)
**Di:** “YOLOv8n: one-stage, anchor-free, tres escalas P3/P4/P5, 3.2 M parámetros, 8.7 GFLOPs. Entra en 8 GB y deja margen para el stream. Descarté Faster R-CNN por dos etapas y más latencia; YOLOv8s duplica parámetros sin garantía en objetos pequeños; RT-DETR es más pesado en este hardware. El criterio fue latencia y VRAM primero.”

**Pregunta probable:** “¿Mediste los baselines?” → **Sé honesto:** “No. La tabla de `docs/robustez_y_despliegue.md` es proyectada, no medida. La decisión se basó en el presupuesto de latencia/VRAM y en la literatura; medir los tres con el mismo split es trabajo futuro.”

### Diapositiva 6 — Entrenamiento (5:30–6:45)
**Di:** “Fine-tuning desde pesos COCO. 100 épocas, batch 8 porque 16 da OOM en 8 GB, 640 px, SGD con lr0 0.01 y cosine, AMP, mosaic 1.0 y mixup 0.1, semilla 42. 67 minutos, 3.3 GB de VRAM. Checkpoint cada 10 épocas; el best se elige por fitness en validación, nunca por test.”

**Pregunta probable:** “¿Por qué 100 y no 50?” → “La curva seguía mejorando y el presupuesto lo permitía; el early stopping con patience 20 no se activó.”

### Diapositiva 7 — Curvas (6:45–7:45)
**Di:** “mAP@0.5 de validación pasa de 0.108 en la época 1 a 0.332 en la 100. Las pérdidas de validación siguen a las de entrenamiento: no hay sobreajuste. Por eso no se activó early stopping.”

**Pregunta probable:** “¿Cómo controlas sobreajuste?” → “Augmentación agresiva, weight decay 5e-4, validación por época y selección del checkpoint por fitness. La curva de val loss no se separa de train loss.”

### Diapositiva 8 — Resultados (7:45–9:00)
**Di:** “En test ciego: mAP@0.5 0.366, mAP@0.5:0.95 0.205, precision 0.483, recall 0.376. Coche 0.72, bus 0.55; bicycle 0.12 y awning-tricycle 0.17. El fallo se concentra en lo pequeño y lo raro. Latencia 2.9 ms, muy por debajo del objetivo de 100 ms.”

**Pregunta probable:** “¿Por qué test es mejor que validación?” → “Son secuencias distintas y el test resultó algo más fácil; el test nunca se usó para elegir nada. La diferencia 0.366 vs 0.339 es plausible por dificultad de secuencia, no por fuga: el solapamiento es cero.”

### Diapositiva 9 — Tamaño y confusiones (9:00–10:00)
**Di:** “AP@0.5:0.95: small 0.100, medium 0.297, large 0.439. La matriz muestra las confusiones esperables: pedestrian↔people y tricycle↔awning-tricycle. La causa es la misma superclase visual y la resolución efectiva baja.”

**Pregunta probable:** “¿Por qué la diagonal de la matriz no coincide con el recall?” → “Porque la matriz se calcula al umbral de operación y el recall que reporto es el de máximo F1; los AP integran la curva PR con conf=0.001. Son tres umbrales distintos; no deben compararse directamente.”

### Diapositiva 10 — Interpretabilidad (10:00–10:50)
**Di:** “Este es un mapa de activación de P3, 80×80: las features de alta resolución se encienden sobre coches y peatones, no sobre el asfalto. Grad-CAM++ está implementado en `src/gradcam.py`; la interpretación cuantitativa es AP por tamaño y matriz de confusión.”

**Pregunta probable:** “¿Eso es Grad-CAM?” → “No, es un mapa de activación forward (promedio de canales). Grad-CAM++ usa gradientes de la clase objetivo; está implementado, pero la figura que muestro es activación. La diferencia es que Grad-CAM pondera canales por su importancia para una clase concreta.”

### Diapositiva 11 — App (10:50–11:40)
**Di:** “FastAPI sirve un stream MJPEG. El visor tiene un slider de confianza; el frame lleva cajas, clase, confianza, FPS y latencia. Endpoints: `/`, `/stream?conf=`, `/health`. Un comando: `python app/main.py --source 0`. Si no hay cámara, hay frame de error; si no hay detección, el frame sale limpio.”

**Pregunta probable:** “¿Por qué MJPEG y no WebRTC?” → “MJPEG es trivial de servir y compatible con cualquier navegador; WebRTC daría menor latencia y más eficiencia, pero exige señalización y códecs. Para una demo académica, MJPEG es el trade-off correcto.”

### Diapositiva 12 — OOD (11:40–12:20)
**Di:** “50 frames de 61 secuencias no vistas, con 2,424 objetos anotados. mAP@0.5 0.364 y mAP@0.5:0.95 0.204: prácticamente igual que test, 0.366 y 0.205. A umbral 0.25, 1,329 detecciones y confianza media 0.503. Es una muestra pequeña, así que lo presento como *sanity check*, no como benchmark oficial.”

**Pregunta probable:** “¿Eso prueba que generaliza a otra ciudad?” → “No. Es el mismo dominio VisDrone, en China y diurno; prueba estabilidad ante secuencias no vistas, no generalización geográfica. Para eso haría falta un OOD externo con ground truth.”

### Diapositiva 13 — Ética (12:20–13:10)
**Di:** “Cuatro riesgos. Privacidad: no detecto rostros ni matrículas, solo cajas y clase. Sesgo: VisDrone es China, diurno; no está validado en LatAm ni de noche. Uso dual: la misma tecnología sirve para vigilancia; requiere gobernanza y humano en el bucle. Rendición de cuentas: model card, informe ético, código MIT y DPIA antes de desplegar en la UE.”

### Diapositiva 14 — Conclusiones (13:10–13:50)
**Di:** “Tres conclusiones: corre a 345 FPS en 8 GB; la mayor ganancia metodológica es el split sin fuga; el límite es el objeto pequeño. Trabajo futuro: tracking, SAHI/tiling, TensorRT en Jetson y reentrenamiento con datos locales.”

### Diapositiva 15 — Demo y cierre (13:50–14:00)
**Di:** “Demo en vivo con un comando; si falla, el vídeo de respaldo de 120 segundos. Repositorio público y documentos. Gracias, preguntas.”

---

## 3. Coreografía de la demo

### Antes de entrar
```bash
cd ~/proyectos/vision-aerea-movilidad
# 1) modelo presente
ls -lh runs/detect/runs/train/visdrone_yolov8n_full/weights/best.pt
# 2) probar la app 5 minutos antes
python app/main.py --source 0 --port 8000
# 3) abrir http://localhost:8000
```
Si `best.pt` no está en local, usa la variable de entorno:
```bash
MODEL_PATH=/ruta/a/best.pt python app/main.py --source 0
```

### Durante la demo (90 segundos)
1. Abre `http://localhost:8000`.
2. Muestra el stream con cajas y el OSD (FPS, latencia, confianza).
3. Mueve el slider de confianza de 0.25 a 0.60: “menos falsos positivos, menos detecciones”.
4. Bájalo a 0.10: “más recall, más ruido”.
5. Si hay cámara: enfoca una calle o reproduce `demo_video.mp4`.
6. Cierra con `/health`: “cámara conectada, modelo cargado”.

### Plan B
- Si la cámara falla: `python app/main.py --source demo_video.mp4`.
- Si el modelo no carga: reproduce `demo_video.mp4` directamente y explica que es el plan B documentado.
- Si todo falla: muestra `docs/figuras/` y `eval/model/metricas_test.json`; la defensa sigue siendo válida.

---

## 4. Preguntas técnicas y respuestas

### A. Dataset y partición

**1. ¿Por qué VisDrone2019-DET?**
Es un benchmark aéreo con 10 clases de movilidad, 8,619 imágenes y anotaciones densas; permite comparar con literatura y tiene licencia académica. Alternativas como UAVDT tienen menos clases y menos anotaciones.

**2. ¿Cuántas imágenes y clases?**
8,619 imágenes (6,471 train + 548 val + 1,610 test-dev), 10 clases: pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle, bus, motor. 457,066 instancias.

**3. ¿Cómo haces el split por secuencia?**
`src/split.py`: `extract_sequence_id()` toma el prefijo antes del primer `_` (`0000001_02999_d_0000005.jpg` → `0000001`). `build_sequence_groups()` agrupa todas las imágenes de esa secuencia en los tres splits oficiales. `assign_sequences()` ordena por tamaño y asigna cada secuencia al split que más necesita para acercarse a 70/15/15, con `seed=42`. `verify_no_leakage()` intersecta los sets de secuencias y exige intersección vacía.

**4. ¿Cómo garantizas que no hay fuga?**
Dos niveles: (a) el split se construye por secuencia completa, no por imagen; (b) `verify_no_leakage()` calcula `train∩val`, `train∩test`, `val∩test` y falla si alguna no está vacía. El comando `python src/split.py --verify-only` imprime 0/0/0 y `LIMPIO: True`.

**5. ¿Cuál era la fuga del split oficial?**
24 secuencias aparecen en train y val oficiales. Por eso no usamos el split oficial tal cual: inflaría la validación.

**6. ¿Por qué no usas test-dev como test?**
Porque es un repack de train+val con anotaciones, no es ciego. Nuestro test son 101 secuencias disjuntas de todo el dataset; es la única evaluación válida.

**7. ¿Cómo manejas el desbalance?**
No sobremuestreo: con 45:1 el coste no compensa y el problema dominante es la resolución. Uso mosaic 1.0, mixup 0.1, HSV/flip/scale, y reporto AP por clase. Las clases raras (bicycle, awning-tricycle) se declaran como débiles.

**8. ¿Revisaste las etiquetas?**
Sí: 25 imágenes aleatorias (8 train, 9 val, 8 test-dev), 2,017 objetos. 8 issues, todos en clases auxiliares (0/11), 0.40 % global y 0 % en las 10 clases objetivo.

**9. ¿Qué pasa con las clases `ignored` y `others`?**
`convert_visdrone_to_yolo()` descarta `score=0` y categorías fuera de 1–10. No se entrenan ni se evalúan.

**10. ¿Qué es la prueba OOD?**
50 frames de 61 secuencias no vistas, con 2,424 objetos anotados. mAP@0.5 0.364 / mAP@0.5:0.95 0.204, casi idéntico a test (0.366 / 0.205). A umbral 0.25: 1,329 detecciones y confianza media 0.503. Es una muestra pequeña y del mismo dominio VisDrone, así que es un *sanity check*, no un benchmark externo.

### B. Modelo y entrenamiento

**11. ¿Por qué YOLOv8n y no otro?**
One-stage anchor-free, 3.2 M params, 8.7 GFLOPs, 2.9 ms en RTX 4060. Faster R-CNN es two-stage (más latencia); YOLOv8s duplica params; RT-DETR es más pesado. El criterio fue latencia/VRAM para tiempo real en 8 GB.

**12. ¿Qué significa anchor-free?**
No hay anchors predefinidos: la red predice directamente la caja (distribución DFL) y la clase en cada posición de las tres escalas. Menos hiperparámetros y menos cajas duplicadas.

**13. ¿Qué pérdidas usa?**
Tres: box (CIoU), clasificación (BCE) y DFL (Distribution Focal Loss). El `fitness` de validación es mAP@0.5:0.95.

**14. ¿Fine-tuning o desde cero?**
Fine-tuning desde `yolov8n.pt` (COCO). La rúbrica exige entrenamiento propio; fine-tuning con dataset propio cumple.

**15. ¿Cuántas épocas y por qué?**
100, batch 8, 640 px, SGD lr0 0.01, cosine, AMP, seed 42. La curva seguía mejorando; early stopping (patience 20) no se activó.

**16. ¿Por qué batch 8?**
Con batch 16 hay OOM en 8 GB. Batch 8 + AMP usa 3.3 GB y es estable.

**17. ¿Cómo garantizas reproducibilidad?**
`set_seed(42)` fija Python, NumPy, Torch y CUDA; `cudnn.deterministic=True`; el split está congelado en `eval/split.json`; la config está versionada en `configs/yolo.yaml`; `requirements.txt` fija versiones.

**18. ¿Hay sobreajuste?**
No evidente: val loss sigue a train loss y mAP sube hasta la época 100. Aun así, el modelo es pequeño y el dataset es grande; la augmentación y el weight decay ayudan.

**19. ¿Cuánto tarda y en qué hardware?**
≈67 min, RTX 4060 8 GB, 29 GB RAM, ≈40 s/época, 3.3 GB de VRAM pico.

**20. ¿Qué checkpoint usas?**
`best.pt` (época 100), elegido por fitness en validación. `last.pt` y checkpoints cada 10 épocas quedan como respaldo.

### C. Evaluación

**21. ¿Qué es mAP@0.5 y mAP@0.5:0.95?**
mAP@0.5 exige IoU ≥ 0.5; mAP@0.5:0.95 promedia IoU de 0.5 a 0.95 en pasos de 0.05 y penaliza la localización fina. El segundo es el estándar COCO y es más bajo en objetos pequeños.

**22. ¿Por qué reportas precision y recall?**
Porque el coste de los errores no es simétrico: un falso negativo (peatón no detectado) es más grave que un falso positivo en conteo. Precision 0.483 y recall 0.376 en test.

**23. ¿Por qué test > val?**
Secuencias distintas y algo más fáciles; el test nunca se usó para seleccionar. No es fuga: el solapamiento de secuencias es 0. Val 0.339, test 0.366.

**24. ¿Qué clases fallan más?**
bicycle 0.119 y awning-tricycle 0.173 de AP@0.5; people 0.227 y tricycle 0.248. Son las clases raras y/o pequeñas.

**25. ¿Qué pasa con los objetos pequeños?**
AP@0.5:0.95 small 0.100 vs large 0.439. El 60.4 % de las cajas mide < 32² px; a 640 px de entrada, un peatón lejano ocupa pocos píxeles. Es el límite técnico principal.

**26. ¿Cómo se lee la matriz de confusión?**
Filas = etiqueta real, columnas = predicción, normalizada por clase real (sin background). La diagonal es la fracción acertada al umbral de operación. Las confusiones principales son pedestrian↔people y tricycle↔awning-tricycle.

**27. ¿Por qué la diagonal no es igual al recall?**
Porque son umbrales distintos: la matriz se calcula al umbral de operación; el recall reportado es el de máximo F1; los AP integran la curva PR con conf=0.001. No se comparan directamente.

**28. ¿Cómo mediste la latencia?**
`time.perf_counter()` alrededor de `model(frame)`, con warm-up previo y ventana de 30 frames para FPS. 2.9 ms de inferencia GPU (1.7 ms forward + 0.4 pre + 0.8 post). En CPU, 340 ms (2.9 FPS).

**29. ¿Qué es el export ONNX?**
`src/export_onnx.py`: FP16, opset 17, dynamic batch, simplify. Se valida con `onnx.checker`. Latencia ONNX FP16 GPU 2.7 ms; CPU 340 ms. Sirve para desplegar sin PyTorch.

**30. ¿Qué error has tipificado?**
Cinco: (1) FN de objetos pequeños, (2) confusión pedestrian/people, (3) oclusión parcial, (4) objetos en bordes con resolución efectiva menor, (5) iluminación adversa/sombras.

### D. Aplicación y código

**31. ¿Cómo funciona el stream?**
`generate_mjpeg()` lee frame a frame, infiere, dibuja OSD, codifica JPEG y lo emite como `multipart/x-mixed-replace`. El navegador lo muestra en un `<img>`.

**32. ¿Cómo funciona el slider de confianza?**
El HTML cambia `img.src` a `/stream?conf=0.40`; FastAPI valida el query param (`ge=0, le=1`) y `set_conf_threshold()` lo aplica en caliente.

**33. ¿Qué pasa si no hay cámara o no hay detección?**
Si no hay cámara: frame de error con mensaje. Si el stream termina: tras 30 fallos consecutivos, frame de error y cierre. Si no hay detección: frame limpio con OSD. Si la inferencia lanza excepción: se captura y se emite frame de error.

**34. ¿Cómo se calcula el FPS?**
Se guardan timestamps de los últimos frames en una ventana de 1 segundo; FPS = número de frames en la ventana. La latencia es el tiempo de `model(frame)`.

**35. ¿Por qué MJPEG y no WebRTC?**
MJPEG es simple, compatible con cualquier navegador y suficiente para la demo. WebRTC sería más eficiente y con menor latencia, pero requiere señalización, STUN/TURN y códecs. Es una mejora de producción, no del MVP.

**36. ¿Cómo se despliega en producción?**
ONNX/TensorRT en Jetson Orin, servicio systemd, health endpoint, log rotation, métricas Prometheus y blue/green con validación de mAP. En `docs/robustez_y_despliegue.md` está el plan.

**37. ¿Qué pasa con la privacidad?**
No se guardan frames ni se detectan rostros/matrículas; solo cajas y clase. En producción: retención < 24 h, blur de regiones no relevantes y DPIA si se opera en la UE.

**38. ¿Qué harías con dos semanas más?**
Tracking (ByteTrack) para conteo y reducción de FP; SAHI/tiling para objetos pequeños; ampliar el OOD a un dominio externo (otra ciudad/altura) con ground truth; TensorRT en Jetson; reentrenamiento con datos de Guadalajara.

---

## 5. Bloques de código explicados línea por línea

> La defensa incluye una pregunta de código. Estos son los seis bloques con más probabilidad. Practica explicarlos en 60–90 segundos.

### 5.1 `src/split.py` — extraer la secuencia

```python
def extract_sequence_id(filename: str) -> str:
    parts = filename.split('_')
    if len(parts) >= 2 and parts[0].startswith('uav'):
        return parts[0]
    return parts[0]
```

- `split('_')` parte el nombre por guiones bajos.
- El primer segmento es el identificador de secuencia (`0000001`).
- El `if` es un caso heredado para nombres que empiezan por `uav`; en VisDrone el prefijo es numérico, así que el `return parts[0]` es el camino real.
- **Por qué:** agrupar por secuencia evita que frames del mismo vuelo caigan en train y test.

**Si cambias esto:** si devuelves el nombre completo, cada imagen es su propia “secuencia” y vuelve la fuga por frames casi idénticos.

### 5.2 `src/split.py` — asignación balanceada

```python
sequences.sort(key=lambda s: len(seq_to_files[s]), reverse=True)
for seq in sequences:
    seq_images = len(seq_to_files[seq])
    train_need = max(0, target_train - train_count)
    val_need = max(0, target_val - val_count)
    test_need = max(0, target_test - test_count)
    target = max({'train': train_need, 'val': val_need, 'test': test_need},
                 key={'train': train_need, 'val': val_need, 'test': test_need}.get)
```

- Ordena las secuencias de mayor a menor para colocar primero las grandes.
- Calcula cuánto le falta a cada split para su objetivo de imágenes.
- Asigna la secuencia al split con mayor necesidad.
- **Por qué:** mantiene los ratios 70/15/15 aproximados **por número de imágenes**, no por número de secuencias (las secuencias tienen tamaños muy distintos).

**Si cambias el orden:** asignar secuencias pequeñas primero desbalancea los ratios; el split sigue siendo válido (sin fuga) pero menos estratificado.

### 5.3 `src/split.py` — verificación de fuga

```python
train_seqs = set(item['sequence'] for item in split_data['train'])
val_seqs = set(item['sequence'] for item in split_data['val'])
test_seqs = set(item['sequence'] for item in split_data['test'])
train_val = train_seqs & val_seqs
train_test = train_seqs & test_seqs
val_test = val_seqs & test_seqs
return {'clean': len(train_val) == 0 and len(train_test) == 0 and len(val_test) == 0}
```

- Convierte las listas a sets de secuencias.
- La intersección `&` da las secuencias compartidas.
- `clean` es `True` solo si las tres intersecciones están vacías.
- **Por qué:** la verificación es parte del pipeline, no una comprobación manual.

**Si quitas esta función:** el split puede parecer correcto y tener fuga; la métrica de test deja de ser creíble.

### 5.4 `src/train.py` — conversión de anotaciones

```python
x1, y1, w, h = float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])
score, category = float(parts[4]), int(parts[5])
if score == 0 or category < 1 or category > 10:
    continue
class_id = category - 1
x_center = (x1 + w / 2) / img_w
y_center = (y1 + h / 2) / img_h
norm_w = w / img_w
norm_h = h / img_h
```

- VisDrone usa `x1, y1, w, h` absolutos; YOLO usa `cx, cy, w, h` normalizados.
- `score == 0` son regiones ignoradas; `category` fuera de 1–10 se descarta.
- `category - 1` pasa a índice 0-based.
- Se divide por el ancho/alto de la imagen para normalizar.
- **Por qué:** un formato mal convertido entrena el modelo con cajas desplazadas.

**Si cambias `category - 1` por `category`:** todas las clases se desplazan y el modelo aprende etiquetas incorrectas.

### 5.5 `src/train.py` — semilla y entrenamiento

```python
random.seed(seed); np.random.seed(seed)
torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
...
results = model.train(**cfg)
```

- Fija las cuatro fuentes de aleatoriedad.
- `deterministic=True` y `benchmark=False` priorizan reproducibilidad sobre velocidad.
- `model.train(**cfg)` pasa la config validada a Ultralytics.
- **Por qué:** sin semilla, dos entrenamientos dan métricas distintas y la defensa no es reproducible.

**Si pones `benchmark=True`:** ganas velocidad pero pierdes reproducibilidad exacta.

### 5.6 `src/evaluate.py` — métricas

```python
metrics = model.val(data=data_yaml, split=args.split_name, imgsz=args.imgsz,
                    device=args.device, conf=args.conf, iou=args.iou,
                    max_det=902, save_json=True, ...)
results = {"mAP50": float(metrics.box.map50), "mAP50_95": float(metrics.box.map),
           "precision": float(metrics.box.mp), "recall": float(metrics.box.mr)}
```

- `model.val()` corre el validador de Ultralytics sobre el split indicado.
- `conf=0.001` es el umbral bajo para integrar la curva PR (AP); `iou=0.6` para NMS.
- `max_det=902` evita truncar imágenes densas.
- `metrics.box.map50` y `.map` son mAP@0.5 y mAP@0.5:0.95.
- **Por qué:** usar el validador estándar permite comparar con literatura y evita implementar métricas a mano.

**Si subes `conf` a 0.25:** el AP se calcula sobre menos detecciones y baja artificialmente; para AP hay que usar un umbral bajo.

### 5.7 `src/inference/yolo_inference.py` — inferencia y FPS

```python
start = time.perf_counter()
results = self.model(frame, conf=self.conf_threshold, verbose=False)
inference_ms = (time.perf_counter() - start) * 1000
...
now = time.perf_counter()
self._frame_times.append(now)
cutoff = now - 1.0
self._frame_times = [t for t in self._frame_times if t > cutoff]
fps = len(self._frame_times)
```

- Mide solo el forward (no la decodificación de vídeo).
- Guarda timestamps y descarta los de más de 1 segundo.
- FPS = frames en la ventana.
- **Por qué:** el OSD debe mostrar una medida honesta y suavizada, no un pico.

**Si mides antes de `model(frame)` o incluyes el JPEG:** el número baja y deja de ser comparable con la tabla de latencia.

### 5.8 `app/main.py` — generador MJPEG

```python
while True:
    ret, frame = cap.read()
    if not ret:
        consecutive_failures += 1
        if consecutive_failures >= max_failures:
            yield create_error_frame("Stream ended or camera disconnected")
            break
        time.sleep(0.01); continue
    consecutive_failures = 0
    result = inference_engine.infer(frame)
    annotated = inference_engine.draw_osd(result.annotated_frame, result.inference_ms, result.fps)
    _, jpeg = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
    yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " +
           str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg.tobytes() + b"\r\n")
```

- Lee un frame; si falla, cuenta fallos y a los 30 emite error y corta.
- Infiere, dibuja OSD y codifica JPEG al 80 %.
- Emite el frame con el formato `multipart/x-mixed-replace`.
- **Por qué:** el navegador puede consumirlo con un `<img>` sin JavaScript complejo.

**Si quitas el `yield` del boundary:** el navegador no reconoce los frames y el stream se queda en negro.

### 5.9 `src/export_onnx.py` — export

```python
exported_path = model.export(format="onnx", imgsz=args.imgsz, batch=args.batch,
                             device=args.device, simplify=args.simplify,
                             opset=args.opset, dynamic=args.dynamic, half=args.half)
onnx_model = onnx.load(exported_path)
onnx.checker.check_model(onnx_model)
```

- Exporta el grafo ONNX con las opciones dadas.
- `simplify` elimina nodos redundantes; `dynamic` permite batch variable; `half` usa FP16.
- `onnx.checker` valida que el grafo sea legal.
- **Por qué:** ONNX permite desplegar sin PyTorch y medir latencia en CPU/edge.

**Si pones `half=True` en CPU:** algunas CPUs no soportan FP16 y la inferencia falla o es más lenta; para CPU usa FP32.

---

## 6. “¿Qué pasa si cambias…?” (práctica para E3)

| Cambio | Efecto esperado | Fundamento |
|---|---|---|
| `imgsz` 640 → 1280 | Sube AP en objetos pequeños; ~4× cómputo y VRAM; batch baja | Más resolución efectiva por objeto |
| `conf` 0.25 → 0.50 | Menos falsos positivos, menos recall; subconteo | El umbral corta detecciones débiles |
| `conf` 0.25 → 0.10 | Más recall, más ruido | Se aceptan detecciones de baja confianza |
| `batch` 8 → 16 | OOM en 8 GB (observado) | Memoria de activaciones |
| Quitar mosaic | Menos invariancia a escala; baja AP pequeño | Mosaic sintetiza escenas multi-escala |
| Quitar mixup | Menos regularización; riesgo de sobreajuste | Mezcla de imágenes suaviza |
| `epochs` 100 → 50 | Infraentrenamiento; la curva seguía subiendo | mAP aún crecía en ép. 100 |
| Freeze backbone | Entrena más rápido; baja mAP | Menos capacidad de adaptación |
| NMS IoU 0.6 → 0.45 | Suprime más cajas; puede fusionar peatones cercanos | Menos solapamiento permitido |
| Cambiar `seed` | Variación pequeña de métricas | Inicialización y orden de batches |
| Split por imagen en vez de secuencia | Fuga; test inflado | Frames casi idénticos en ambos lados |
| `nano` → `small` | Más params/latencia; posible +mAP (no medido) | Mayor capacidad, menor velocidad |
| FP32 → FP16 | Menos latencia y VRAM; precisión casi igual | Menor ancho de bits |

---

## 7. Mapa de la rúbrica → evidencia

| Clave | Indicador | Evidencia en el repo |
|---|---|---|
| A1 | Repo público + LICENSE + `.gitignore` + tag | GitHub + `LICENSE` + tag `v1.0-final` |
| A3 | Commits técnicos | `git log` (split, train, eval, app) |
| A4 | README completo | `README.md` |
| A5 | Reproducible | `requirements.txt`, `configs/yolo.yaml`, `eval/split.json`, seed 42 |
| A6 | Estructura + notebooks | `src/`, `app/`, `eval/`, `notebooks/01_eda.ipynb`, `docs/` |
| B1 | Selección justificada | `docs/datasheet.md` §1–2 |
| B2 | Datasheet completo | `docs/datasheet.md` |
| B3 | Split sin fuga | `src/split.py`, `eval/split.json`, `--verify-only` |
| B4 | EDA + desbalance | `notebooks/01_eda.ipynb`, `eval/data/class_distribution.json` |
| B5 | Revisión manual ≥20 | `docs/datasheet.md` §6 (25 imágenes) |
| B6 | OOD | `eval/ood_results/metricas_ood.json`, `eval/robustez.ipynb`, `docs/figuras/fig_ood_comparacion.png` |
| B7 | Model card + ética | `MODEL_CARD.md`, `docs/informe_etico.pdf` |
| C1 | Demo en vivo | `python app/main.py --source 0` |
| C2 | FPS/latencia en pantalla | OSD en `src/inference/yolo_inference.py` |
| C3 | Salida visual | cajas + clase + confianza |
| C4 | Casos límite | `generate_mjpeg()`, slider, frame de error |
| C5 | Modelo exportado | `eval/model/visdrone_yolov8n.onnx`, tabla en `docs/robustez_y_despliegue.md` |
| D1 | Métricas adecuadas | `eval/model/metricas_test.json`, matriz de confusión |
| D2 | Curvas | `docs/figuras/fig_curvas_entrenamiento.png`, `runs/visdrone_yolov8n_full_results.csv` |
| D3 | Análisis de errores | `README.md` §5.4, `docs/interpretabilidad.md` |
| E1–E4 | Defensa | esta guía + `docs/defensa.pdf` |

---

## 8. Errores que NO debes cometer

1. **No vendas el OOD como benchmark externo.** Sí tiene mAP (0.364), pero son 50 frames del mismo dominio VisDrone; no prueba generalización geográfica.
2. **No digas que la tabla de arquitecturas está medida.** Es proyectada; solo YOLOv8n está medido.
3. **No digas que el FPS de 345 es end-to-end.** Es inferencia GPU; el stream completo añade decodificación y JPEG.
4. **No digas que la app corre a 10 FPS en CPU.** Corre a 2.9 FPS; el objetivo de 10 FPS se cumple en GPU.
5. **No digas que el modelo se entrenó con datos de Guadalajara.** Se entrenó con VisDrone (China).
6. **No digas que el mapa de la diapositiva 10 es Grad-CAM.** Es un mapa de activación; Grad-CAM++ está implementado aparte.
7. **No digas que el split oficial es correcto.** Tiene 24 secuencias fugadas; el nuestro es el válido.
8. **No prometas detección fiable de peatones lejanos.** El 60 % de las cajas mide < 32 px.
9. **Verifica el nombre y el código de la portada** antes de entregar (ya están capturados: Christhoper Gerardo Tavares Hernandez · 220112077).
10. **No digas “no tiene sesgos”.** Di “tiene sesgo geográfico y de iluminación, documentado”.

---

## 9. Checklist 24 horas antes

- [ ] Editar nombre y código en `docs/defensa.pdf` (portada) y en `README.md` §15.
- [ ] Verificar que `best.pt` está disponible y que la app arranca.
- [ ] Ejecutar `python eval/verify_metrics.py` y confirmar `PASS`.
- [ ] Verificar que `docs/figuras/` contiene las 12 figuras y que `docs/defensa.pdf` abre.
- [ ] Probar la demo con cámara y con `demo_video.mp4`.
- [ ] Descargar `docs/defensa.pdf` y `docs/guia_defensa.md` a una USB.
- [ ] Verificar el tag `v1.0-final` en GitHub y que el repo es público.
- [ ] Verificar que los enlaces del README abren (release de pesos, vídeo, documentos).
- [ ] Ensayar la exposición cronometrada (12 min) al menos una vez.
- [ ] Ensayar la explicación de `split.py`, `train.py` y `app/main.py` en 90 s cada uno.
- [ ] Tener a mano `eval/model/metricas_test.json` por si falla la demo.
- [ ] Cargar el portátil y llevar adaptador HDMI/USB-C.

---

## 10. Frases de cierre

- “El sistema no es perfecto: es un MVP medido, reproducible y con límites declarados.”
- “La decisión más importante no fue el modelo, fue separar por secuencia para que la métrica fuera honesta.”
- “El siguiente paso no es un modelo más grande, es tracking y resolución para objetos pequeños.”
- “Gracias. ¿Qué parte quieren que profundice?”
