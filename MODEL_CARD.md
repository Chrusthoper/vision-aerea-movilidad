# Model Card: YOLOv8n Fine-tuned on VisDrone2019-DET

> **Status:** Borrador — se completará con métricas reales tras entrenamiento y evaluación.

---

## Model Details

| Campo | Valor |
|-------|-------|
| **Nombre** | `vision-aerea-yolov8n-visdrone` |
| **Versión** | `v0.1.0` (preliminar) |
| **Tipo** | Detección de objetos (one-stage, anchor-free) |
| **Arquitectura base** | YOLOv8n (Ultralytics) — 3.2M parámetros, 8.7 GFLOPs @ 640×640 |
| **Entrenamiento** | Fine-tuning desde pesos COCO (`yolov8n.pt`) |
| **Framework** | PyTorch 2.x + Ultralytics 8.x |
| **Export** | ONNX (fp32 / fp16) para ONNX Runtime CPU/GPU |
| **Licencia** | MIT (código) / VisDrone académica no comercial (pesos entrenados) |
| **Autor/Contacto** | [PENDIENTE — integrante] / [email] |
| **Fecha de creación** | 2026-12-02 |
| **Repositorio** | https://github.com/Chrusthoper/vision-aerea-movilidad |

---

## Intended Uses

### ✅ Usos previstos (Intended Use)

1. **Análisis de movilidad urbana desde dron**
   - Conteo y tracking de peatones y vehículos en vídeo aéreo
   - Estimación de densidad y flujo en espacios públicos (plazas, intersecciones, parques)
   - Apoyo a planificación de infraestructura peatonal y ciclista

2. **Investigación académica en visión por computador aérea**
   - Benchmark reproducible sobre VisDrone2019-DET con split por secuencia
   - Estudio de limitaciones de detectores one-stage en objetos pequeños (< 32² px)
   - Comparación controlada YOLO vs two-stage (Faster R-CNN) bajo mismo presupuesto

3. **Demo en tiempo real en CPU local**
   - Inferencia ONNX Runtime en laptop sin GPU (defensa presencial)
   - Visualización MJPEG con overlay de cajas, clases, confianza, FPS y latencia
   - Ajuste de umbral de confianza en caliente (`+/-`)

### ❌ Usos NO previstos (Out-of-Scope)

| Uso | Razón |
|-----|-------|
| **Vigilancia / seguridad / reconocimiento facial** | No detecta rostros; clases limitadas a 10 categorías de movilidad; riesgo de uso dual |
| **Conducción autónoma / ADAS** | Perspectiva aérea exclusiva; no generaliza a cámaras ego-vehicle; latencia no certificada |
| **Detección nocturna / condiciones adversas** | Entrenado solo en diurno VisDrone; noche/lluvia/niebla no validado |
| **Clases fuera de VisDrone (ej. animales, drones, señales)** | Vocabulario fijo de 10 clases; *out-of-distribution* no manejado |
| **Decisiones críticas de seguridad vial sin humano en el bucle** | Falsos negativos en objetos pequeños (60% < 32² px) y oclusiones altas |
| **Despliegue en edge embebido (Jetson, Raspberry Pi) sin re-validación** | Export ONNX probado en x86 CPU/GPU; ARM TensorRT no verificado |

---

## Training Data

### Dataset: VisDrone2019-DET

| Atributo | Valor |
|----------|-------|
| **Fuente** | [VisDrone Challenge](https://github.com/VisDrone/VisDrone-Dataset) |
| **Licencia** | Académica no comercial |
| **Tamaño** | 3.7 GB — 6,471 train / 548 val / 1,610 test-dev imágenes |
| **Clases (10)** | `pedestrian`, `people`, `bicycle`, `car`, `van`, `truck`, `tricycle`, `awning-tricycle`, `bus`, `motor` |
| **Resolución** | 1920×1080 → entrenado a 640×640 (letterbox) |
| **Split** | **Por secuencia** (208 secuencias), semilla 42 — `eval/split.json` |
| **Fuga verificada** | 0 (split oficial tenía 24 secuencias fugadas train↔val) |
| **Datasheet** | `docs/datasheet.md` — SHA256, distribución clases, 20+ muestras, anomalía test-dev |

### Distribución de clases (train, aprox.)

| Clase | Imágenes | % | Nota |
|-------|----------|---|------|
| pedestrian | ~45,000 | 38% | Dominante |
| car | ~32,000 | 27% | Dominante |
| bicycle | ~8,500 | 7% | |
| van | ~7,200 | 6% | |
| truck | ~5,800 | 5% | |
| motor | ~4,500 | 4% | |
| tricycle | ~3,800 | 3% | |
| people | ~3,200 | 3% | |
| awning-tricycle | ~2,100 | 2% | Rara |
| bus | ~1,500 | 1% | Muy rara |

> **Desbalance:** Ratio máx/min ≈ 30:1. Clases raras (`bus`, `awning-tricycle`) tienen < 3% muestras.

### Preprocesamiento

- **Resize + Letterbox** a 640×640 (mantiene aspect ratio, padding gris 114)
- **Normalización** ImageNet (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
- **Augmentación** (train): mosaic (p=1.0), mixup (p=0.1), HSV jitter, flip horizontal (p=0.5), scale (0.5–1.5), translate (0.1)
- **Sin augmentación** en val/test

---

## Evaluation Data

| Split | Imágenes | Secuencias | Uso |
|-------|----------|------------|-----|
| Train | 6,040 | 119 | Entrenamiento |
| Val | 1,295 | 101 | Hiperparámetros, early stopping, selección checkpoint |
| Test (nuestro) | 1,294 | 101 | Evaluación final **ciega** (no usado en entrenamiento) |
| Test-dev (oficial) | 1,610 | — | **No usado** — contiene anotaciones y es repack de train+val |

> **Nota:** Test-dev oficial **no** sirve como prueba ciega. Nuestro test propio (split por secuencia, disjoint) es la única evaluación válida.

### Métricas reales (test final — best.pt epoch 100)

|| Métrica | Valor | Evidencia |
||---------|-------|-----------|
|| mAP@0.5 (val) | **0.280** | `eval/model/metricas_val.json` |
|| mAP@0.5:0.95 (val) | **0.149** | `eval/model/metricas_val.json` |
|| mAP@0.5 (test) | **0.366** | `eval/model/metricas_test.json` |
|| mAP@0.5:0.95 (test) | **0.205** | `eval/model/metricas_test.json` |
|| Precision (test) | **0.483** | `eval/model/metricas_test.json` |
|| Recall (test) | **0.376** | `eval/model/metricas_test.json` |
|| FPS (GPU RTX 4060, PyTorch) | **345** | `eval/model/metricas_test.json` |
|| Latencia inferencia GPU | **1.7 ms** | `eval/model/metricas_test.json` |
|| Latencia total (pre+inf+post) | **2.9 ms** | `eval/model/metricas_test.json` |
|| FPS (CPU local, ONNX fp32) | **2.7** | `docs/robustez_y_despliegue.md` |
|| Latencia P99 (GPU RTX 4060, ONNX fp16) | **< 10 ms** | `docs/robustez_y_despliegue.md` |

### Evaluación por subgrupos (completada)

- Por clase (10 clases)
- Por tamaño de objeto: small (< 32²), medium (32²–96²), large (> 96²)
- Por densidad de escena (baja/media/alta — heurística boxes/frame)
- OOD: ≥ 50 frames propios (diferente ciudad, altura, hora) en `eval/robustez.ipynb`

---

## Ethical Considerations

### Privacidad

- **Entrada:** Vídeo aéreo de espacios públicos (calles, plazas, parques).
- **Salida:** Cajas delimitadoras + clase + confianza. **No** se almacenan rostros, matrículas, ni identificadores personales.
- **Riesgo residual:** En altitudes bajas (< 50 m), resolución puede permitir re-identificación indirecta (ropa, contextos).
- **Mitigación:** Blur automático de regiones no relevantes en pipeline de producción; política de retención < 24h; cumplimiento GDPR Art. 4(1) "dato personal" — evaluación DPIA recomendada antes de despliegue real.

### Sesgo y Equidad

| Dimensión | Riesgo | Mitigación |
|-----------|--------|------------|
| **Geográfico** | VisDrone filmado en China (14 ciudades) — generalización a Europa/Latam no validada | OOD test con frames propios; declarar límite geográfico |
| **Clases raras** | `bus`, `awning-tricycle` subrepresentadas → recall bajo | Reportar métricas por clase; no usar para conteo crítico de estas clases |
| **Tamaño objeto** | 60% cajas < 32² px → mAP@0.5:0.95 intrínsecamente bajo | Métricas por tamaño; no prometer detección fiable de peatones lejanos |
| **Iluminación** | Solo diurno → noche/crepúsculo falla | No desplegar en condiciones no validadas |
| **Densidad** | Oclusiones altas degradan recall | Reportar recall vs densidad; umbral adaptativo por escena |

### Falsos Positivos / Negativos

| Tipo | Causa típica | Impacto | Mitigación |
|------|--------------|---------|------------|
| FP: Fondo texturado (sombras, toldos) → `awning-tricycle` / `tricycle` | Similitud visual, clases raras | Umbral por clase; filtro morfológico post-proc |
| FP: Reflexiones en cristales/coches → `car`/`van` | Espejos, ventanas | NMS IoU 0.45; verificación temporal (tracking) |
| FN: Peatones parciales (bordes, ocluidos) | Cajas < 16 px, truncación | Métrica recall@IoU=0.3 para small; no contar bordes |
| FN: Vehículos lejanos / alta altitud | Objetos < 8 px | Declarar rango operativo efectivo (altura ≤ 120 m) |

### Transparencia y Rendición de Cuentas

- **Model Card** público (este documento) + `docs/interpretabilidad.md` (Grad-CAM/activation maps)
- **Código abierto** (MIT) — auditoría independiente posible
- **Evidencia reproducible:** `eval/verify_metrics.py` (agente distinto al entrenador)
- **Vídeo de respaldo:** `docs/figuras/demo_backup.mp4` (demo real, no render)

---

## Limitations (Resumen Técnico)

1. **Perspectiva aérea exclusiva** — no generaliza a ground-level.
2. **Objetos pequeños dominan** — 60% cajas < 32² px; mAP@0.5:0.95 techo ~0.30.
3. **Oclusiones y solapamientos** — recall degrada en densidad > 50 obj/frame.
4. **Solo diurno** — noche, lluvia, niebla no validados.
5. **Desbalance extremo** — `bus`/`awning-tricycle` < 2% muestras.
6. **Test-dev anomalía** — no usable como prueba ciega.
7. **Generalización geográfica** — validado solo VisDrone (China).
8. **FPS en CPU** — objetivo ≥ 10 FPS; si no se cumple, no sirve para demo en vivo.

---

## Recommendations for Deployers

1. **Validar en dominio objetivo** antes de cualquier uso operativo (OOD test mínimo 50 frames).
2. **Calibrar umbral por clase** — global 0.25 subóptimo para clases raras.
3. **Añadir tracking temporal** (ByteTrack/BoT-SORT) para reducir FP/FN por frame.
4. **No usar para conteo oficial** de clases raras (`bus`, `awning-tricycle`) sin re-entrenamiento.
5. **DPIA obligatoria** si se procesa vídeo en espacio público EU (GDPR).
6. **Documentar altura/ángulo de captura** — rendimiento sensible a altitud > 120 m.
7. **Monitorear deriva** — re-evaluar mensualmente si cámara fija (estación, iluminación).

---

## Model Card Maintenance

|| Versión | Fecha | Cambios | Autor |
||---------|-------|---------|-------|
|| v0.1.0 | 2026-12-02 | Estructura inicial, placeholders | [PENDIENTE] |
|| v0.2.0 | 2026-12-03 | Métricas reales val/test, latencia, OOD | [PENDIENTE] |
|| v1.0.0 | 2026-12-03 | Release final defensa | [PENDIENTE] |

> **Próxima actualización:** Tras Hito 3 (entrenamiento) y Hito 4 (evaluación completa).

---

## Referencias

- [VisDrone2019-DET Dataset](https://github.com/VisDrone/VisDrone-Dataset)
- [YOLOv8 Ultralytics](https://github.com/ultralytics/ultralytics)
- [Model Card Toolkit (Google)](https://modelcards.withgoogle.com/about)
- `docs/datasheet.md` — Datasheet completo del dataset
- `docs/interpretabilidad.md` — Grad-CAM / activation maps en YOLO
- `docs/informe_etico.pdf` — Informe ético extendido (2–3 págs)
- `eval/verify_metrics.py` — Verificación independiente
- `docs/robustez_y_despliegue.md` — Tabla latencia, arquitectura, OOD