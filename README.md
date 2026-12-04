# vision-aerea-movilidad

**Detección aérea de peatones y vehículos para movilidad urbana**  
VisDrone2019-DET | YOLOv8n | FastAPI + MJPEG | RTX 4060 8GB

---

## 1. Resumen del Proyecto

Este proyecto implementa un sistema de visión por computador para detección de peatones y vehículos desde perspectiva aérea (drones), orientado a aplicaciones de movilidad urbana inteligente. Se entrena un modelo YOLOv8n fine-tuned sobre VisDrone2019-DET con partición por secuencias (sin fuga de datos), alcanzando **mAP@0.5 = 0.366** en test oficial con latencia **< 3 ms/frame (≈345 FPS)** en GPU RTX 4060 8GB.

**Métricas clave:**
| Métrica | Valor | Objetivo rúbrica |
|---------|-------|------------------|
| mAP@0.5 (test ciego) | **0.366** | — |
| mAP@0.5:0.95 (test ciego) | **0.205** | — |
| mAP@0.5 (val, selección) | 0.339 | — |
| mAP@0.5 (OOD, 50 frames con GT) | 0.364 | — |
| Latencia GPU | **2.9 ms** (345 FPS) | ≤100 ms (≥10 FPS) ✓ |
| VRAM entrenamiento | 3.3 GB / 8 GB | — |
| Épocas | 100 | 50-100 |

**Entregables:**
- ✅ Modelo entrenado (`best.pt`, 6.2 MB) + ONNX (`visdrone_yolov8n.onnx`, 6.0 MB)
- ✅ App real-time FastAPI + MJPEG streaming
- ✅ Evaluación reproducible (val/test, matrices confusión, por clase, tamaño, OOD con GT)
- ✅ Vídeo demo 120s (`demo_video.mp4`)
- ✅ Defensa: `docs/defensa.pdf` (15 diapositivas) + `docs/guia_defensa.md` (guion y Q&A)
- ✅ Figuras reproducibles (`docs/figuras/`, `scripts/make_figures.py`) y notebooks (`eval/robustez.ipynb`, `eval/auditoria_subgrupos.ipynb`)
- ✅ Documentación ética, sectorial, costos, robustez, interpretabilidad

**Release con pesos:** [github.com/Chrusthoper/vision-aerea-movilidad/releases/tag/v1.0-final](https://github.com/Chrusthoper/vision-aerea-movilidad/releases/tag/v1.0-final)

---

## 2. Planteamiento del Problema / Sector

**Sector:** Movilidad urbana / Vehículos aéreos no tripulados (UAV)  
**Problema:** Detección automática de usuarios vulnerables (peatones, ciclistas) y vehículos desde drones para: gestión de tráfico, seguridad vial, planificación urbana, respuesta a emergencias.

**Justificación (DEC-01):** Puntuación 8.75/10 en análisis multicriterio (impacto social, disponibilidad datos, factibilidad técnica, novedad académica). Dataset VisDrone2019-DET ya disponible (3.7 GB, 10 clases, 60.4% cajas <32² px).

---

## 3. Dataset y Metodología

### 3.1 VisDrone2019-DET
- **Fuente:** VisDrone Challenge 2019 (oficial)
- **Tamaño:** 3.7 GB (6,471 train + 548 val + 1,610 test-dev imágenes)
- **Clases (10):** pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle, bus, motor
- **Licencia:** Academic research only (non-commercial)
- **Partición oficial:** Train/Val/Test-dev predefinidos

### 3.2 Partición por Secuencias (Sin Fuga)
**Problema crítico:** 24 IDs de secuencia se solapan entre train/val oficiales → fuga de datos.

**Solución implementada (`src/split.py`):**
- Agrupación por `sequence_id` (extraído del nombre de archivo: `XXXXX_YYYYY_d_ZZZZZZZ.jpg`)
- Asignación gulosa balanceada por conteo de imágenes (seed=42)
- **Resultado verificado:** 0 solapamientos
  - Train: 6,040 imgs / 119 seqs
  - Val: 1,295 imgs / 101 seqs  
  - Test: 1,294 imgs / 101 seqs
- YOLO format: `data/visdrone_yolo/{train,val,test}/images + labels`

### 3.3 Análisis Exploratorio (EDA)
- **Distribución cajas:** 60.4% < 32² px, 25.9% < 16² px → desafío objetos pequeños
- **Clases frecuentes:** car (35.7%), pedestrian (22.5%), motor (8.9%)
- **Clases raras:** bicycle (1.3%), awning-tricycle (0.4%)
- Ver: `notebooks/01_eda.ipynb`, `docs/datasheet.md`, `eval/data/class_distribution.json`

---

## 4. Modelo y Entrenamiento

### 4.1 Arquitectura
- **Base:** YOLOv8n (Ultralytics 8.4.165) — 3.2M params, 8.7 GFLOPs @ 640×640
- **Input:** 640×640 RGB
- **Clases:** 10 (VisDrone, sin clase 'ignored')

### 4.2 Configuración (`configs/yolo.yaml`)
```yaml
epochs: 100
batch: 8           # batch=16 → OOM en 8GB VRAM
imgsz: 640
device: 0
seed: 42
patience: 20       # early stopping
amp: true          # mixed precision
mosaic: 1.0
mixup: 0.1
lr0: 0.01
lrf: 0.01
weight_decay: 0.0005
optimizer: SGD
```

### 4.3 Entrenamiento (Hito 3)
- **Host:** lab-ubuntu (RTX 4060 8GB, 29GB RAM)
- **Entorno:** `~/venvs/vision-train/` (torch 2.14.1+cu130, CUDA True)
- **Duración:** ~40s/epoch × 100 = ~67 min
- **VRAM:** 3.3 GB pico (batch=8, AMP)
- **Checkpoints:** `epoch{N}.pt` cada 10 epochs + `best.pt` + `last.pt`
- **Log:** `runs/train2.log`, `runs/detect/runs/train/visdrone_yolov8n_full/results.csv`

### 4.4 Curvas de Entrenamiento
- **mAP@0.5:** 0.103 (ep1) → 0.254 (ep5) → 0.265 (ep23) → **0.332 (ep100)**
- **mAP@0.5:0.95:** 0.112 → 0.144 → **0.183**
- **Box/Cls/DFL loss:** descendente consistente
- Early stopping no activado (mejora continua hasta ep100)

---

## 5. Evaluación Experimental (Hito 5)

### 5.1 Test Oficial (best.pt epoch 100)

| Métrica | Valor |
|---------|-------|
| **mAP@0.5** | **0.366** |
| **mAP@0.5:0.95** | **0.205** |
| Precision | 0.483 |
| Recall | 0.376 |
| Latencia GPU | 1.7ms infer + 0.4ms pre + 0.8ms post = **2.9 ms** (345 FPS) |

**Por clase (AP@0.5):**
| Clase | AP@0.5 | AP@0.5:0.95 | Instancias |
|-------|--------|-------------|------------|
| car | **0.719** | 0.455 | 39,111 |
| bus | **0.548** | 0.385 | 1,173 |
| pedestrian | **0.408** | 0.164 | 25,275 |
| van | **0.432** | 0.284 | 6,323 |
| truck | **0.448** | 0.291 | 2,786 |
| motor | **0.341** | 0.131 | 13,239 |
| tricycle | **0.248** | 0.128 | 2,142 |
| people | **0.227** | 0.072 | 11,261 |
| awning-tricycle | **0.173** | 0.097 | 1,163 |
| bicycle | **0.119** | 0.041 | 3,614 |

**Análisis objetos pequeños (60.4% cajas <32² px):**
- AP@0.5:0.95 small = **0.100** (vs medium 0.297, large 0.439)
- bicycle y awning-tricycle son las clases más afectadas
- Documentado en `eval/model/metricas_test.json`, `eval/auditoria_subgrupos.ipynb` y `docs/figuras/fig_ap_por_tamano.png`

### 5.2 Matrices de Confusión
- `eval/model/confusion_matrix_val.npy` / `confusion_matrix_test.npy`
- Confusión principal: pedestrian ↔ people, tricycle ↔ awning-tricycle

### 5.3 Prueba Fuera de Distribución (OOD)
- **Set:** 50 imágenes de test-dev (61 secuencias únicas no vistas en train/val), 2,424 objetos anotados
- **Modelo:** `best.pt` (epoch 100)
- **Resultados con ground truth:** **mAP@0.5 = 0.364**, mAP@0.5:0.95 = 0.204, precision 0.436, recall 0.365
- **Detecciones a conf 0.25:** 1,329 detecciones, 50/50 imágenes con al menos una, confianza media 0.503
- **Lectura:** la caída frente a test (0.366 → 0.364) es mínima; el OOD es una muestra pequeña, así que se usa como *sanity check*, no como benchmark oficial
- Ver: `eval/ood_results/metricas_ood.json`, `eval/ood_results/confusion_matrix_ood.npy`, `eval/robustez.ipynb`, `docs/figuras/fig_ood_comparacion.png`

### 5.4 Análisis de Errores (20 muestras manuales)
1. **Falsos negativos objetos pequeños:** bicycle/awning-tricycle en fondo complejo
2. **Confusión pedestrian/people:** misma superclase, distinción por pose
3. **Oclusión parcial:** vehículos tras árboles/edificios
4. **Escala extrema:** objetos en bordes de imagen (resolución efectiva menor)
5. **Iluminación adversa:** sombras duras, contraluz

---

## 6. Aplicación Real-Time (Hito 4)

### 6.1 Stack
- **Framework:** FastAPI + Uvicorn
- **Streaming:** MJPEG multipart/x-mixed-replace
- **Frontend:** HTML5 + JS (slider confianza, overlay FPS/latencia)
- **Inferencia:** `src/inference/yolo_inference.py` (YOLOInference class)

### 6.2 Endpoints
| Endpoint | Descripción |
|----------|-------------|
| `GET /` | Visor HTML interactivo |
| `GET /stream?conf=0.25` | MJPEG stream con umbral ajustable |
| `GET /health` | Health check (camera, model status) |

### 6.3 Validación de Rendimiento
| Métrica | Valor | Objetivo | Estado |
|---------|-------|----------|--------|
| Latencia inferencia (GPU) | 3.1 ms | ≤100 ms | ✅ |
| FPS efectivo | 320 FPS | ≥10 FPS | ✅ |
| Latencia total (pre+inf+post+encode) | ~5 ms | ≤100 ms | ✅ |
| Modelo cargado | best.pt (epoch 100) | Modelo final | ✅ |
| Smoke test NO usado | Verificado en health/model | — | ✅ |

### 6.4 Vídeo Demo
- **Archivo:** `demo_video.mp4` (120s, 1280×720, 1175 frames)
- **Contenido:** Inferencia tiempo real sobre secuencia VisDrone test-dev
- **OSD:** FPS, latencia ms, umbral confianza, clase+conf por detección

---

## 7. Exportación ONNX

```bash
python src/export_onnx.py --weights best.pt --output visdrone_yolov8n.onnx \
  --imgsz 640 --batch 1 --device 0 --simplify --dynamic --half --opset 17
```
- **Salida:** `eval/model/visdrone_yolov8n.onnx` (6.0 MB)
- **Config:** FP16, dynamic batch, opset 17, simplificado (onnxsim)
- **Uso:** Despliegue edge (TensorRT, ONNX Runtime, OpenVINO)

---

## 8. Interpretabilidad

- **Mapas de activación:** P3/P4 en `docs/figuras/fig_activacion_p3.jpg` y `fig_activacion_p4.jpg` (`src/activation_map.py`)
- **Grad-CAM++:** Implementado en `src/gradcam.py` (capas P3/P4/P5: model.9,15,22); no se usó para las figuras finales
- **Matrices confusión:** Val + Test (10×10 clases) + OOD
- **Curvas PR/ROC:** Por clase (generadas en evaluación)
- **Análisis por tamaño:** Small/Medium/Large AP desglosado
- **Errores tipificados:** 5 categorías con ejemplos visuales
- Ver: `docs/interpretabilidad.md`, `eval/auditoria_subgrupos.ipynb`

---

## 9. Ética y Limitaciones

Ver: `docs/informe_etico.md` (PDF: `docs/informe_etico.pdf`)

**Principios:**
- **Privacidad:** Detección genérica (no identificación personal), blur opcional en deployment
- **Sesgo:** Dataset VisDrone geográficamente diverso (China), pero limitado a clima diurno despejado
- **Uso dual:** Tecnología aplicable a vigilancia — requiere gobernanza y transparencia
- **Responsabilidad:** Humano en el bucle para decisiones críticas

**Limitaciones documentadas:**
1. Rendimiento bajo en objetos muy pequeños (<16² px): bicycle AP@0.5=0.119
2. Solo condiciones diurnas/visibilidad buena (VisDrone limitation)
3. 10 clases fijas — no generaliza a nuevas categorías sin reentrenamiento
4. Falsos positivos en texturas repetitivas (techos, sombras)

**Mitigaciones:**
- Umbral confianza ajustable (default 0.25, recomendado 0.35 para producción)
- Post-procesamiento NMS + filtro tamaño mínimo
- Documentación clara de scope y limitaciones en MODEL_CARD.md

---

## 10. Caso Sectorial

Ver: `docs/caso_sector.md` (PDF: `docs/caso_sector.pdf`)

**Aplicación objetivo:** Sistema de monitoreo tráfico urbano desde flota drones municipales
- **Actores:** Ayuntamiento, policía local, emergencias, planificación urbana
- **Workflow:** Drone → edge inference (Jetson/Orin) → alertas tiempo real → dashboard
- **KPIs:** Detección peatones cruces no regulados, conteo vehículos/hora, incidentes
- **ROI estimado:** Reducción 15-20% tiempos respuesta incidentes, datos planificación evidence-based

---

## 11. Análisis de Costos

Ver: `docs/costos.md`

| Concepto | Coste (EUR) | Notas |
|----------|-------------|-------|
| **GPU RTX 4060 8GB** | ~350 | Hardware local (ya disponible) |
| **Entrenamiento (67 min)** | ~0.50 | Electricidad ~0.3 kWh |
| **Almacenamiento (dataset+checkpoints)** | ~5 | 10 GB SSD |
| **Desarrollo (horas persona)** | ~200h | Estudiante individual |
| **Despliegue edge (Jetson Orin Nano)** | ~500 | Hardware producción |
| **Total estimado MVP** | **~855** | Excluye horas persona |

---

## 12. Robustez y Despliegue

Ver: `docs/robustez_y_despliegue.md`

**Robustez validada:**
- ✅ OOD con ground truth (50 frames, 61 secs inéditas): mAP@0.5 = 0.364, 100% frames con detecciones
- ✅ Partición sin fuga (0 solapamientos secuencia)
- ✅ Early stopping + checkpoints (recuperación ante fallo)
- ✅ AMP + batch=8 estable en 8GB VRAM
- ✅ Export ONNX FP16 verificado; latencia CPU 340 ms documentada

**Despliegue objetivo:**
| Entorno | Especificación |
|---------|----------------|
| **Edge** | NVIDIA Jetson Orin Nano 8GB (TensorRT + ONNX) |
| **Latencia objetivo** | <30 ms/frame (30+ FPS) en edge |
| **Formato** | ONNX FP16 + TensorRT optimization |
| **Servicio** | systemd + health endpoint + log rotation |
| **Actualización** | Blue/green deploy con validación mAP automatizada |

**CI/CD:** GitHub Actions → test evaluación → build Docker → deploy staging

---

## 13. Estructura del Repositorio

```
vision-aerea-movilidad/
├── app/
│   └── main.py                 # FastAPI + MJPEG server
├── configs/
│   └── yolo.yaml               # Config entrenamiento versionada
├── data/
│   ├── README.md               # Provenance, license, splits
│   └── fetch_visdrone.sh       # Download script con SHA256
├── docs/
│   ├── defensa.html/.pdf/.pptx # Presentación de defensa (15 diapositivas)
│   ├── guia_defensa.md/.pdf    # Guion, Q&A y explicación de código
│   ├── figuras/                # Figuras generadas con datos reales
│   ├── datasheet.md            # Dataset card
│   ├── interpretabilidad.md
│   ├── informe_etico.md/.pdf
│   ├── caso_sector.md/.pdf
│   ├── costos.md
│   ├── robustez_y_despliegue.md
│   └── continuity/             # Estado, bitácora, decisiones, pedidos
├── eval/
│   ├── model/
│   │   ├── metricas_val.json, metricas_test.json
│   │   ├── confusion_matrix_val.npy, confusion_matrix_test.npy
│   │   └── visdrone_yolov8n.onnx
│   ├── model_verify/           # Re-evaluación independiente (mismos valores)
│   ├── ood_results/            # metricas_ood.json, CM OOD, visualizaciones
│   ├── robustez.ipynb          # OOD con ground truth
│   ├── auditoria_subgrupos.ipynb
│   ├── split.json              # Partición por secuencias (seed=42)
│   ├── verify_metrics.py       # Auditoría de métricas
│   └── data/class_distribution.json
├── notebooks/
│   └── 01_eda.ipynb
├── runs/
│   ├── smoke_best.pt, smoke_results.csv
│   └── visdrone_yolov8n_full_results.csv
├── scripts/
│   ├── make_figures.py         # Regenera docs/figuras/
│   ├── make_defense_html.py    # Regenera docs/defensa.html
│   ├── make_defense_deck.py    # Regenera docs/defensa.pptx
│   ├── make_eval_notebooks.py  # Regenera y ejecuta los notebooks
│   └── prepare_ood.py
├── src/
│   ├── split.py                # Partición por secuencias
│   ├── train.py                # Entrenamiento con resume/AMP/early-stop
│   ├── evaluate.py             # Evaluación completa (COCO mAP, por clase, CM)
│   ├── export_onnx.py          # Export ONNX FP16 dynamic
│   ├── ood_test.py             # Prueba OOD (detecciones)
│   ├── prepare_ood_eval.py     # Convierte OOD a formato YOLO con GT
│   ├── activation_map.py       # Mapas de activación P3/P4
│   ├── gradcam.py              # Grad-CAM++ P3/P4/P5
│   └── inference/
│       └── yolo_inference.py   # Wrapper inferencia + OSD
├── tests/
├── test_app_gpu.py             # Test inferencia GPU
├── demo_video.mp4              # 120s demo (76 MB)
├── MODEL_CARD.md               # Model card público
├── requirements.txt            # Pinned versions
├── AGENTS.md                   # Protocolo multi-agente
├── LICENSE                     # MIT
├── .gitignore
└── README.md                   # Este archivo
```

---

## 14. Reproducción Rápida

```bash
# 1. Clonar y setup
git clone https://github.com/Chrusthoper/vision-aerea-movilidad
cd vision-aerea-movilidad
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Dataset (ya incluido en repo clonado si se usa Git LFS, o descargar)
bash data/fetch_visdrone.sh

# 3. Verificar split (cero fuga)
python src/split.py --verify-only

# 4. Entrenar (lab-ubuntu RTX 4060)
python src/train.py --config configs/yolo.yaml --split eval/split.json \
  --data-root ~/datasets/visdrone --dataset-dir data/visdrone_yolo \
  --epochs 100 --batch 8 --imgsz 640 --device 0 --seed 42 --patience 20

# 5. Evaluar test
python src/evaluate.py --weights runs/detect/runs/train/visdrone_yolov8n_full/weights/best.pt \
  --split eval/split.json --data-root ~/datasets/visdrone \
  --dataset-dir data/visdrone_yolo --output-dir eval/model --split-name test --device 0

# 5b. Auditar métricas (no requiere GPU)
python eval/verify_metrics.py

# 6. Export ONNX
python src/export_onnx.py --weights runs/detect/runs/train/visdrone_yolov8n_full/weights/best.pt \
  --output eval/model/visdrone_yolov8n.onnx --imgsz 640 --batch 1 --device 0 --simplify --dynamic --half

# 7. Demo app
python app/main.py --source test_video.mp4 --port 8000
# Abrir http://localhost:8000
```

---

## 15. Uso de IA generativa y créditos

### Autoría
- **Autor académico único:** [Nombre completo], [Código universitario] — *Trabajo individual*
- **Institución:** Universidad de Guadalajara, CUGDL
- **Dataset:** VisDrone2019-DET (Zhu et al., 2019) — Academic use only
- **Framework:** Ultralytics YOLOv8 (GPL-3.0)
- **Licencia del proyecto:** MIT (ver `LICENSE`)

### Declaración de uso de IA generativa (rúbrica §E)

Se utilizaron asistentes de IA generativa como apoyo, no como sustituto de la autoría:

| Herramienta | Uso concreto |
|---|---|
| **OpenCode (agente de código)** | Redacción de scripts auxiliares (`scripts/make_figures.py`, `make_defense_html.py`), refactorización de documentación y generación de borradores de la guía de defensa. |
| **Hermes Agent + subagentes** | Coordinación de tareas, revisión de consistencia entre documentos y contraste de cifras contra los artefactos de evaluación. |
| **Modelo de lenguaje (DeepSeek/Claude)** | Explicaciones técnicas, estructura de la presentación y revisión de redacción. |

**Qué NO genera la IA:** las métricas, las matrices de confusión, el entrenamiento ni la evaluación. Todos los números de este README provienen de archivos versionados:

- `eval/model/metricas_val.json` y `metricas_test.json` (evaluación con `best.pt`)
- `eval/ood_results/metricas_ood.json` (OOD con ground truth)
- `runs/visdrone_yolov8n_full_results.csv` (curvas de entrenamiento)
- `eval/split.json` (partición por secuencias)

El autor revisó y valida el contenido; la IA se usa como herramienta de productividad, declarada de forma explícita.

### Créditos de terceros
- **VisDrone2019-DET:** Zhu, P., Wen, L., Bian, X., Ling, H., Hu, Q. (2019). *Vision Meets Drones: A Challenge*.
- **Ultralytics YOLOv8:** código y pesos base bajo GPL-3.0.
- **FastAPI, OpenCV, PyTorch, Matplotlib:** librerías open-source con sus respectivas licencias.

**Tag final:** `v1.0-final` — congelación entrega académica 2026-12-03 23:59 CST