# ESTADO_ACTUAL.md — Estado del proyecto al cierre de fase

**Última actualización:** 2026-12-04 06:00 CST
**Fase actual:** ENTREGA FINAL — documentación de defensa y artefactos verificados
**Próximo hito:** Defensa oral (12 min + 8 min Q&A)
**Deadline:** 2026-12-03 23:59 CST (entrega) — defensa posterior

---

## Hitos completados

- [x] H1-01: Repositorio creado con estructura académica
- [x] H1-02: LICENSE, .gitignore, requirements.txt, AGENTS.md
- [x] H1-03: README.md stub con secciones orden §4 del PDF
- [x] H1-04: docs/continuity/ inicializado (4 archivos)
- [x] H1-05: Repo público en GitHub + tag preliminar `v0.1.0`
- [x] H1-06: `src/split.py` + `eval/split.json` — split por secuencia, **0 fuga verificada**
  - Train: 6040 imágenes (119 secuencias)
  - Val: 1295 imágenes (101 secuencias)
  - Test: 1294 imágenes (101 secuencias)
  - Semilla fija: 42
  - Fuga oficial documentada: 24 secuencias
- [x] H2-01: `docs/datasheet.md` completo — SHA256 de ZIPs, 20+ muestras revisadas, anomalía test-dev documentada
- [x] H2-02: `notebooks/01_eda.ipynb` ejecutado — distribución clases, tamaños bbox, 25 samples visualizados
- [x] H2-03: `eval/data/class_distribution.json` — 10 clases, desbalance documentado
- [x] H3-01: Venv remoto `~/venvs/vision-train/` creado en lab-ubuntu (Python 3.14.4, virtualenv)
- [x] H3-02: Stack instalado: torch 2.14.1+cu130, torchvision 0.29.1+cu130, ultralytics 8.4.165, opencv-python, onnxruntime-gpu, albumentations, kornia
- [x] H3-03: CUDA verificado — RTX 4060 8 GB, VRAM libre ~7.5 GB, 255 MB usado por FilmCraft
- [x] H3-04: Smoke test 1 época completado — checkpoint `runs/smoke_best.pt` (6.2 MB), `runs/smoke_results.csv`
- [x] H3-05: `src/train.py` y `configs/yolo.yaml` creados y sincronizados (local ↔ remoto)
- [x] H3-06: Split regenerado en remoto — 321 secuencias, 0 fuga confirmada
- [x] H4-01: App FastAPI + MJPEG funcional — `app/main.py`, `src/inference/yolo_inference.py`, tests pasando
- [x] H4-02: Endpoint `/stream` MJPEG, `/health`, umbral ajustable, FPS mostrado
- [x] D1-01: `MODEL_CARD.md` completa — ficha técnica, usos, sesgos, limitaciones, evaluación
- [x] D1-02: `docs/informe_etico.md` — privacidad, sesgo, FP/FN, mitigaciones (PDF pendiente)
- [x] D1-03: `docs/interpretabilidad.md` — Grad-CAM++ en YOLO, activation maps P3/P4/P5

---

## Estado Final (2026-12-03 03:00 CST)

**PROYECTO COMPLETADO — ENTREGA ACADÉMICA CONGELADA**

- **Tag final:** `v1.0-final` → commit `85a4e83` (tag anotado `8fa7cbf`)
- **Release:** https://github.com/Chrusthoper/vision-aerea-movilidad/releases/tag/v1.0-final (adjunta `best.pt` + ONNX)
- **Repositorio:** https://github.com/Chrusthoper/vision-aerea-movilidad (público)
- **Deadline:** 2026-12-03 23:59 CST ✓ (docs de defensa añadidos 2026-12-04)

### Resumen de Entregables (Rúbrica 100 pts)

| Criterio | Peso | Estado | Evidencia |
|----------|------|--------|-----------|
| **Repositorio** | 15 | ✅ Completo | GitHub público, tag v1.0-final, README orden rúbrica, LICENSE, requirements.txt |
| **Dataset** | 30 | ✅ Completo | VisDrone2019-DET, split por secuencia (cero fuga), datasheet.md, EDA, class_distribution.json |
| **Aplicación Real-time** | 30 | ✅ Completo | FastAPI + MJPEG, modelo entrenado, FPS 320 GPU / 2.9 CPU, vídeo demo 120s |
| **Métricas** | 15 | ✅ Completo | mAP@0.5=0.366 test, mAP@0.5:0.95=0.205, por clase, matrices confusión, OOD, latencia 2.9ms |
| **Defensa** | 10 | ✅ Completo | informe_etico.pdf, caso_sector.pdf, costos.md, robustez_y_despliegue.md, interpretabilidad.md, MODEL_CARD.md, vídeo 120s |

### Métricas Finales (Test Oficial - best.pt epoch 100)
- **mAP@0.5:** 0.366
- **mAP@0.5:0.95:** 0.205
- **Precision:** 0.483
- **Recall:** 0.376
- **Latencia GPU:** 1.7ms infer + 0.4ms pre + 0.8ms post = **2.9 ms (345 FPS)** ✓
- **Por clase AP@0.5:** car=0.719, pedestrian=0.408, bus=0.548, van=0.432, truck=0.448, motor=0.341, tricycle=0.248, people=0.227, awning-tricycle=0.173, bicycle=0.119
- **Objetos pequeños (<32² px):** AP@0.5:0.95 = 0.100 (60.4% cajas)

### OOD Test (con ground truth)
- 50 imágenes test-dev (61 secs inéditas), 2,424 objetos anotados
- **mAP@0.5 = 0.364**, mAP@0.5:0.95 = 0.204 (test: 0.366 / 0.205)
- A conf 0.25: 1,329 detecciones, 100 % de frames con detecciones, conf media 0.503
- Evidencia: `eval/ood_results/metricas_ood.json`, `eval/robustez.ipynb`

### Vídeo Demo
- `demo_video.mp4` — 120s, 1280×720, inferencia tiempo real con OSD (FPS, latencia, conf, clases)

### Documentación Defensa
- `docs/defensa.pdf` — 15 diapositivas (960×540), generado desde `docs/defensa.html`
- `docs/guia_defensa.md/.pdf` — guion minuto a minuto, Q&A, código y rúbrica
- `docs/figuras/` — 12 figuras generadas con datos reales (`scripts/make_figures.py`)
- `eval/robustez.ipynb` — OOD con ground truth y comparación vs test
- `eval/auditoria_subgrupos.ipynb` — por clase, matriz de confusión y tamaños
- `eval/verify_metrics.py` — auditoría de métricas (PASS)
- `docs/informe_etico.pdf` — Privacidad, sesgo, FP/FN, gobernanza
- `docs/caso_sector.pdf` — Ayuntamiento, CU, KPIs, roadmap, riesgos
- `docs/costos.md` — CAPEX/OPEX, ROI 320% año 1, payback 2.8 meses
- `docs/robustez_y_despliegue.md` — Latencia comparativa, arquitectura edge, CI/CD, SLOs
- `docs/interpretabilidad.md` — Grad-CAM++ P3/P4/P5, activation maps, IoU explicación
- `MODEL_CARD.md` — Ficha técnica completa con limitaciones declaradas

---

## Hitos Completados

- ✅ **Hito 1** — Estructura repo, split por secuencia (cero fuga), GitHub + tag v0.1.0
- ✅ **Hito 2** — Dataset verificado, EDA, datasheet, class_distribution
- ✅ **Hito 3** — Entrenamiento 100 épocas YOLOv8n (batch=8, AMP, early stopping), best.pt epoch 100, export ONNX fp16
- ✅ **Hito 4** — App FastAPI + MJPEG validada (GPU 320 FPS, CPU 2.9 FPS), vídeo demo 120s
- ✅ **Hito 5** — Evaluación completa (val/test, por clase, tamaños, OOD, matrices confusión, errores), docs defensa

---

**Proyecto congelado. Sin más modificaciones autorizadas.**

---

## Bloqueos activos

| ID | Bloqueo | Severidad | Afecta a | Acción |
|----|---------|-----------|----------|--------|
| B-01 | DEC-01 (sector) y DEC-02 (integrantes) pendientes | P0 | README secc. 1-2, defensa | Humano debe confirmar antes de congelar |
| B-03 | Disco local 94% (15 GB) | P1 | Artefactos locales | Limpiar Docker + ZIPs cuando haga falta espacio |

---

## Próximos pasos (orden de prioridad)

1. **Humano:** Confirmar DEC-01 y DEC-02 → actualizar README sección 1 y 2
2. **Modelo (vision-modelo):** Entrenamiento completo (50-100 épocas) + export ONNX + benchmark
3. **App (vision-app):** Validar FPS/latencia en GPU con modelo entrenado, grabar vídeo 1-2 min
4. **Docs (vision-docs):** Completar README secciones 4-10, generar PDFs (ética, caso sector, defensa)
5. **Coordinador:** Tests integrados, tag `v1.0-final`, push final

---

## Artefactos existentes

| Archivo | Ruta | Estado |
|---------|------|--------|
| Repositorio | `~/proyectos/vision-aerea-movilidad/` | Git init, pushed to origin/main |
| Dataset local | `~/datasets/visdrone/` | Verificado 3.7 GB |
| Dataset remoto | `lab-ubuntu:~/datasets/visdrone/` | Verificado 3.7 GB |
| Pesos base | `~/yolo26n.pt` | 5.5 MB, YOLOv8n-COCO |
| Checkpoint smoke | `runs/smoke_best.pt` | 6.2 MB, 1 epoch VisDrone |
| Checkpoint entrenamiento | `runs/detect/runs/train/visdrone_yolov8n_full/weights/last.pt` | Resume desde epoch ~9 |
| Auditoría Fase 0 | `~/proyectos/AUDITORIA_VISION_FASE0_20261202/` | 14 archivos completos |

---

## Métricas finales verificadas (best.pt epoch 100)

| Métrica | Valor | Evidencia |
|---------|-------|-----------|
| mAP@0.5 (test ciego) | 0.366 | `eval/model/metricas_test.json` |
| mAP@0.5:0.95 (test) | 0.205 | `eval/model/metricas_test.json` |
| mAP@0.5 (val) | 0.339 | `eval/model/metricas_val.json` |
| mAP@0.5 (OOD) | 0.364 | `eval/ood_results/metricas_ood.json` |
| Precision / Recall (test) | 0.483 / 0.376 | `eval/model/metricas_test.json` |
| Latencia GPU | 2.9 ms (345 FPS) | `docs/robustez_y_despliegue.md` |
| Latencia CPU | 340 ms (2.9 FPS) | `docs/robustez_y_despliegue.md` |
| Parámetros / GFLOPs | 3.2 M / 8.7 | `MODEL_CARD.md` |
| Fuga train∩val | 24 (oficial) → 0 (nuestro) | `eval/split.json` |
| Auditoría | PASS (109 comprobaciones) | `python eval/verify_metrics.py` |

---

## Comandos de reproducción rápidos

```bash
# Verificar repo
cd ~/proyectos/vision-aerea-movilidad && git status

# Verificar dataset
ls -la ~/datasets/visdrone/VisDrone2019-DET-train/images | wc -l  # → 6471

# Verificar GPU remota
ssh lab-ubuntu 'nvidia-smi --query-gpu=memory.free --format=csv,noheader'

# Verificar venv local
~/yolo_venv/bin/python -c "import ultralytics; print(ultralytics.__version__)"

# Entrenar completo en remoto (batch=8 para caber en 8GB VRAM)
ssh lab-ubuntu 'cd ~/vision-aerea-movilidad && ~/venvs/vision-train/bin/python src/train.py --config configs/yolo.yaml --split eval/split.json --data-root ~/datasets/visdrone --dataset-dir data/visdrone_yolo --epochs 100 --batch 8 --imgsz 640 --device 0 --seed 42 --patience 20 --project runs/train --name visdrone_yolov8n_full --resume'

# Ejecutar app local (CPU con yolo26n.pt COCO)
cd ~/proyectos/vision-aerea-movilidad && ~/yolo_venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```