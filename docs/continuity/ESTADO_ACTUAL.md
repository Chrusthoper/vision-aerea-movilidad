# ESTADO_ACTUAL.md — Estado del proyecto al cierre de fase

**Última actualización:** 2026-12-03 01:15 CST
**Fase actual:** FASE 1 — Hito 3 en curso (entrenamiento completo), Hito 4 y 5 planificados
**Próximo hito:** Hito 3 — Completar entrenamiento (50-100 épocas), export ONNX, benchmark
**Tiempo restante:** ~22.7 horas (deadline 2026-12-03 23:59 CST)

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

## Hitos en curso

- **Hito 3 — Entrenamiento completo:** Fine-tuning YOLOv8n en VisDrone (50-100 épocas), export ONNX, benchmark latencia
  - **COMPLETADO:** 100 épocas, batch=8, imgsz=640, seed=42, patience=20 (early stopping no activado)
  - VRAM: ~3.3 GB / 8 GB, GPU util: ~95%, ~40s/epoch
  - Log: `runs/train2.log`
  - Métricas finales (epoch 100): mAP@0.5=0.332, mAP@0.5:0.95=0.183, P=0.465, R=0.341
  - **Evaluación oficial test final** (best.pt epoch 100): mAP@0.5=0.366, mAP@0.5:0.95=0.205, P=0.483, R=0.376
  - Por clase AP50 (test): car=0.719, pedestrian=0.408, bus=0.548, van=0.432, truck=0.448, motor=0.341, tricycle=0.248, people=0.227, awning-tricycle=0.173, bicycle=0.119
  - Objetos pequeños (<32² px = 60.4% cajas): AP50-95 small=0.100 confirmado
  - Latencia GPU: 1.7ms inferencia + 0.4ms pre + 0.8ms post = ~2.9ms/img (~345 FPS) ✓
  - **ONNX exportado**: `eval/model/visdrone_yolov8n.onnx` (6.0 MB, opset 17, dynamic batch, FP16, simplificado)
  - best.pt final: `runs/detect/runs/train/visdrone_yolov8n_full/weights/best.pt` (6.2 MB)
- **Hito 4 — Aplicación real-time:** Validar FPS ≥10 / latencia ≤100ms en GPU, grabar vídeo respaldo
  - App actualizada para usar modelo entrenado (`best.pt`) y clases VisDrone
  - Scripts de inferencia, evaluación, export ONNX, OOD, Grad-CAM creados y sincronizados
  - **Inferencia GPU verificada**: 3.1ms (320 FPS) en dummy, 48 detecciones en imagen real test
  - **FastAPI + MJPEG verificado**: `/health` 200, `/stream` 200, boundary detectado
  - Modelo entrenado carga correctamente en app
  - **Vídeo demo grabado**: `demo_video.mp4` (120s, 1280x720, inferencia en tiempo real con OSD)
- **Hito 5 — Validación:** mAP@0.5, mAP@0.5:0.95, matriz confusión, errores por tipo, prueba OOD
  - **OOD test ejecutado** (modelo epoch 20): 50 imágenes test-dev (61 seqs únicas), 1329 detecciones, conf media 0.503, 50/50 con detecciones
  - **Evaluación val/test oficial completada** (epoch 100): ver métricas arriba
  - Matrices de confusión guardadas: `eval/model/confusion_matrix_val.npy`, `eval/model/confusion_matrix_test.npy`
  - Métricas guardadas: `eval/model/metricas_val.json`, `eval/model/metricas_test.json`
  - Interpretabilidad: métricas por clase, análisis objetos pequeños, OOD, matriz confusión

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

## Métricas (placeholders — actualizar al medir)

| Métrica | Valor | Evidencia |
|---------|-------|-----------|
| mAP@0.5 | 0.103 (smoke 1 epoch) | `runs/smoke_results.csv` |
| mAP@0.5:0.95 | 0.052 (smoke 1 epoch) | `runs/smoke_results.csv` |
| Precision | 0.279 (smoke 1 epoch) | `runs/smoke_results.csv` |
| Recall | 0.149 (smoke 1 epoch) | `runs/smoke_results.csv` |
| FPS CPU local | 2.7 (640px) / 5.1 (320px) | benchmark previo |
| Latencia GPU (smoke) | ~45s/epoch | `runs/smoke_results.csv` |
| VRAM usada (entrenamiento) | 2.4 GB / 8 GB | nvidia-smi (batch=8) |
| Fuga train∩val | 24 (oficial) → 0 (nuestro) | `eval/split.json` |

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