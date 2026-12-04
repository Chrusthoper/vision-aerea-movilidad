# BITACORA.md — Bitácora cronológica del proyecto

**Formato:** `YYYY-MM-DD HH:MM | HITO/ACCIÓN | Detalle | Responsable | Evidencia`

---

## 2026-12-03

| Hora | Hito/Acción | Detalle | Responsable | Evidencia |
|------|-------------|---------|-------------|-----------|
| 01:05 | H3 — Entrenamiento completo iniciado | YOLOv8n fine-tuning VisDrone: 100 épocas, batch=8, imgsz=640, seed=42, patience=20, AMP, resume desde epoch 9 previo (batch=16 OOM) | vision-modelo | `runs/train2.log`, `nvidia-smi` 2.4 GB VRAM |
| 01:10 | H3 — Entrenamiento en progreso | Epoch 1/100, ~23% completado, ~60s/epoch, GPU util 79%, 8 workers dataloader | vision-modelo | `tail runs/train2.log` |
|| 01:16 | H3 — Epoch 8/100 completada | mAP50=0.196, mAP50-95=0.101, P=0.296, R=0.241 (mejora vs epoch 5: 0.176). ~40s/epoch, VRAM 3.3 GB. | vision-modelo | `runs/train2.log`, validación cada época ||
|| 01:35 | H3 — Epoch 13/100 en curso | mAP50=0.244, mAP50-95=0.130, P=0.352, R=0.276 (epoch 12). ~40s/epoch, VRAM 3.27 GB. ETA ~02:17 AM. | vision-modelo | `runs/train2.log` ||
|| 01:38 | H4/H5 — App e inferencia actualizadas | `app/main.py` y `src/inference/yolo_inference.py` sincronizados: usan `best.pt` y `VISDRONE_CLASSES` (10 clases). Scripts `evaluate.py`, `export_onnx.py`, `ood_test.py`, `gradcam.py` creados y en remoto. | vision-app | `app/main.py`, `src/inference/yolo_inference.py`, `src/evaluate.py`, `src/export_onnx.py`, `src/ood_test.py`, `src/gradcam.py` ||
|| 01:45 | H5 — OOD test ejecutado | 50 imágenes test-dev (61 seqs únicas, distintas a train/val), modelo epoch 20 (best.pt). 1329 detecciones, conf media 0.503, 50/50 con detecciones. Clases: car(718), pedestrian(360), bus/truck(59), van(48), motor(38), people(37), bicycle(4), awning-tricycle/tricycle(3). | vision-modelo | `eval/ood_results/ood_results.json`, `eval/ood_results/visualizations/` ||
|| 01:50 | H3 — Entrenamiento epoch 20/100 | mAP50=0.244 (epoch 19), pérdida box/cls/dfl descendiendo. ETA ~02:17 AM. | vision-modelo | `runs/train2.log` ||
|| 02:00 | H5 — Evaluación val oficial completada | Modelo epoch 23 (best.pt): mAP@0.5=0.280, mAP@0.5:0.95=0.149, P=0.406, R=0.308. Por clase: car=0.669, pedestrian=0.316, bus=0.382, van=0.317, truck=0.340, motor=0.247, tricycle=0.176, people=0.164, awning-tricycle=0.127, bicycle=0.059. Latencia GPU: 2.4ms infer (~172 FPS). Objetos pequeños AP50 bajo confirmado. | vision-modelo | `eval/model/metricas_val.json`, `eval/model/confusion_matrix_val.npy` ||
|| 02:10 | H5 — Evaluación test oficial completada | Modelo epoch 23: mAP@0.5=0.309, mAP@0.5:0.95=0.169, P=0.425, R=0.333. Test AP50: car=0.682, pedestrian=0.345, bus=0.479, van=0.371, truck=0.376, motor=0.282, tricycle=0.171, people=0.185, awning-tricycle=0.127, bicycle=0.072. Latencia 2.5ms infer. | vision-modelo | `eval/model/metricas_test.json`, `eval/model/confusion_matrix_test.npy` ||
|| 02:15 | H3 — ONNX exportado | best.pt → `eval/model/visdrone_yolov8n.onnx` (6.0 MB, opset 17, dynamic batch, FP16, simplificado). Modelo válido verificado. | vision-modelo | `eval/model/visdrone_yolov8n.onnx` ||
|| 02:35 | H3 — Entrenamiento completado (100 épocas) | mAP@0.5=0.332, mAP@0.5:0.95=0.183, P=0.465, R=0.341. Best.pt final epoch 100. | vision-modelo | `runs/detect/runs/train/visdrone_yolov8n_full/weights/best.pt`, `runs/train2.log` ||
|| 02:40 | H5 — Evaluación test final (epoch 100) | mAP@0.5=0.366, mAP@0.5:0.95=0.205, P=0.483, R=0.376. Por clase: car=0.719, pedestrian=0.408, bus=0.548, van=0.432, truck=0.448, motor=0.341, tricycle=0.248, people=0.227, awning-tricycle=0.173, bicycle=0.119. Small AP50-95=0.100. Latencia 2.9ms (~345 FPS). | vision-modelo | `eval/model/metricas_test.json`, `eval/model/confusion_matrix_test.npy` ||
|| 02:45 | H4 — Inferencia GPU + FastAPI validados | YOLOInference: 3.1ms (320 FPS). Imagen real: 48 detecciones. FastAPI: /health 200, /stream 200 MJPEG boundary ✓. Modelo best.pt carga OK. | vision-app | `test_app_gpu.py`, `test_fastapi_video.py` ||
|| 02:50 | H4 — Vídeo demo grabado (2 min) | `demo_video.mp4` 120s, 1280x720, 1175 frames, inferencia tiempo real con OSD (FPS, latencia, conf). Modelo best.pt epoch 100. | vision-app | `demo_video.mp4`, `create_demo_video.py` ||
|| 03:00 | **PROYECTO COMPLETADO — TAG v1.0-final** | Tag `v1.0-final` pushed. Repo público GitHub. Todos los hitos completados. Métricas finales: mAP@0.5=0.366 test, latencia 2.9ms (345 FPS). Defensa docs + vídeo 120s listos. | coordinador | `v1.0-final`, GitHub release |

---

## 2026-12-04

| Hora | Hito/Acción | Detalle | Responsable | Evidencia |
|------|-------------|---------|-------------|-----------|
| 05:15 | H5 — Métricas val/test re-evaluadas | `best.pt` epoch 100 re-evaluado con el split congelado: val mAP@0.5=0.339 / 0.184, test 0.366 / 0.205. Se reemplazaron los JSON obsoletos de epoch 23. | vision-docs | `eval/model/metricas_val.json`, `eval/model/metricas_test.json`, `eval/model_verify/` |
| 05:25 | H5 — OOD con ground truth | 50 frames test-dev (61 secs, 2,424 objetos): mAP@0.5=0.364, mAP@0.5:0.95=0.204. Se corrigió la narrativa que decía “sin GT / solo proxy”. | vision-docs | `eval/ood_results/metricas_ood.json`, `confusion_matrix_ood.npy` |
| 05:30 | Docs — Figuras y notebooks | 12 figuras en `docs/figuras/`; notebooks `robustez.ipynb` y `auditoria_subgrupos.ipynb` ejecutados sin errores. | vision-docs | `scripts/make_figures.py`, `scripts/make_eval_notebooks.py` |
| 05:39 | Docs — Defensa generada | `docs/defensa.pdf` (15 diapositivas, 960×540) y `docs/defensa.pptx`; `docs/guia_defensa.pdf` (15 págs, A4) con guion, Q&A y código. | vision-docs | `docs/defensa.pdf`, `docs/guia_defensa.pdf` |
| 05:45 | QA — Auditoría de métricas | `eval/verify_metrics.py` + `eval/metrics_expected.json`: 109 comprobaciones, PASS. | vision-docs | `python eval/verify_metrics.py` |
| 06:00 | Docs — README/MODEL_CARD | Números reales (val 0.339/0.184, OOD 0.364/0.204, 3.2 M/8.7 GFLOPs), sección de IA generativa, estructura y enlaces corregidos. | vision-docs | `README.md`, `MODEL_CARD.md` |


## 2026-12-04 — Extensión SITL (dron virtual + detección)

| Hora | Hito/Acción | Detalle | Responsable | Evidencia |
|------|-------------|---------|-------------|-----------|
| 05:05 | SITL — Crisis de disco resuelta | Un contenedor viejo `vision-sitl` escribió `json.log` de 624 GB por el bucle de prompt `pxh>` de PX4 sin TTY; disco al 100 % (0 B libres). Eliminado el contenedor + 4 huérfanos + build cache obsoleto: 593 GB libres. Todos los builds fallidos de la sesión tenían esta causa. | hermes | `df -h /` → 34 % uso |
| 05:10 | SITL — `model.config` añadido a los 7 modelos + `camera_rig` | Sin `model.config` gz-sim 8 no resuelve `model://`; el mundo cargaba sin vehículos, peatones ni edificios. | hermes | `models/*/model.config` |
| 05:15 | SITL — `4090_gz_x500_camera` + entrypoint reescrito | Airframe propio para PX4; entrypoint con `SITL_ENGINE=virtual|px4`, PX4 en segundo plano con stdin que no cierra, log a `/tmp/px4/px4.log` con rotación. | hermes | `airframes/4090_gz_x500_camera`, `entrypoint_sitl.sh` |
| 05:20 | SITL — Puente de cámara validado end-to-end | `camera_bridge.py`: gz `Image` → GStreamer `appsrc ! x264enc ! mpegtsmux ! udpsink`. Frame real decodificado en el host con `gst-launch` → PNG 1280x720. Confirmado también que ffmpeg falla donde gst funciona (usar gst/OpenCV). | hermes | `scripts/camera_bridge.py`, `/tmp/hostcap.png` |
| 05:35 | SITL — Namespacing de topics descubierto | gz-sim 8 publica `/world/<w>/model/<m>/link/<l>/sensor/rgb_camera/image`; un `<topic>/camera/image_raw</topic>` dentro del `<sensor>` se namespacia. El bridge ahora descubre el topic por sufijo (`--discover-suffix`). | hermes | `gz topic -l` |
| 05:45 | SITL — **BLOQUEO**: Ogre2 headless no publica frames | El topic del sensor se anuncia pero sin publisher. Descartados: GPU visible (`nvidia-smi -L` OK), `--headless-rendering` sí/no, `--render-engine ogre` + `LIBGL_ALWAYS_SOFTWARE=1`, `NVIDIA_DRIVER_CAPABILITIES=all`, rig estático y dinámico, registro del vendor EGL NVIDIA en GLVND (`10_nvidia.json`). El mundo `default.sdf` responde `scene/info` en 0.2 s; el urbano no responde, aunque carga. Sin errores de Ogre/EGL en el log. Siguiente vía: Xvfb + GLX. | hermes | `SITL_ESTADO.md`, `/tmp/d.log` |

---

## Plantilla para entradas futuras

```
YYYY-MM-DD HH:MM | HX-XX / ACCIÓN | Descripción concreta | vision-datos|vision-modelo|vision-app|vision-docs|hermes | Ruta a archivo/comando/log
```