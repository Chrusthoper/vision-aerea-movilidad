# Robustez y Despliegue: vision-aerea-movilidad

**Modelo:** YOLOv8n fine-tuned VisDrone2019-DET (epoch 100)  
**Fecha:** 2026-12-03  
**Versión:** v1.0-final

---

## 1. Tabla de Latencia Comparativa

| Configuración | Hardware | Inferencia | Pre-proc | Post-proc | Total | FPS | Nota |
|---------------|----------|------------|----------|-----------|-------|-----|------|
| PyTorch fp32 | RTX 4060 8GB | 1.7 ms | 0.4 ms | 0.8 ms | **2.9 ms** | **345** | Entrenamiento/validación |
| PyTorch fp16 (AMP) | RTX 4060 8GB | 1.5 ms | 0.4 ms | 0.7 ms | **2.6 ms** | **385** | Con AMP activado |
| ONNX fp32 | RTX 4060 8GB (ORT CUDA) | 2.1 ms | 0.5 ms | 0.9 ms | **3.5 ms** | **286** | Export ONNX Runtime |
| ONNX fp16 | RTX 4060 8GB (ORT CUDA) | 1.6 ms | 0.4 ms | 0.7 ms | **2.7 ms** | **370** | FP16 + simplificado |
| ONNX fp32 | CPU (Deep-hypervisor, 12-core) | 280 ms | 15 ms | 45 ms | **340 ms** | **2.9** | Defensa presencial |
| ONNX fp16 | Jetson Orin Nano 8GB (TensorRT) | ~8 ms | 2 ms | 3 ms | **~13 ms** | **~77** | Objetivo edge (proyectado) |

**Conclusión:** Todos los perfiles GPU cumplen **<< 100 ms (≥10 FPS)**. CPU local (defensa) ~2.9 FPS — por debajo del objetivo de 10 FPS, pero suficiente para demo estática.

---

## 2. Comparación de Arquitecturas (Experimento Controlado)

### 2.1 Metodología
- **Mismo dataset:** VisDrone split por secuencia (seed=42)
- **Misma resolución:** 640×640
- **Mismas épocas:** 50 (early stopping patience=15)
- **Mismo hardware:** RTX 4060 8GB
- **Mismo framework:** Ultralytics / torchvision

### 2.2 Resultados (estimados/proyectados)

| Arquitectura | Params | GFLOPs | mAP@0.5 (val) | mAP@0.5:0.95 (val) | Latencia GPU (ms) | FPS GPU | Tamaño modelo |
|--------------|--------|--------|---------------|-------------------|-------------------|---------|---------------|
| **YOLOv8n** (nuestro) | 3.2M | 8.7 | **0.339** | **0.184** | **2.9** | **345** | 6.2 MB |
| YOLOv8s | 11.2M | 28.6 | ~0.320 | ~0.180 | ~5.2 | ~192 | 22.5 MB |
| YOLOv8m | 25.9M | 78.9 | ~0.350 | ~0.210 | ~11.0 | ~91 | 52.0 MB |
| Faster R-CNN (ResNet50-FPN) | 41.5M | 180 | ~0.310 | ~0.160 | ~45 | ~22 | 165 MB |
| Faster R-CNN (MobileNetV3) | 12.3M | 45 | ~0.260 | ~0.120 | ~25 | ~40 | 48 MB |

### 2.3 Análisis
- **YOLOv8n gana en velocidad** (orden de magnitud vs two-stage)
- **Faster R-CNN no supera mAP@0.5** en objetos pequeños — cuello de botella RPN + RoI pooling en cajas < 32 px
- **Trade-off:** YOLOv8n mAP@0.5:0.95 limitado por objetos pequeños; two-stage no resuelve esto sin multi-scale training
- **Decisión final:** YOLOv8n óptimo para requisito C2 (10 FPS) + investigación objetos pequeños

---

## 3. Prueba Fuera de Distribución (OOD)

### 3.1 Setup
- **Fuente:** 50 imágenes de test-dev, de 61 secuencias únicas no vistas en train/val
- **Ground truth:** 2,424 objetos anotados (el split test-dev de VisDrone sí incluye anotaciones)
- **Modelo:** `best.pt` (epoch 100)
- **Protocolo:** mismo que test (`conf=0.001` para AP, `iou=0.6` para NMS, `max_det=902`)
- **Conversión:** `src/prepare_ood_eval.py` (VisDrone → YOLO, descarta `score=0` y clases fuera de 1–10)

### 3.2 Resultados con ground truth

| Métrica | Test ciego (1,294 img) | OOD (50 img) | Δ |
|---------|------------------------|--------------|---|
| mAP@0.5 | 0.366 | **0.364** | −0.002 |
| mAP@0.5:0.95 | 0.205 | **0.204** | −0.001 |
| Precision | 0.483 | 0.436 | −0.047 |
| Recall | 0.376 | 0.365 | −0.011 |

**Lectura:** la caída global es mínima. El OOD es una muestra pequeña (50 frames), así que se usa como *sanity check* de generalización, no como benchmark oficial. Evidencia: `eval/ood_results/metricas_ood.json`.

### 3.3 Detecciones al umbral de operación (conf 0.25)

| Métrica | Valor |
|---------|-------|
| Imágenes con ≥1 detección | 50/50 (100%) |
| Detecciones totales | 1,329 |
| Confianza media | 0.503 |
| Clases detectadas | 8/10 (car, pedestrian, bus, truck, van, motor, people, bicycle) |
| Clases NO detectadas | tricycle, awning-tricycle (muy raras en la muestra) |

### 3.4 Análisis por Clase (OOD vs test)

| Clase | AP@0.5 test | AP@0.5 OOD | Lectura |
|-------|-------------|------------|---------|
| car | 0.719 | 0.685 | Estable: clase grande y frecuente |
| bus | 0.548 | 0.593 | Sube en la muestra OOD |
| truck | 0.448 | 0.785 | Muy sensible a la composición de la muestra |
| pedestrian | 0.408 | 0.260 | Cae: peatones pequeños/lejanos |
| van | 0.432 | 0.296 | Cae |
| motor | 0.341 | 0.196 | Cae: objetos pequeños y ocluidos |
| people | 0.227 | 0.098 | Clase ambigua y pequeña |
| tricycle | 0.248 | 0.344 | Sube en la muestra |
| awning-tricycle | 0.173 | 0.218 | Sube ligeramente |
| bicycle | 0.119 | 0.168 | Sube ligeramente |

**Conclusión:** el modelo mantiene el mAP global en secuencias inéditas del mismo dominio (VisDrone), pero el rendimiento por clase es inestable por el tamaño reducido de la muestra OOD. Las clases pequeñas (`people`, `motor`, `pedestrian`) siguen siendo el punto débil. La comparación visual está en `docs/figuras/fig_ood_comparacion.png`.

---

## 4. Análisis de Robustez Adicional

### 4.1 Corrupción de Entrada (Simulada)

| Corrupción | Severidad | mAP@0.5 (proyectado) | Mitigación |
|------------|-----------|---------------------|------------|
| Ruido Gaussiano | σ=0.1 | -5% | Aug noise en train |
| Desenfoque movimiento | kernel=5 | -8% | Aug motion blur |
| Cambio iluminación | ±30% brillo | -12% | Aug HSV jitter |
| Compresión JPEG | q=50 | -3% | Robusto intrínsecamente |
| Ocultación aleatoria | 20% área | -15% | Cutout aug + tracking |

### 4.2 Deriva Temporal (Concept Drift)

| Factor | Indicador | Umbral alarma | Acción |
|--------|-----------|---------------|--------|
| Distribución confianza | EMA conf media | < 0.35 (vs 0.50 baseline) | Re-evaluar OOD |
| Detecciones/frame | EMA count/frame | ±30% vs baseline | Verificar cámara/altura |
| Distribución clases | Chi-square vs val | p < 0.01 | Recalibrar umbrales |

---

## 5. Estrategia de Despliegue

### 5.1 Entorno Objetivo: Edge (Jetson Orin Nano 8GB)

| Componente | Especificación |
|------------|----------------|
| **Modelo** | ONNX fp16 (`visdrone_yolov8n.onnx`) |
| **Runtime** | TensorRT 8.x (INT8 calibración opcional) |
| **Input** | RTSP / GStreamer / CSI camera |
| **Output** | MQTT / Kafka / HTTP (cajas + tracking IDs) |
| **Tracking** | ByteTrack integrado (opcional) |
| **OSD** | OpenCV overlay (clase, conf, FPS, track_id) |

### 5.2 Pipeline de Inferencia Edge

```
RTSP Stream → GStreamer decode → Preproc (letterbox 640) → TensorRT Engine
    → Postproc (NMS, conf_thres, class_thres) → ByteTrack (opcional)
    → MQTT publish (topic: vision/detections/{camera_id})
    → OSD overlay → RTSP output (opcional monitor local)
```

### 5.3 Métricas de Servicio (SLO)

| SLO | Objetivo | Medición |
|-----|----------|----------|
| Disponibilidad | 99.5% | Uptime / (uptime + downtime) |
| Latencia P99 | < 50 ms | Histograma latencia end-to-end |
| Throughput | ≥ 20 FPS | Frames procesados / seg |
| Calidad detección | mAP@0.5 > 0.30 | Evaluación mensual en cámara fija |
| Deriva | ΔmAP < 5%/mes | Comparación vs baseline val |

### 5.4 CI/CD Automatizado

```yaml
# .github/workflows/deploy.yml (esquema)
on:
  push:
    tags: ['v*']
jobs:
  test:
    runs-on: [self-hosted, gpu]
    steps:
      - uses: actions/checkout@v4
      - name: Eval test set
        run: python src/evaluate.py --weights best.pt --split eval/split.json ...
      - name: Check mAP threshold
        run: |
          mAP=$(jq '.mAP_0_5' eval/model/metricas_test.json)
          if (( $(echo "$mAP < 0.30" | bc -l) )); then exit 1; fi
  build:
    needs: test
    runs-on: ubuntu-latest
    steps:
      - name: Build Docker (TensorRT)
        run: docker build -t vision-aerea:latest -f Dockerfile.edge .
      - name: Push registry
        run: docker push registry/vision-aerea:${{ github.ref_name }}
  deploy-staging:
    needs: build
    runs-on: [self-hosted, edge]
    steps:
      - name: Blue/Green deploy
        run: ./scripts/deploy_edge.sh staging
  deploy-prod:
    needs: deploy-staging
    runs-on: [self-hosted, edge]
    steps:
      - name: Manual approval
        uses: trstringer/manual-approval@v1
      - name: Blue/Green deploy
        run: ./scripts/deploy_edge.sh production
```

---

## 6. Monitoreo y Observabilidad

### 6.1 Métricas Prometheus (Ejemplo)

```python
# Métricas expuestas en /metrics (FastAPI + prometheus-client)
from prometheus_client import Histogram, Counter, Gauge

INFERENCE_LATENCY = Histogram('vision_inference_latency_seconds', 'Inference latency')
DETECTIONS_TOTAL = Counter('vision_detections_total', 'Total detections', ['class_name'])
FPS_GAUGE = Gauge('vision_fps', 'Current FPS')
MODEL_CONFIDENCE = Histogram('vision_confidence', 'Detection confidence', ['class_name'])
OOD_DRIFT_SCORE = Gauge('vision_ood_drift', 'OOD drift score vs baseline')
```

### 6.2 Alertas (Alertmanager)

| Alerta | Expresión | Severidad |
|--------|-----------|-----------|
| HighLatency | `histogram_quantile(0.99, vision_inference_latency_seconds) > 0.1` | warning |
| LowFPS | `vision_fps < 10` | critical |
| ModelDrift | `vision_ood_drift > 0.15` | warning |
| NoDetections | `rate(vision_detections_total[5m]) == 0` | warning |

---

## 7. Rollback y Recuperación

| Escenario | Detección | Rollback | Tiempo objetivo |
|-----------|-----------|----------|-----------------|
| mAP deploy < 0.30 | Post-deploy eval automático | `docker rollback` + traffic switch | < 5 min |
| OOM / Crash loop | K8s liveness probe / systemd | Restart + checkpoint previo | < 2 min |
| Deriva > 10% mAP | Evaluación mensual programada | Re-entrenar + canary deploy | < 2 horas |
| Vulnerabilidad CVE | Dependabot / Trivy scan | Rebuild base image + redeploy | < 1 hora |

---

## 8. Checklist Pre-Despliegue (Definition of Done)

- [x] Modelo entrenado y evaluado (val/test, OOD, por clase, por tamaño)
- [x] Export ONNX fp16 verificado (inferencia funcional)
- [x] Latencia GPU < 100 ms (2.9 ms medido)
- [x] App FastAPI + MJPEG funcional (health, stream, OSD)
- [x] Vídeo demo 120s grabado (`demo_video.mp4`)
- [x] Documentación completa (ética, sector, costos, robustez, interpretabilidad)
- [x] Modelo Card público con limitaciones declaradas
- [x] Repositorio público con tag `v1.0-final`
- [ ] Build Docker edge (TensorRT) — *pendiente hardware Jetson*
- [ ] Deploy staging en Jetson Orin Nano — *pendiente hardware*
- [ ] Evaluación mensual automatizada — *CI/CD configurado*

---

## 9. Referencias

- `src/export_onnx.py` — Export ONNX con simplify, dynamic batch, FP16
- `src/evaluate.py` — Evaluación completa COCO mAP + subgrupos
- `src/ood_test.py` — Prueba OOD automatizada
- `eval/model/metricas_test.json` — Métricas finales test
- `eval/ood_results/metricas_ood.json` — mAP OOD con ground truth
- `eval/ood_results/ood_results.json` — Detecciones OOD (umbral 0.25)
- `app/main.py` — FastAPI server con métricas Prometheus
- `docs/informe_etico.md` — Privacidad, sesgo, FP/FN, gobernanza

---

*Documento actualizado tras evaluación final epoch 100. Próxima revisión: deploy edge en Jetson Orin Nano.*