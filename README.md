# vision-aerea-movilidad

> Sistema de detección aérea para análisis de movilidad urbana — VisDrone2019-DET

---

## 1. Problema y usuario

**Sector:** Movilidad urbana / Análisis de tráfico aéreo  
**Problema:** Detección y conteo de peatones y vehículos desde perspectiva aérea (drones) para análisis de flujo, densidad y patrones de movilidad.  
**Usuario real:** [PENDIENTE — definir con integrante]  
**Valor:** Métricas objetivas de uso de espacio público, planificación de infraestructura, seguridad vial.

---

## 2. Integrantes

| Nombre | Código universitario | Rol | Commits técnicos |
|--------|---------------------|-----|------------------|
| [PENDIENTE] | [PENDIENTE] | Desarrollador único | Todos |

> **Nota:** Proyecto individual declarado. El criterio A3 (2 pts) exige que el único integrante tenga commits técnicos propios — este README se actualizará con la identidad real antes del primer commit técnico.

---

## 3. Conjunto de datos y datasheet

**Dataset:** VisDrone2019-DET  
**Fuente:** [VisDrone Challenge](https://github.com/VisDrone/VisDrone-Dataset) — licencia académica no comercial  
**Tamaño:** ~3.7 GB (6.471 train / 548 val / 1.610 test-dev imágenes)  
**Clases:** 10 (pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle, bus, motor)  
**Partición:** Por secuencia (208 secuencias), **sin fuga** (`train ∩ val = ∅`, ver `eval/split.json`)  
**Datasheet:** `docs/datasheet.md` — procedencia, SHA256, distribución de clases, 20+ muestras revisadas, anomalía test-dev documentada.

---

## 4. Arquitectura

### 4.1 Diagrama

```
VÍDEO (webcam / archivo)
        │
        ▼
┌───────────────────┐     FastAPI + OpenCV (CPU local)
│ app/              │     resize, letterbox, NMS params
│  ingest → preproc │     ONNX Runtime o Ultralytics
│  → inferencia     │     cajas + clase + confianza
│  → overlay        │     FPS/latencia OSD (C2)
│  → FPS/latencia   │     umbral ajustable (C4)
└───────┬───────────┘
        │ MJPEG / WebSocket
        ▼
┌───────────────────┐
│ navegador (demo)  │
└───────────────────┘

OFF-DEVICE (lab-ubuntu, RTX 4060 8 GB)
data → split por secuencia → train (AMP) → val → test
     → export ONNX (fp32/fp16) → tabla latencia antes/después
     → eval: mAP@0.5, mAP@0.5:0.95, curvas, errores, OOD, subgrupos
```

### 4.2 Justificación

| Decisión | Alternativa descartada | Evidencia |
|----------|------------------------|-----------|
| YOLO (one-stage) fine-tuneado | Faster R-CNN (two-stage) | Latencia: one-stage más rápido por diseño; criterio C exige 10 FPS. Experimento controlado: mismas épocas, misma resolución. |
| Export ONNX + ONNX Runtime | TorchScript / TensorRT | ONNX no requiere compilar motores por GPU ni driver específico. Tabla antes/después (C5). |
| Split por secuencia | Split aleatorio por imagen | 208 secuencias: fotogramas vecinos casi idénticos → fuga. `eval/split.json` + comparación mAP demuestra inflación. |
| App local en CPU | App en GPU host | Defensa presencial: red puede fallar. Medir FPS en CPU local y declararlo. |
| FastAPI + MJPEG | Streamlit | MJPEG no necesita JS y muestra OSD con FPS. Demo en vivo. |

---

## 5. Resultados principales

| Métrica | Valor | Condiciones | Evidencia |
|---------|-------|-------------|-----------|
| mAP@0.5 | [PENDIENTE] | VisDrone val, split por secuencia, 640 px | `eval/metricas.json` |
| mAP@0.5:0.95 | [PENDIENTE] | VisDrone val, split por secuencia, 640 px | `eval/metricas.json` |
| FPS (CPU local) | [PENDIENTE] | yolo26n ONNX, 640 px, Deep-hypervisor | `docs/robustez_y_despliegue.md` |
| Latencia (GPU) | [PENDIENTE] | yolo26n ONNX, 640 px, RTX 4060 | `docs/robustez_y_despliegue.md` |
| Comparación arquitectura | [PENDIENTE] | YOLO vs Faster R-CNN, mismo presupuesto | `docs/robustez_y_despliegue.md` |

> **Todas las métricas son placeholders hasta medición real.** El README se actualiza con valores medidos y rutas a evidencia.

---

## 6. Instalación y reproducción (≤5 comandos)

```bash
# 1. Clonar
git clone https://github.com/Chrusthoper/vision-aerea-movilidad.git
cd vision-aerea-movilidad

# 2. Entorno (CPU local para demo)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 3. Descargar dataset (solo si no está en ~/datasets/visdrone)
bash data/fetch_visdrone.sh

# 4. Entrenar (en lab-ubuntu con GPU)
ssh lab-ubuntu 'cd ~/vision-aerea-movilidad && source .venv/bin/activate && python src/train.py'

# 5. Ejecutar demo
python app/main.py --source 0  # webcam
# o
python app/main.py --source video.mp4
```

---

## 7. Ejecución de la demo (1 comando)

```bash
python app/main.py --source 0 --threshold 0.25
```

Controles: `q` = salir, `+/-` = ajustar umbral, `s` = guardar frame.

---

## 8. Vídeo de respaldo

`docs/figuras/demo_backup.mp4` — 1–2 min, app real funcionando, muestra detecciones, FPS, latencia, umbral ajustable. Grabado en el mismo host de la defensa.

---

## 9. Limitaciones

- **Perspectiva aérea exclusiva:** no generaliza a cámaras a nivel de suelo.
- **Objetos pequeños:** 60%+ cajas < 32² px — mAP@0.5:0.95 limitado por diseño del dataset.
- **Oclusiones y solapamientos:** densidad alta en escenas urbanas degrada recall.
- **Iluminación:** entrenado en condiciones diurnas; noche/nocturno no validado.
- **Desbalance de clases:** `pedestrian` y `car` dominan; clases raras (`bus`, `awning-tricycle`) tienen menos muestras.
- **Test-dev anomalía:** contiene anotaciones y es repack — no se usa como prueba ciega oficial.
- **Falsos positivos/negativos:** documentados en `eval/errores/` con 5+ tipos agrupados e hipótesis.
- **Generalización:** validado solo en VisDrone; OOD con ≥50 frames propios en `eval/robustez.ipynb`.

---

## 10. Uso de IA generativa y créditos

- **Hermes Agent** (Nous Research): orquestación, coordinación multiagente, auditoría de ecosistema, generación de estructura y documentos base.
- **Nemotron 3 Ultra / 3.5 Super VL / 3.5 Lightning** (NVIDIA, vía OpenRouter): planificación, análisis visual, revisión de arquitectura, tareas mecánicas.
- **DeepSeek V4.1 Flash** (vía OpenRouter): modelo por defecto de Hermes para operaciones rutinarias.
- **Código generado por IA:** `src/split.py`, `src/train.py`, `src/evaluate.py`, `src/export_onnx.py`, `app/main.py`, `docs/*.md` — revisados y validados por el integrante.
- **No se usó IA para:** decisiones académicas (sector, integrantes), validación humana de 20+ muestras, grabación de vídeo de respaldo, defensa oral.

---

## Licencia

MIT — ver `LICENSE`.

---

## Referencia rápida

| Archivo | Propósito |
|---------|-----------|
| `src/split.py` | Partición por secuencia + `eval/split.json` |
| `src/train.py` | Fine-tuning YOLO (semilla fija, AMP, early stopping) |
| `src/evaluate.py` | mAP@0.5, mAP@0.5:0.95, matriz confusión, por clase |
| `src/export_onnx.py` | Export ONNX fp32/fp16 + benchmark latencia |
| `app/main.py` | FastAPI + MJPEG, overlay, FPS/latencia, umbral caliente |
| `eval/verify_metrics.py` | Validación independiente (agente distinto al entrenador) |
| `docs/datasheet.md` | Procedencia, SHA256, clases, desbalance, 20+ muestras |
| `docs/robustez_y_despliegue.md` | Tabla latencia, comparación arquitectura, OOD |
| `docs/continuity/` | Estado, bitácora, decisiones, peticiones |