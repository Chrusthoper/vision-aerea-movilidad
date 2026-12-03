# SITL Simulation — vision-aerea-movilidad

**Extensión experimental** para integrar dron virtual (PX4 SITL + Gazebo Harmonic) con detección YOLOv8n entrenada.

---

## Estructura

```
eval/sitl_simulation/
├── COMPATIBILITY_AUDIT.md          # Auditoría de compatibilidad (FASE 1)
├── SIMULATION_ARCHITECTURE.md      # Arquitectura de integración (FASE 2)
├── SCENARIO_DESIGN.md              # Diseño de escenario urbano (FASE 3)
├── config/
│   └── experiment_config.yaml      # Configuración experimentos (FASE 5)
├── Dockerfile.sitl                 # Imagen Docker SITL custom
├── entrypoint_sitl.sh              # Entrypoint contenedor
├── launch/
│   └── sitl_camera.launch.py       # Launch ROS 2 (Gazebo + PX4 + streaming)
├── models/
│   ├── x500_camera/model.sdf       # Drón X500 con cámara + logical_camera GT
│   ├── vehicle_sedan/model.sdf     # Vehículo sedan (actor)
│   ├── vehicle_bus/model.sdf       # Bus (actor)
│   ├── vehicle_van/model.sdf       # Van (actor)
│   ├── vehicle_motorcycle/model.sdf # Moto (actor)
│   ├── person_walking/model.sdf    # Peatón (actor)
│   └── building_block/model.sdf    # Bloque edificio
├── worlds/
│   └── urban_intersection.sdf      # Mundo urbano: intersección + tráfico + edificios
├── scripts/
│   ├── gst_camera_stream.py        # Nodo ROS 2: cámara → GStreamer H.264 → UDP
│   ├── gt_recorder.py              # Nodo ROS 2: graba logical_camera GT
│   ├── sitl_video_receiver.py      # Host: UDP → OpenCV → YOLO → FastAPI
│   └── project_gt.py               # Proyecta GT 3D → 2D (FASE 6C)
├── videos/                         # Vídeos grabados (gitignored)
└── ground_truth/                   # Anotaciones GT proyectadas (gitignored)
```

---

## Pipeline

```
Gazebo Harmonic (urban_intersection.sdf)
    │
    ├── x500_camera (model://x500_camera)
    │       ├── rgb_camera → /camera/image_raw (ROS 2, 30 Hz, 1280×720)
    │       └── logical_camera_gt → /gt/logical_camera (ROS 2, 30 Hz)
    │
    ├── vehicle_sedan_1, vehicle_bus_1, vehicle_van_1, vehicle_motorcycle_1 (actors)
    ├── pedestrian_1..8 (actors)
    │
    └── PX4 SITL (micro-XRCE-DDS → MAVLink)
            │
            ▼
    ROS 2 Bridge (gz-transport → ROS 2)
            │
            ▼
    gst_camera_stream.py (Node)
            │
            ├── Suscribe: /camera/image_raw
            ├── GStreamer: appsink → x264enc → rtph264pay → udpsink
            └── Publica: UDP H.264/RTP → host.docker.internal:5600
            │
            ▼
    Host (lab-ubuntu)
            │
            ├── sitl_video_receiver.py
            │       ├── udpsrc → rtph264depay → avdec_h264 → appsink
            │       ├── YOLOInference (best.pt, cuda:0)
            │       └── Queue: frames anotados
            │
            └── FastAPI app/main.py (source=sitl)
                    ├── /stream → MJPEG con detecciones
                    └── /health
```

---

## Requisitos

- **Host:** lab-ubuntu (Ubuntu 26.04, RTX 4060 8 GB, Docker + nvidia-container-toolkit)
- **Imagen base:** `px4io/px4-sitl-gazebo-ros2:latest` (Gazebo Harmonic 8.15, ROS 2 Jazzy, PX4)
- **GPU passthrough:** Verificado funcionando
- **GStreamer:** 1.28+ en host y contenedor

---

## Construcción

```bash
cd eval/sitl_simulation
docker build -f Dockerfile.sitl -t vision-sitl .
# ~5-10 min (imagen base ~4 GB + GStreamer + modelos)
```

---

## Ejecución

### 1. Contenedor SITL (lab-ubuntu)

```bash
docker run -d --name vision-sitl \
  --gpus all \
  --network host \
  --add-host=host.docker.internal:host-gateway \
  -v /home/christoper/vision-aerea-movilidad/runs/detect/runs/train/visdrone_yolov8n_full/weights/best.pt:/best.pt:ro \
  vision-sitl
```

**Puertos:**
- 14550/udp: MAVLink (QGroundControl)
- 5600/udp: GStreamer H.264 stream
- 8002/tcp: FastAPI (si se lanza dentro)

### 2. Receptor + FastAPI (host, lab-ubuntu)

```bash
cd /home/christoper/vision-aerea-movilidad
python eval/sitl_simulation/scripts/sitl_video_receiver.py --port 5600 --model /best.pt --display
# O usar la app FastAPI integrada:
python app/main.py --source sitl --sitl-port 5600 --model /best.pt --port 8002
```

### 3. Verificar streaming

- Abrir navegador: `http://lab-ubuntu:8002` → MJPEG stream con detecciones
- Verificar `/health` → `{"status": "ok", "camera": "connected", "model": "loaded"}`

---

## Experimentos (FASE 5)

Configuración en `config/experiment_config.yaml`:

| ID | Escenario | Parámetros clave |
|----|-----------|------------------|
| S1 | Baseline 20m | alt=20m, pitch=-45° |
| S2 | Altitud 50m | alt=50m |
| S3 | Rampa altitud | 10→50m |
| S4 | Rampa pitch | -10°→-90° |
| S5 | Hover 60s | estacionario |
| S6 | Vuelo lateral | crab 3 m/s |
| S7 | Vibración cámara | pitch ±15° @ 2 Hz |
| S8 | Tráfico denso | 8 veh + 16 peatones |
| S9 | Tráfico escaso | 1 veh + 2 peatones |
| S10 | Oclusión edificio | pasa detrás edificio |
| S11 | Luz mañana | 10:00 |
| S12 | Luz tarde | 16:00 (baseline) |
| S13 | Noche | 22:00 + farolas |
| S14 | Nublado | difusa, sin sombras |

---

## Ground Truth (FASE 6C)

Gazebo `logical_camera` proporciona bounding boxes 3D en frame de cámara.

```bash
# Grabar GT (dentro del contenedor, nodo gt_recorder.py ya incluido en launch)
# Genera /tmp/gt_log.jsonl

# Proyectar a 2D (host):
python eval/sitl_simulation/scripts/project_gt.py \
  --log /tmp/gt_log.jsonl \
  --output-dir eval/sitl_simulation/ground_truth \
  --width 1280 --height 720 --fov 90 \
  --format both
```

**Formatos salida:**
- `ground_truth/yolo/frame_XXXXXX.txt` — YOLO format (class_id cx cy w h normalizado)
- `ground_truth/coco_annotations.json` — COCO JSON

**Limitaciones:**
- No hay reasoning de oclusión automático (logical_camera ve todo en FOV)
- Proyección 3D→2D aproximada (error ~2-5 px)
- Requiere filtrar modelos no relevantes (edificios, suelo)

---

## Métricas (runtime_metrics.json)

```json
{
  "pipeline_latency_ms": {
    "gazebo_render": 0,
    "gstreamer_encode": 0,
    "network_transport": 0,
    "gstreamer_decode": 0,
    "yolo_inference": 0,
    "mjpeg_encode": 0,
    "total_e2e": 0
  },
  "fps": { "gazebo_camera": 30, "received": 0, "inference": 0, "stream_output": 0 },
  "detections_per_frame": { "mean": 0, "std": 0, "min": 0, "max": 0 },
  "gpu_vram_mb": { "gazebo": 0, "yolo": 0, "total": 0 }
}
```

---

## Checklist FASE 4 (Prueba de Concepto)

- [ ] `docker build` exitoso
- [ ] Contenedor arranca sin errores
- [ ] Gazebo carga `urban_intersection.sdf`
- [ ] PX4 SITL conecta a micro-XRCE-DDS Agent
- [ ] Modelo `x500_camera` spawnea en Gazebo
- [ ] Tópico `/camera/image_raw` publica 30 Hz
- [ ] Tópico `/gt/logical_camera` publica GT
- [ ] `gst_camera_stream.py` codifica y envía UDP a host:5600
- [ ] Host recibe frames via `sitl_video_receiver.py`
- [ ] `YOLOInference.infer()` produce detecciones en frames SITL
- [ ] FastAPI `/stream` muestra MJPEG con bounding boxes
- [ ] Latencia E2E < 200 ms, FPS inference > 10 en GPU

---

## Referencias

- **Proyecto base:** `vision-aerea-movilidad` (tag `v1.0-final`)
- **Modelo YOLO:** `best.pt` (epoch 100, mAP@0.5=0.366 test, SHA256: `678ed65a144d96e88b78d48259d020b5a5b3ebb11080cf08b575a362ca239a3f`)
- **Dataset:** VisDrone2019-DET (10 clases, split por secuencia, cero fuga)
- **Auditoría FASE 0:** `proyectos/AUDITORIA_VISION_FASE0_20261202/`

---

## Licencia

Parte del proyecto académico `vision-aerea-movilidad`. Uso experimental únicamente.