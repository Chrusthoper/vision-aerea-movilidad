# Auditoría de Compatibilidad SITL — vision-aerea-movilidad

**Fecha:** 2026-12-03
**Host objetivo:** lab-ubuntu (100.68.68.107)
**Proyecto base:** vision-aerea-movilidad (tag v1.0-final congelado)

---

## 1. Entorno del Host (lab-ubuntu)

| Componente | Versión / Estado | Observaciones |
|------------|------------------|---------------|
| **OS** | Ubuntu 26.04.1 LTS (resolute) | x86_64, kernel 7.0.0-43-generic |
| **GPU** | NVIDIA RTX 4060 8 GB VRAM | Driver 595.99.02, CUDA 13.2 |
| **Docker** | 28.1.1 | Runtime nvidia disponible |
| **NVIDIA Container Toolkit** | 1.20.0 | GPU passthrough verificado en contenedores |
| **GStreamer (host)** | 1.28.2 | `gst-inspect-1.0` disponible |
| **Python venv (vision-train)** | OpenCV 5.0.0, PyTorch 2.14.1+cu130 | CUDA=True, inferencia YOLOv8n funcional |
| **Disco libre (/)** | 592 GB / 937 GB | 34% uso, espacio amplio para imágenes Docker |
| **RAM** | 29 GB | Suficiente para simulación + inferencia |

**Verificación GPU passthrough Docker:**
```bash
docker run --rm --gpus all nvidia/cuda:12.4.0-base-ubuntu22.04 nvidia-smi
# ✅ RTX 4060 detectada, 147/8188 MiB usados
```

---

## 2. Alternativas de Simulación Evaluadas

### A. Gazebo Sim + ArduPilot SITL + GstCameraPlugin

| Criterio | Evaluación |
|----------|------------|
| **Ubuntu 26.04 compatibilidad** | ⚠️ Parcial. ArduPilot SITL requiere compilar o usar imágenes dev; no hay imagen oficial `ardupilot/sitl-gazebo` en Docker Hub. `ardupilot/ardupilot-dev-base` es base de CI, no incluye Gazebo. |
| **Gazebo Sim (gz) disponible** | ✅ Sí, vía `px4io/px4-sitl-gazebo-ros2:latest` (Gazebo Harmonic 8.15.0). ArduPilot puede conectarse a Gazebo externo vía `sim_vehicle.py -j4 --model gazebo-quad --sim-address=...` |
| **Cámara virtual** | ✅ Modelo `mono_cam` (1280×960, 30 Hz) disponible en Gazebo Fuel / modelos PX4. Plugin `camera-video-recorder-system` existe. |
| **GStreamer en contenedor** | ❌ No instalado en imagen PX4. Requiere `apt install gstreamer1.0-tools gstreamer1.0-plugins-*` en Dockerfile custom. |
| **Realismo visual** | ✅ Alto (Gazebo Harmonic + PBR, mundos SDF 1.9). |
| **Recursos (VRAM/RAM)** | ~2-4 GB VRAM para Gazebo headless + renderizado; ~4-8 GB RAM. Compatible con RTX 4060 8 GB. |
| **Complejidad integración** | 🟡 Media-Alta. Requiere: (1) Dockerfile custom con GStreamer, (2) modelo dron + cámara SDF, (3) mundo urbano SDF, (4) puente MAVLink ArduPilot↔Gazebo, (5) streaming GStreamer UDP→app. |
| **Actores dinámicos (tráfico)** | ⚠️ Limitado. Gazebo tiene `actor` plugin para peatones/vehículos en trayectorias predefinidas. No hay simulador de tráfico completo (SUMO integration posible pero compleja). |
| **Evaluación cuantitativa** | ✅ Posible: métricas de vuelo (posición, actitud), latencia streaming, FPS inferencia, detecciones por frame. Ground truth de posición dron disponible vía MAVLink. Ground truth objetos **no automático** (requiere anotación manual o sensor lógico). |

**Imagen Docker base recomendada:** `px4io/px4-sitl-gazebo-ros2:latest` + Dockerfile custom para ArduPilot + GStreamer.

---

### B. PX4 SITL + Gazebo

| Criterio | Evaluación |
|----------|------------|
| **Ubuntu 26.04 compatibilidad** | ✅ Nativa. Imagen oficial `px4io/px4-sitl-gazebo-ros2:latest` incluye Gazebo Harmonic 8.15.0 + ROS 2 Jazzy + modelos PX4 (x500, px4vision). |
| **Cámara virtual** | ✅ Modelo `mono_cam` disponible. `px4vision` no incluye cámara por defecto; hay que adjuntar `mono_cam` al modelo dron. |
| **GStreamer** | ❌ No en imagen base. Igual que alternativa A. |
| **Realismo visual** | ✅ Igual que A (mismo Gazebo Harmonic). |
| **Recursos** | ✅ Igual que A. |
| **Complejidad integración** | 🟡 Media. Ventaja: PX4 ya integrado con Gazebo (MAVLink + ROS 2 bridges listos). Menos configuración que ArduPilot. Desventaja: stack PX4 distinto al usado en producción ArduPilot si el objetivo final es ArduPilot. |
| **Actores dinámicos** | ⚠️ Igual que A (actor plugin básico). |
| **Evaluación cuantitativa** | ✅ Igual que A. Ground truth posición vía MAVLink/ROS 2 tópicos. |

**Imagen Docker:** `px4io/px4-sitl-gazebo-ros2:latest` (lista para usar).

---

### C. AirSim (Microsoft)

| Criterio | Evaluación |
|----------|------------|
| **Ubuntu 26.04 compatibilidad** | ❌ Baja. AirSim oficial soporta hasta Ubuntu 20.04. Imágenes Docker comunitarias usan CUDA 10.1 / Unreal Engine 4.27 (incompatible con drivers 595+ y CUDA 13). Compilar desde fuente en Ubuntu 26.04: alta fricción (UE5, dependencias obsoletas). |
| **Cámara virtual** | ✅ Nativa, API Python directa (`airsim.MultirotorClient().simGetImage()`). |
| **GStreamer** | ✅ Nativo (API Python → numpy → OpenCV → GStreamer). |
| **Realismo visual** | ✅ Muy alto (Unreal Engine, fotorrealismo, iluminación PBR, clima). |
| **Recursos** | 🔴 Muy altos. Unreal Engine + AirSim + YOLOv8n en RTX 4060 8 GB: probable OOM. Requiere ≥12 GB VRAM cómodo. |
| **Complejidad integración** | 🔴 Muy alta. Compilación UE5, configuración proyecto, entorno Python aislado, sin contenedor estándar. |
| **Actores dinámicos** | ✅ Traffic Manager nativo (vehículos, peatones con IA básica). |
| **Evaluación cuantitativa** | ✅ API Python expone posición ground truth dron y objetos (si se configura). |

**Veredicto:** **Descartada** por incompatibilidad Ubuntu 26.04 / CUDA 13 / RTX 4060 8 GB y requisitos de recursos.

---

### D. NVIDIA Isaac Sim

| Criterio | Evaluación |
|----------|------------|
| **Ubuntu 26.04 compatibilidad** | ⚠️ Parcial. Isaac Sim 4.x soporta Ubuntu 22.04. Ubuntu 26.04 no certificado. Imágenes en `nvcr.io/nvidia/isaac-sim` (requiere cuenta NGC). |
| **Cámara virtual** | ✅ Nativa (RTX sensors, replicator para anotación automática). |
| **GStreamer** | ✅ Python API → numpy → GStreamer. |
| **Realismo visual** | ✅ Máximo (RTX rendering, path tracing, materiales MDL). |
| **Recursos** | 🔴 Extremos. Isaac Sim base ~50 GB imagen, >16 GB VRAM recomendado, >32 GB RAM. RTX 4060 8 GB **insuficiente** para simulación + renderizado + inferencia simultánea. |
| **Complejidad integración** | 🔴 Muy alta. Ecosistema Omniverse, USD, Replicator, learning curve pronunciada. |
| **Actores dinámicos** | ✅ Isaac Sim + Omniverse replicator + behavior scripts. |
| **Evaluación cuantitativa** | ✅ **Ground truth automático** via Replicator (bounding boxes 2D/3D, segmentación, profundidad). Mejor opción para evaluación cuantitativa *si* hay hardware. |

**Veredicto:** **Descartada** por requisitos de hardware (VRAM ≥16 GB) y complejidad excesiva para objetivo experimental.

---

## 3. Matriz Comparativa Resumen

| Criterio | **A: Gazebo+ArduPilot** | **B: Gazebo+PX4** | **C: AirSim** | **D: Isaac Sim** |
|----------|------------------------|-------------------|---------------|------------------|
| Ubuntu 26.04 nativo | ⚠️ Custom Dockerfile | ✅ Imagen lista | ❌ No | ⚠️ No certificado |
| GPU RTX 4060 8 GB | ✅ Compatible | ✅ Compatible | 🔴 OOM probable | 🔴 Insuficiente |
| Cámara virtual | ✅ mono_cam | ✅ mono_cam | ✅ Nativa | ✅ Nativa (RTX) |
| Streaming GStreamer | 🟡 Instalar en contenedor | 🟡 Instalar en contenedor | ✅ Nativo Python | ✅ Nativo Python |
| Realismo visual | ✅ Alto (PBR) | ✅ Alto (PBR) | ✅ Muy alto (UE) | ✅ Máximo (RTX) |
| Actores dinámicos tráfico | ⚠️ Actor plugin básico | ⚠️ Actor plugin básico | ✅ Traffic Manager | ✅ Behavior scripts |
| Ground truth objetos | ❌ Manual | ❌ Manual | ✅ Parcial (API) | ✅ Automático (Replicator) |
| Complejidad setup | 🟡 Media-Alta | 🟢 Media | 🔴 Muy alta | 🔴 Extrema |
| Tiempo a primer vuelo | ~2-4 h | ~1-2 h | ~1-2 días | ~3-5 días |
| Alineación proyecto (ArduPilot) | ✅ Nativa | ⚠️ Stack distinto | ❌ Propietario | ❌ Propietario |

---

## 4. Recomendación: **Alternativa B — PX4 SITL + Gazebo Harmonic**

**Justificación:**
1. **Imagen Docker lista** (`px4io/px4-sitl-gazebo-ros2:latest`) con Gazebo Harmonic 8.15.0, ROS 2 Jazzy, modelos PX4 (x500, mono_cam).
2. **Hardware compatible**: RTX 4060 8 GB suficiente para Gazebo headless + renderizado cámara + YOLOv8n inferencia (~3-4 GB VRAM total).
3. **Integración ROS 2 nativa**: Puentes MAVLink↔ROS 2 ya configurados en la imagen; facilita streaming cámara vía tópicos ROS 2 → GStreamer en host.
4. **Menor complejidad**: No requiere compilar ArduPilot ni configurar MAVLink externo.
5. **Extensible a ArduPilot**: El modelo x500 + cámara es genérico; el controlador SITL puede cambiarse a ArduPilot después si se requiere (misma interfaz MAVLink).

**Gap a resolver:**
- **GStreamer en contenedor**: Crear Dockerfile derivado instalando `gstreamer1.0-tools gstreamer1.0-plugins-base gstreamer1.0-plugins-good gstreamer1.0-plugins-bad gstreamer1.0-plugins-ugly gstreamer1.0-libav`.
- **Mundo urbano**: No existe en mundos por defecto. Crear mundo SDF personalizado con intersección, vías, edificios, actores (vehículos/peatones via `actor` plugin).
- **Cámara en dron**: Adjuntar `mono_cam` al modelo `x500` vía SDF include + joint fijo.
- **Ground truth objetos**: No automático. Estrategia: (1) Sensor lógico `logical_camera` en Gazebo para bounding boxes 3D ground truth, (2) Anotación manual de frames clave para evaluación precision/recall.

---

## 5. Próximos Pasos (FASE 2)

1. **Dockerfile custom** `Dockerfile.sitl` basado en `px4io/px4-sitl-gazebo-ros2:latest` + GStreamer + modelo x500+cámara + mundo urbano.
2. **Mundo SDF** `urban_intersection.sdf`: intersección 4 vías, edificios, 3-4 vehículos actor, 5-10 peatones actor, texturas PBR.
3. **Modelo dron SDF** `x500_camera.sdf`: include x500 + mono_cam en link `base_link` con pose frontal/inferior configurable.
4. **Launch file** ROS 2: lanza Gazebo + PX4 SITL + bridge MAVLink + nodo cámara → GStreamer UDP.
5. **Adaptador Python** host: recibe UDP GStreamer → OpenCV → `src.inference.yolo_inference.YOLOInference` → FastAPI/MJPEG.

---

## 6. Verificación de Modelo best.pt (SHA256)

```bash
sha256sum runs/detect/runs/train/visdrone_yolov8n_full/weights/best.pt
# Resultado: 678ed65a144d96e88b78d48259d020b5a5b3ebb11080cf08b575a362ca239a3f
```

El modelo `best.pt` (epoch 100, mAP@0.5=0.366 test) será copiado al contenedor SITL o montado como volumen read-only para inferencia.

---

## 7. Recursos Reservados

| Recurso | Asignación |
|---------|------------|
| GPU VRAM | 3 GB Gazebo render + 2 GB YOLOv8n = 5 GB / 8 GB |
| RAM | 8 GB contenedor + 4 GB host = 12 GB / 29 GB |
| CPU | 4 cores contenedor / 12 cores |
| Disco | ~15 GB imagen Docker + 2 GB mundos/modelos |
| Red | Puertos UDP 5600 (GStreamer), 14550 (MAVLink), 8002 (FastAPI) solo localhost |

**Nota:** No ejecutar entrenamiento simultáneo. Detener contenedores forex si necesario (usan ~7.5 GB VRAM según auditoría Fase 0).