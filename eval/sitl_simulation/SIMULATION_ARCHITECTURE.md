# Arquitectura de Integración SITL — vision-aerea-movilidad

**Fecha:** 2026-12-03
**Basado en:** COMPATIBILITY_AUDIT.md → Alternativa B (PX4 SITL + Gazebo Harmonic)

---

## 1. Pipeline Completo

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         CONTENEDOR DOCKER (lab-ubuntu)                      │
│  px4io/px4-sitl-gazebo-ros2:latest + GStreamer (custom Dockerfile)         │
│                                                                             │
│  ┌──────────────┐    MAVLink/ROS2    ┌──────────────┐    GStreamer UDP     │
│  │  Gazebo      │ ◄────────────────► │  PX4 SITL    │ ───────────────────► │
│  │  Harmonic    │    (puente ROS2)   │  (x500)      │   Puerto 5600        │
│  │  + Mundo     │                    │              │                      │
│  │  Urbano      │                    │              │                      │
│  └──────┬───────┘                    └──────────────┘                      │
│         │                                                                     │
│         │ Camera Sensor (mono_cam @30Hz, 1280×960)                          │
│         ▼                                                                     │
│  ┌──────────────┐    ROS 2 Topic     ┌──────────────┐                       │
│  │  gz::sim::   │ ─────────────────► │  ROS 2 Bridge│                       │
│  │  Camera      │   /camera/image    │  (image_trans│                       │
│  │  Plugin      │    _raw            │   port)      │                       │
│  └──────────────┘                    └──────┬───────┘                       │
│                                             │                                │
│                                             ▼                                │
│                                    ┌──────────────┐                          │
│                                    │  GStreamer   │                          │
│                                    │  Pipeline:   │                          │
│                                    │  appsrc →    │                          │
│                                    │  x264enc →   │                          │
│                                    │  rtph264pay →│                          │
│                                    │  udpsink     │                          │
│                                    └──────┬───────┘                          │
│                                           │                                  │
│                                           ▼                                  │
│                                    Puerto 5600 (UDP)                         │
│                                           │                                  │
└───────────────────────────────────────────│──────────────────────────────────┘
                                            │
                                            ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                           HOST (lab-ubuntu)                                 │
│                                                                             │
│  ┌──────────────────┐    OpenCV/NumPy    ┌──────────────────────────────┐  │
│  │  Adaptador       │ ─────────────────► │  YOLOInference               │  │
│  │  Python (sitl_   │    frames BGR      │  (src.inference.yolo_        │  │
│  │  video_receiver) │                    │   inference.YOLOInference)   │  │
│  │  GStreamer UDP   │                    │  model=best.pt (SHA256)      │  │
│  │  → appsink       │                    │  device=cuda:0               │  │
│  └──────────────────┘                    └──────────────┬──────────────┘  │
│                                                         │                  │
│                                                         ▼                  │
│                                                ┌──────────────────┐        │
│                                                │  FastAPI App     │        │
│                                                │  (app/main.py)   │        │
│                                                │  /stream (MJPEG) │        │
│                                                │  /health         │        │
│                                                └──────────────────┘        │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Componentes Detallados

### 2.1 Contenedor Docker SITL

**Imagen base:** `px4io/px4-sitl-gazebo-ros2:latest`
- Gazebo Sim (gz) 8.15.0 (Harmonic)
- ROS 2 Jazzy
- PX4 firmware + modelos (x500, mono_cam, px4vision)
- MAVLink/ROS 2 bridge (micro-XRCE-DDS + mavros)

**Dockerfile custom (`Dockerfile.sitl`):**
```dockerfile
FROM px4io/px4-sitl-gazebo-ros2:latest

# Instalar GStreamer completo
RUN apt-get update && apt-get install -y --no-install-recommends \
    gstreamer1.0-tools \
    gstreamer1.0-plugins-base \
    gstreamer1.0-plugins-good \
    gstreamer1.0-plugins-bad \
    gstreamer1.0-plugins-ugly \
    gstreamer1.0-libav \
    python3-gst-1.0 \
    && rm -rf /var/lib/apt/lists/*

# Copiar modelo dron con cámara y mundo urbano
COPY models/x500_camera/ /opt/px4-gazebo/share/gz/models/x500_camera/
COPY worlds/urban_intersection.sdf /opt/px4-gazebo/share/gz/worlds/urban_intersection.sdf

# Copiar launch file y scripts
COPY launch/sitl_camera.launch.py /opt/ros/jazzy/share/px4_gazebo/launch/
COPY scripts/gst_camera_stream.py /usr/local/bin/

# Entrypoint personalizado
COPY entrypoint_sitl.sh /entrypoint_sitl.sh
RUN chmod +x /entrypoint_sitl.sh /usr/local/bin/gst_camera_stream.py

ENTRYPOINT ["/entrypoint_sitl.sh"]
```

### 2.2 Modelo Drón con Cámara (`models/x500_camera/model.sdf`)

```xml
<?xml version="1.0" encoding="UTF-8"?>
<sdf version="1.9">
  <model name="x500_camera">
    <include merge="true">
      <uri>model://x500</uri>
    </include>
    <!-- Cámara frontal (forward-facing) -->
    <joint name="camera_joint" type="fixed">
      <parent>base_link</parent>
      <child>camera_link</child>
      <pose>0.15 0 0.05 0 -0.3 0</pose>  <!-- x=forward, z=up, pitch=-17° -->
    </joint>
    <link name="camera_link">
      <inertial>
        <mass>0.05</mass>
        <inertia>
          <ixx>0.00004</ixx><ixy>0</ixy><ixz>0</ixz>
          <iyy>0.00004</iyy><iyz>0</iyz><izz>0.00004</izz>
        </inertia>
      </inertial>
      <sensor name="camera" type="camera">
        <gz_frame_id>camera_link</gz_frame_id>
        <pose>0 0 0 0 0 0</pose>
        <camera>
          <horizontal_fov>1.57</horizontal_fov>  <!-- 90° -->
          <image>
            <width>1280</width>
            <height>720</height>
            <format>R8G8B8</format>
          </image>
          <clip><near>0.1</near><far>100</far></clip>
        </camera>
        <always_on>1</always_on>
        <update_rate>30</update_rate>
        <visualize>false</visualize>
      </sensor>
    </link>
  </model>
</sdf>
```

**Pose cámara configurable vía parámetros ROS 2:**
- `camera_pose_x`: offset forward (default 0.15 m)
- `camera_pose_z`: offset up (default 0.05 m)
- `camera_pitch`: pitch angle rad (default -0.3 ≈ -17°)
- `camera_fov`: horizontal FOV rad (default 1.57 ≈ 90°)
- `camera_width/height`: resolución (default 1280×720)

### 2.3 Mundo Urbano (`worlds/urban_intersection.sdf`)

Características:
- **Intersección 4 vías** (calles 12 m ancho, aceras 3 m)
- **Edificios** (bloques 20×20×15 m, texturas PBR)
- **Actores dinámicos:**
  - 4 vehículos (actor plugin, trayectorias cerradas en calles)
  - 8 peatones (actor plugin, cruces peatonales)
- **Iluminación:** Sol direccional + skybox, sombras activadas
- **Suelo:** Asfalto PBR + marcas viales

### 2.4 Launch File ROS 2 (`launch/sitl_camera.launch.py`)

```python
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('world', default_value='urban_intersection.sdf'),
        DeclareLaunchArgument('model', default_value='x500_camera'),
        DeclareLaunchArgument('camera_topic', default_value='/camera/image_raw'),
        DeclareLaunchArgument('gst_port', default_value='5600'),
        DeclareLaunchArgument('gst_host', default_value='host.docker.internal'),

        # Gazebo Sim
        ExecuteProcess(
            cmd=['gz', 'sim', '-r', LaunchConfiguration('world')],
            output='screen'
        ),

        # PX4 SITL (lanzado por entrypoint vía MAVLink)
        # Bridge ROS 2 ↔ MAVLink (micro-XRCE-DDS agent ya corriendo en contenedor base)

        # Nodo streaming GStreamer
        Node(
            package='px4_gazebo',
            executable='gst_camera_stream.py',
            name='gst_camera_stream',
            parameters=[{
                'camera_topic': LaunchConfiguration('camera_topic'),
                'gst_host': LaunchConfiguration('gst_host'),
                'gst_port': LaunchConfiguration('gst_port'),
                'bitrate': 4000000,  # 4 Mbps
                'framerate': 30,
            }],
            output='screen'
        ),
    ])
```

### 2.5 Script GStreamer en Contenedor (`scripts/gst_camera_stream.py`)

```python
#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import gi
gi.require_version('Gst', '1.0')
gi.require_version('GstApp', '1.0')
from gi.repository import Gst, GstApp, GLib

class GstCameraStream(Node):
    def __init__(self):
        super().__init__('gst_camera_stream')
        self.declare_parameter('camera_topic', '/camera/image_raw')
        self.declare_parameter('gst_host', 'host.docker.internal')
        self.declare_parameter('gst_port', 5600)
        self.declare_parameter('bitrate', 4000000)
        self.declare_parameter('framerate', 30)

        topic = self.get_parameter('camera_topic').value
        host = self.get_parameter('gst_host').value
        port = self.get_parameter('gst_port').value
        bitrate = self.get_parameter('bitrate').value
        fps = self.get_parameter('framerate').value

        self.bridge = CvBridge()
        self.subscription = self.create_subscription(Image, topic, self.image_callback, 10)

        # Pipeline GStreamer: appsink (ROS) → appsink → x264enc → rtph264pay → udpsink
        pipeline_str = (
            f"appsrc name=src is-live=true block=true format=time "
            f"caps=video/x-raw,format=BGR,width=1280,height=720,framerate={fps}/1 "
            f"! videoconvert "
            f"! x264enc tune=zerolatency bitrate={bitrate//1000} speed-preset=superfast "
            f"! rtph264pay config-interval=1 pt=96 "
            f"! udpsink host={host} port={port} sync=false async=false"
        )
        Gst.init(None)
        self.pipeline = Gst.parse_launch(pipeline_str)
        self.appsrc = self.pipeline.get_by_name('src')
        self.pipeline.set_state(Gst.State.PLAYING)

        self.get_logger().info(f"GStreamer streaming to {host}:{port}")

    def image_callback(self, msg):
        cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        # Convertir a buffer GStreamer
        data = cv_image.tobytes()
        buf = Gst.Buffer.new_allocate(None, len(data), None)
        buf.fill(0, data)
        buf.pts = buf.dts = GLib.get_monotonic_time() * 1000
        buf.duration = int(1e9 / 30)
        self.appsrc.emit('push-buffer', buf)

    def destroy_node(self):
        self.pipeline.set_state(Gst.State.NULL)
        super().destroy_node()

def main():
    rclpy.init()
    node = GstCameraStream()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
```

### 2.6 Adaptador Host (`scripts/sitl_video_receiver.py`)

```python
#!/usr/bin/env python3
"""
Receptor GStreamer UDP → OpenCV frames → YOLOInference → FastAPI MJPEG
Ejecutar en host (lab-ubuntu) fuera del contenedor.
"""
import cv2
import numpy as np
import gi
gi.require_version('Gst', '1.0')
gi.require_version('GstApp', '1.0')
from gi.repository import Gst, GstApp, GLib
import threading
import queue
import time
from src.inference.yolo_inference import YOLOInference

class SitlVideoReceiver:
    def __init__(self, port=5600, model_path='best.pt', device='cuda:0'):
        self.port = port
        self.frame_queue = queue.Queue(maxsize=2)
        self.running = False
        self.inference = YOLOInference(model_path=model_path, device=device, conf=0.25, iou=0.45)

        # Pipeline: udpsrc → rtph264depay → h264parse → avdec_h264 → videoconvert → appsink
        pipeline_str = (
            f"udpsrc port={port} caps=application/x-rtp,media=video,clock-rate=90000,encoding-name=H264,payload=96 "
            f"! rtph264depay ! h264parse ! avdec_h264 ! videoconvert ! video/x-raw,format=BGR "
            f"! appsink name=sink emit-signals=true max-buffers=1 drop=true sync=false"
        )
        Gst.init(None)
        self.pipeline = Gst.parse_launch(pipeline_str)
        self.appsink = self.pipeline.get_by_name('sink')
        self.appsink.connect('new-sample', self.on_new_sample)

    def on_new_sample(self, sink):
        sample = sink.emit('pull-sample')
        buf = sample.get_buffer()
        caps = sample.get_caps()
        height = caps.get_structure(0).get_value('height')
        width = caps.get_structure(0).get_value('width')
        ok, map_info = buf.map(Gst.MapFlags.READ)
        if ok:
            frame = np.frombuffer(map_info.data, dtype=np.uint8).reshape((height, width, 3))
            buf.unmap(map_info)
            # Inferencia YOLO
            detections = self.inference.infer(frame)
            # Dibujar detecciones
            annotated = self.draw_detections(frame, detections)
            try:
                self.frame_queue.put_nowait(annotated)
            except queue.Full:
                pass  # Dropar frame antiguo
        return Gst.FlowReturn.OK

    def draw_detections(self, frame, detections):
        for det in detections:
            x1, y1, x2, y2 = map(int, det.xyxy)
            conf = det.conf
            cls_id = det.cls
            label = f"{self.inference.class_names[cls_id]} {conf:.2f}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        return frame

    def start(self):
        self.running = True
        self.pipeline.set_state(Gst.State.PLAYING)

    def get_latest_frame(self):
        try:
            return self.frame_queue.get_nowait()
        except queue.Empty:
            return None

    def stop(self):
        self.running = False
        self.pipeline.set_state(Gst.State.NULL)

# Integración con FastAPI (app/main.py)
# El endpoint /stream leerá frames de receiver.get_latest_frame() y los enviará como MJPEG
```

---

## 3. Integración con App Existente (`app/main.py`)

La app actual ya tiene:
- `YOLOInference` class en `src/inference/yolo_inference.py`
- Endpoint `/stream` MJPEG
- Endpoint `/health`

**Cambios mínimos requeridos:**
1. Añadir parámetro `--source sitl` o variable entorno `VIDEO_SOURCE=sitl`
2. En modo SITL, instanciar `SitlVideoReceiver` en lugar de `cv2.VideoCapture`
3. Loop de lectura: `frame = receiver.get_latest_frame()` en lugar de `cap.read()`
4. El resto del pipeline (inferencia, encoding MJPEG) **sin cambios** — reutiliza `YOLOInference.infer()`

---

## 4. Configuración de Puertos

| Servicio | Puerto | Protocolo | Origen → Destino |
|----------|--------|-----------|------------------|
| MAVLink (PX4 ↔ QGroundControl) | 14550 | UDP | Contenedor → Host |
| MAVLink (PX4 ↔ ROS 2 bridge) | 14540 | UDP | Interno contenedor |
| GStreamer Video (H.264/RTP) | 5600 | UDP | Contenedor → Host |
| FastAPI App | 8002 | TCP | Host → Cliente (navegador) |
| ROS 2 DDS | 7400-7500 | UDP | Interno contenedor |

**Nota:** `host.docker.internal` resuelve a IP host desde contenedor (Docker Desktop/Engine 20.04+). En Linux nativo, usar `--add-host=host.docker.internal:host-gateway` al hacer `docker run`.

---

## 5. Métricas a Registrar (runtime_metrics.json)

```json
{
  "timestamp": "2026-12-03T...",
  "scenario": "urban_intersection_alt_20m",
  "pipeline_latency_ms": {
    "gazebo_render": 0,
    "gstreamer_encode": 0,
    "network_transport": 0,
    "gstreamer_decode": 0,
    "yolo_inference": 0,
    "mjpeg_encode": 0,
    "total_e2e": 0
  },
  "fps": {
    "gazebo_camera": 30,
    "received": 0,
    "inference": 0,
    "stream_output": 0
  },
  "detections_per_frame": {"mean": 0, "std": 0, "min": 0, "max": 0},
  "gpu_vram_mb": {"gazebo": 0, "yolo": 0, "total": 0},
  "cpu_percent": 0
}
```

---

## 6. Checklist de Validación (FASE 4 - Prueba de Concepto)

- [ ] Contenedor Docker construye sin errores (`docker build -f Dockerfile.sitl -t vision-sitl .`)
- [ ] Gazebo lanza mundo urbano (`gz sim -r urban_intersection.sdf`)
- [ ] PX4 SITL arranca y conecta MAVLink (QGroundControl ve dron)
- [ ] Modelo `x500_camera` spawnea correctamente en Gazebo
- [ ] Cámara publica tópico ROS 2 `/camera/image_raw` (30 Hz, 1280×720)
- [ ] GStreamer pipeline en contenedor codifica y envía UDP a host:5600
- [ ] Host recibe frames via `sitl_video_receiver.py` (OpenCV + GStreamer appsink)
- [ ] `YOLOInference.infer(frame)` produce detecciones en frames SITL
- [ ] FastAPI `/stream` muestra vídeo MJPEG con bounding boxes
- [ ] Latencia E2E < 200 ms, FPS inference > 10 en GPU
- [ ] Métricas guardadas en `eval/sitl_simulation/runtime_metrics.json`