# Diseño de Escenario Urbano SITL — vision-aerea-movilidad

**Fecha:** 2026-12-03
**Basado en:** SIMULATION_ARCHITECTURE.md, COMPATIBILITY_AUDIT.md

---

## 1. Mundo Base: `urban_intersection.sdf`

### 1.1 Geometría y Layout

```
                    NORTE
                      │
         ┌────────────┼────────────┐
         │  Edificio  │  Edificio  │
         │   NW       │   NE       │
         │            │            │
    ────┼────────────┼────────────┼────  CALLE E-O (12m ancho, 2 carriles + aceras)
         │            │            │
         │  Edificio  │  Edificio  │
         │   SW       │   SE       │
         └────────────┼────────────┘
                      │
                      SUR
```

**Dimensiones:**
- Mundo: 200×200 m (suficiente para vuelo 50-100 m radio)
- Intersección central: 40×40 m
- Calles: 12 m ancho (2 carriles 3.5m + 2 aceras 2.5m)
- Manzanas: 80×80 m cada una (edificios ocupan ~60%)
- Altura edificios: 10-20 m (variación aleatoria)

### 1.2 Actores Dinámicos (Gazebo `actor` plugin)

| Actor | Tipo | Trayectoria | Velocidad | Comportamiento |
|-------|------|-------------|-----------|----------------|
| vehicle_1 | Sedan (model://vehicle_sedan) | Calle E→O, carril Norte | 13.9 m/s (50 km/h) | Loop continuo, freno en intersección |
| vehicle_2 | Bus (model://vehicle_bus) | Calle O→E, carril Sur | 8.3 m/s (30 km/h) | Loop, paradas simuladas |
| vehicle_3 | Van (model://vehicle_van) | Calle N→S, carril Este | 11.1 m/s (40 km/h) | Loop |
| vehicle_4 | Motorcycle (model://vehicle_motorcycle) | Calle S→N, carril Oeste | 16.7 m/s (60 km/h) | Loop, zigzag leve |
| pedestrian_1..8 | Peatón (model://person_walking) | Cruces peatonales + aceras | 1.4 m/s (5 km/h) | Cruce sincronizado semáforo, paseo aceras |

**Modelos de vehículos/peatones:** Usar modelos de Gazebo Fuel o crear SDF simples con mesh + collision + actor plugin. Ver sección 1.4.

### 1.3 Elementos Estáticos

- **Semáforos:** 4 esquinas (modelos visuales, no funcionales — actores usan waypoints temporizados)
- **Marcas viales:** Líneas continuas, discontinuas, cebra, stop
- **Señales verticales:** Stop, ceda, límite velocidad (visuales)
- **Mobiliario urbano:** Farolas, bancos, papeleras (baja densidad)
- **Vegetación:** Árboles en aceras (model://tree_simple) — oclusiones parciales

### 1.4 Modelos Requeridos (SDF)

Todos en `/opt/px4-gazebo/share/gz/models/` o descargados de Gazebo Fuel:

| Modelo | Fuente | Notas |
|--------|--------|-------|
| `vehicle_sedan` | Fuel / custom | Mesh ~4.5×1.8×1.4 m, 4 ruedas, collision box |
| `vehicle_bus` | Fuel / custom | Mesh ~12×2.5×3.5 m |
| `vehicle_van` | Fuel / custom | Mesh ~5×2×2.5 m |
| `vehicle_motorcycle` | Fuel / custom | Mesh ~2×0.8×1.2 m |
| `person_walking` | Fuel / custom | Mesh animado o estático + actor plugin |
| `building_block` | Custom | Caja texturada PBR, ventanas via material |
| `traffic_light` | Custom | 3 luces (R/Y/G), solo visual |
| `road_markings` | Custom | Planos texturizados en suelo |

**Estrategia práctica:** Para PoC (FASE 4), usar **solo modelos primitivos** (cajas con texturas) para vehículos y peatones. Modelos realistas se añaden en FASE 5.

### 1.5 Iluminación y Atmósfera

```xml
<light name="sun" type="directional">
  <cast_shadows>true</cast_shadows>
  <pose>0 0 100 0 0 0</pose>
  <diffuse>0.9 0.9 0.85 1</diffuse>
  <specular>0.3 0.3 0.3 1</specular>
  <attenuation>
    <range>1000</range>
    <linear>0.001</linear>
    <quadratic>0.0001</quadratic>
  </attenuation>
  <direction>-0.3 -0.5 -1</direction>  <!-- Tarde, sombras largas -->
</light>
<sky>
  <time>16:00</time>
  <sunrise>6:30</sunrise>
  <sunset>19:30</sunset>
</sky>
```

**Variantes de iluminación (FASE 5):**
- Mañana (10:00) — sol alto, sombras cortas
- Tarde (16:00) — sol bajo, sombras largas, glare
- Noche (22:00) — farolas + luces vehículos, baja luz
- Nublado — luz difusa, sin sombras duras

---

## 2. Modelo Drón: `x500_camera`

### 2.1 Configuración Base (hereda de `x500`)

- **Tipo:** Cuadricóptero X500 (PX4 reference)
- **Masa:** 2.0 kg
- **Dimensiones:** 0.5×0.5×0.2 m (sin hélices)
- **Motores:** 4× KV980, hélices 10×4.5
- **Batería:** 4S 5000 mAh (simulada, infinita en SITL)
- **Autonomía simulada:** Ilimitada (SITL sin modelo batería realista)

### 2.2 Cámara

| Parámetro | Valor Default | Rango Experimental |
|-----------|---------------|-------------------|
| **Pose relativa a base_link** | x=0.15, y=0, z=0.05 | x: 0.1-0.3, z: 0-0.1 |
| **Orientación (pitch)** | -17° (-0.3 rad) | -90° (nadir) a +10° (frontal) |
| **FOV horizontal** | 90° (1.57 rad) | 60°-120° |
| **Resolución** | 1280×720 | 640×480, 1920×1080 |
| **FPS** | 30 | 15, 30, 60 |
| **Formato** | BGR8 (RGB) | BGR8, RGB8 |

**Montajes experimentales (FASE 5):**
1. **Frontal** (pitch -10°): Vuelo hacia adelante, detección obstáculos
2. **Oblicua** (pitch -45°): Vista cenital-frontal, detección tráfico
3. **Nadir** (pitch -90°): Vista vertical, mapeo, conteo
4. **Estabilizada** (gimbal simulado): Pitch compensado por actitud dron

### 2.3 Sensores Adicionales (para ground truth)

- **IMU:** 250 Hz (ya en x500)
- **GPS/NavSat:** 30 Hz (ya en x500/px4vision)
- **Barómetro:** 50 Hz
- **Logical Camera (ground truth objetos):** Sensor tipo `logical_camera` en `camera_link` — devuelve lista de entidades en FOV con pose 3D, bounding box 3D, tipo. **Clave para evaluación cuantitativa (FASE 6C).**

---

## 3. Escenarios de Vuelo (FASE 5)

Cada escenario = 1 vuelo de 60-120 s, grabado completo.

| ID | Nombre | Parámetros Clave | Objetivo |
|----|--------|------------------|----------|
| **S1** | Altitud fija 20 m | alt=20m, pitch=-45°, vel=5m/s, recto | Baseline detección cenital |
| **S2** | Altitud fija 50 m | alt=50m, pitch=-45°, vel=5m/s | Objetos pequeños (bicicleta, moto) |
| **S3** | Altitud variable | alt=10→50→10m rampa, pitch=-45° | Robustez a escala |
| **S4** | Pitch variable | alt=30m, pitch=-10°→-90° rampa | Transición frontal↔nadir |
| **S5** | Vuelo estacionario | alt=25m, pitch=-45°, hover 60s | Estabilidad temporal, FPS |
| **S6** | Vuelo lateral (crab) | alt=25m, pitch=-45°, vel=3m/s lateral | Paralaje, oclusión dinámica |
| **S7** | Movimiento cámara | alt=25m, pitch=-45°±15° senoidal | Vibración, estabilización |
| **S8** | Tráfico denso | S1 + 8 vehículos + 16 peatones | Detección múltiple, oclusiones |
| **S9** | Tráfico escaso | S1 + 1 vehículo + 2 peatones | Falsos positivos, fondo |
| **S10** | Oclusión intencional | Edificio bloquea 50% FOV 10s | Recuperación track |
| **S11** | Iluminación mañana | S1, sun=10:00 | Sombras cortas, alto contraste |
| **S12** | Iluminación tarde | S1, sun=16:00 | Sombras largas, glare |
| **S13** | Iluminación noche | S1, sun=22:00, farolas ON | Baja luz, luces artificiales |
| **S14** | Nublado | S1, sky overcast | Luz difusa, sin sombras |

**Condiciones registradas por escenario:**
- Altitud, pitch, yaw, velocidad, posición (MAVLink)
- Parámetros cámara (FOV, res, FPS)
- Configuración mundo (actores, iluminación, clima)
- Timestamp inicio/fin, duración

---

## 4. Generación de Ground Truth (FASE 6C)

**⚠️ Gazebo NO proporciona ground truth de detección 2D automáticamente.**

### 4.1 Sensor `logical_camera` (Gazebo nativo)

```xml
<sensor name="logical_cam_gt" type="logical_camera">
  <gz_frame_id>camera_link</gz_frame_id>
  <pose>0 0 0 0 0 0</pose>
  <logical_camera>
    <near>0.1</near>
    <far>100</far>
    <horizontal_fov>1.57</horizontal_fov>
    <aspect_ratio>1.77</aspect_ratio>
  </logical_camera>
  <always_on>1</always_on>
  <update_rate>30</update_rate>
</sensor>
```

**Publica:** `gz.msgs.LogicalCameraImage` → ROS 2 bridge → tópico `/gt/logical_camera`
**Contenido por frame:** Lista de modelos en FOV con:
- `model_name` (ej. "vehicle_sedan_1")
- `pose` (posición 3D + orientación relativa a cámara)
- `bounding_box` (min/max 3D en coords cámara)

### 4.2 Proyección 3D → 2D (Ground Truth Bounding Boxes)

Script offline: para cada frame sincronizado (timestamp cámara RGB + timestamp logical_camera):
1. Tomar `bounding_box` 3D de cada objeto en logical_camera
2. Proyectar 8 vértices a 2D usando matriz intrínseca cámara (fx, fy, cx, cy known de SDF)
3. Calcular bbox 2D: `xmin, ymin, xmax, ymax` en pixels
4. Asociar clase: mapear `model_name` → clase VisDrone (car, bus, van, truck, motorcycle, bicycle, pedestrian, person, tricycle, awning-tricycle)

**Mapeo modelos Gazebo → Clases VisDrone:**

| Modelo Gazebo | Clase VisDrone | Notas |
|---------------|----------------|-------|
| vehicle_sedan | car | |
| vehicle_bus | bus | |
| vehicle_van | van | |
| vehicle_truck | truck | Si se añade |
| vehicle_motorcycle | motorcycle | |
| vehicle_bicycle | bicycle | Si se añade |
| person_walking | pedestrian | De pie/caminando |
| person_standing | people | Estático |
| vehicle_tricycle | tricycle | Si se añade |
| vehicle_awning_tricycle | awning-tricycle | Si se añade |

### 4.3 Sincronización Temporal

- Cámara RGB: timestamp `header.stamp` (ROS 2 time)
- Logical camera: timestamp `header.stamp` (mismo reloj ROS 2)
- Tolerancia sincronización: ±16 ms (1 frame @ 30 Hz = 33 ms)
- Guardar pares sincronizados en `eval/sitl_simulation/ground_truth/`

### 4.4 Limitaciones Conocidas

1. **Logical camera ve todo en FOV** — incluye edificios, suelo, cielo si no se filtra. Filtrar por `model_name` conocido.
2. **No hay occlusions reasoning** — logical camera reporta objetos aunque estén ocultos por otros. Para evaluación realista, renderizar depth map y verificar visibilidad.
3. **Actores dinámicos** — logical camera rastrea actores correctamente si tienen modelo único.
4. **No hay anotación 2D nativa** — proyección 3D→2D aproximada; error ~2-5 px por discretización.

---

## 5. Archivos de Configuración

### 5.1 `config/scenario_base.yaml`

```yaml
world: "urban_intersection.sdf"
drone_model: "x500_camera"
camera:
  width: 1280
  height: 720
  fps: 30
  fov_h_deg: 90
  pitch_deg: -45
  offset_x: 0.15
  offset_z: 0.05
drone:
  initial_altitude: 25.0
  initial_position: [0, 0, 25]
  initial_yaw: 0.0
actors:
  vehicles: 4
  pedestrians: 8
lighting:
  time: "16:00"
  shadows: true
simulation:
  duration_sec: 120
  real_time_factor: 1.0
output:
  record_video: true
  video_path: "eval/sitl_simulation/videos/"
  record_gt: true
  gt_path: "eval/sitl_simulation/ground_truth/"
```

### 5.2 `config/experiment_matrix.yaml`

```yaml
experiments:
  - id: "S1"
    name: "baseline_20m"
    inherits: "base"
    drone:
      initial_altitude: 20.0
    camera:
      pitch_deg: -45
    actors:
      vehicles: 4
      pedestrians: 8
    lighting:
      time: "16:00"
    duration_sec: 60

  - id: "S2"
    name: "alt_50m"
    inherits: "base"
    drone:
      initial_altitude: 50.0

  - id: "S3"
    name: "alt_ramp_10_50"
    inherits: "base"
    drone:
      initial_altitude: 10.0
    # Trayectoria: rampa altitud en script de vuelo

  - id: "S4"
    name: "pitch_ramp_frontal_nadir"
    inherits: "base"
    camera:
      pitch_deg: -10  # inicio
    # Trayectoria: pitch -10 → -90 en 60s

  - id: "S5"
    name: "hover_60s"
    inherits: "base"
    drone:
      initial_altitude: 25.0
    duration_sec: 60
    # Trayectoria: hover

  - id: "S6"
    name: "lateral_crab"
    inherits: "base"
    # Trayectoria: movimiento lateral

  - id: "S7"
    name: "camera_vibration"
    inherits: "base"
    # Pitch oscilante ±15° a 2 Hz

  - id: "S8"
    name: "dense_traffic"
    inherits: "base"
    actors:
      vehicles: 8
      pedestrians: 16

  - id: "S9"
    name: "sparse_traffic"
    inherits: "base"
    actors:
      vehicles: 1
      pedestrians: 2

  - id: "S10"
    name: "occlusion_building"
    inherits: "base"
    # Trayectoria: pasa detrás de edificio

  - id: "S11"
    name: "light_morning"
    inherits: "base"
    lighting:
      time: "10:00"

  - id: "S12"
    name: "light_afternoon"
    inherits: "base"
    lighting:
      time: "16:00"

  - id: "S13"
    name: "light_night"
    inherits: "base"
    lighting:
      time: "22:00"
      streetlights: true

  - id: "S14"
    name: "light_overcast"
    inherits: "base"
    lighting:
      time: "14:00"
      clouds: true
      shadows: false
```

---

## 6. Checklist FASE 3 (Escenario)

- [ ] Mundo `urban_intersection.sdf` creado y cargable en Gazebo (`gz sim -r urban_intersection.sdf`)
- [ ] 4 modelos vehículo + 1 peatón creados (primitivos texturizados)
- [ ] Actor plugins configurados con waypoints en calles
- [ ] Modelo `x500_camera` creado, hereda `x500`, incluye cámara + logical_camera
- [ ] Cámara parametrizable vía ROS 2 params (pose, FOV, res, FPS)
- [ ] Iluminación configurada (sol direccional + skybox, sombras)
- [ ] Ground truth pipeline: logical_camera → ROS 2 → proyección 3D→2D → bbox 2D + clase
- [ ] Config YAML base y matriz experimentos creados
- [ ] Directorio `eval/sitl_simulation/{worlds,models,config,ground_truth,videos}` listo