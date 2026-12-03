#!/bin/bash
# entrypoint_sitl.sh — Entry point para contenedor SITL
# Lanza: micro-XRCE-DDS Agent, PX4 SITL, Gazebo, ROS 2 launch

set -e

echo "=== SITL Container Starting ==="
echo "ROS_DOMAIN_ID: ${ROS_DOMAIN_ID:-0}"
echo "GAZEBO_MODEL_PATH: ${GAZEBO_MODEL_PATH}"
echo "GZ_SIM_RESOURCE_PATH: ${GZ_SIM_RESOURCE_PATH}"

# 1. Iniciar micro-XRCE-DDS Agent (para PX4 ↔ ROS 2 bridge)
echo "Starting micro-XRCE-DDS Agent..."
MicroXRCEAgent udp4 -p 8888 &
XRCE_PID=$!
sleep 2

# 2. Iniciar PX4 SITL (en background)
echo "Starting PX4 SITL..."
cd /home/px4/PX4-Autopilot
# Usar el script de inicio estándar de la imagen base
# Nota: La imagen px4io/px4-sitl-gazebo-ros2 ya tiene PX4 compilado
# El modelo por defecto es x500, pero nosotros spawnamos x500_camera via Gazebo service
# PX4 SITL espera el modelo en Gazebo; usamos el vehículo "gazebo-classic-quad" o similar
# Para PX4 + Gazebo Harmonic, el modelo se define en el mundo SDF
# Aquí solo arrancamos el binario PX4 que conecta al XRCE-DDS agent
./build/px4_sitl_default/bin/px4 -i 0 -d ./build/px4_sitl_default/etc &
PX4_PID=$!
sleep 3

# 3. Configurar host.docker.internal para GStreamer
# En Linux, host.docker.internal no existe por defecto; añadir a /etc/hosts
HOST_GATEWAY=$(ip route | awk '/default/ {print $3}')
echo "$HOST_GATEWAY host.docker.internal" >> /etc/hosts
echo "Added host.docker.internal -> $HOST_GATEWAY to /etc/hosts"

# 4. Source ROS 2
source /opt/ros/jazzy/setup.bash
source /home/px4/PX4-Autopilot/Tools/simulation/gazebo-classic/setup_gazebo.bash 2>/dev/null || true

# 5. Lanzar archivo launch ROS 2 (Gazebo + spawn + streaming)
echo "Launching ROS 2 launch file: sitl_camera.launch.py"
ros2 launch px4_gazebo sitl_camera.launch.py \
    world:=urban_intersection.sdf \
    model:=x500_camera \
    camera_topic:=/camera/image_raw \
    gt_topic:=/gt/logical_camera \
    gst_host:=host.docker.internal \
    gst_port:=5600 \
    bitrate:=4000000 \
    framerate:=30 \
    spawn_x:=0.0 \
    spawn_y:=0.0 \
    spawn_z:=25.0 \
    spawn_yaw:=0.0

# 6. Cleanup al salir
trap "echo 'Shutting down...'; kill $PX4_PID $XRCE_PID 2>/dev/null; exit 0" SIGTERM SIGINT

# Mantener contenedor vivo
wait $PX4_PID