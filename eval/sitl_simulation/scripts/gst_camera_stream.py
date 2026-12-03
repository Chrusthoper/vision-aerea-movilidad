#!/usr/bin/env python3
"""
Nodo ROS 2: Streaming cámara Gazebo → GStreamer H.264/RTP → UDP.
Ejecutar dentro del contenedor SITL.
"""
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import gi
gi.require_version('Gst', '1.0')
gi.require_version('GstApp', '1.0')
from gi.repository import Gst, GstApp, GLib
import threading
import sys

class GstCameraStream(Node):
    def __init__(self):
        super().__init__('gst_camera_stream')

        # Parámetros
        self.declare_parameter('camera_topic', '/camera/image_raw')
        self.declare_parameter('gst_host', 'host.docker.internal')
        self.declare_parameter('gst_port', 5600)
        self.declare_parameter('bitrate', 4000000)
        self.declare_parameter('framerate', 30)
        self.declare_parameter('width', 1280)
        self.declare_parameter('height', 720)

        topic = self.get_parameter('camera_topic').value
        host = self.get_parameter('gst_host').value
        port = self.get_parameter('gst_port').value
        bitrate = self.get_parameter('bitrate').value
        fps = self.get_parameter('framerate').value
        width = self.get_parameter('width').value
        height = self.get_parameter('height').value

        # QoS para sensor de cámara (best effort, keep last)
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        self.bridge = CvBridge()
        self.subscription = self.create_subscription(Image, topic, self.image_callback, qos)

        # Inicializar GStreamer
        Gst.init(None)

        # Pipeline: appsink (recibe frames ROS) → videoconvert → x264enc → rtph264pay → udpsink
        pipeline_str = (
            f"appsrc name=src is-live=true block=true format=time do-timestamp=true "
            f"caps=video/x-raw,format=BGR,width={width},height={height},framerate={fps}/1 "
            f"! videoconvert "
            f"! x264enc tune=zerolatency bitrate={bitrate//1000} speed-preset=superfast "
            f"key-int-max={fps*2} bframes=0 "
            f"! rtph264pay config-interval=1 pt=96 "
            f"! udpsink host={host} port={port} sync=false async=false "
            f"max-bitrate={bitrate} "
        )

        self.get_logger().info(f"GStreamer pipeline: {pipeline_str}")
        self.get_logger().info(f"Streaming to {host}:{port} (H.264/{bitrate//1000}kbps/{fps}fps)")

        self.pipeline = Gst.parse_launch(pipeline_str)
        self.appsrc = self.pipeline.get_by_name('src')

        # Bus para mensajes de error
        bus = self.pipeline.get_bus()
        bus.add_signal_watch()
        bus.connect('message', self.on_bus_message)

        # Estado inicial
        ret = self.pipeline.set_state(Gst.State.PLAYING)
        if ret == Gst.StateChangeReturn.FAILURE:
            self.get_logger().error("Failed to start GStreamer pipeline")
            sys.exit(1)

        self.frame_count = 0
        self.last_log_time = self.get_clock().now()

    def on_bus_message(self, bus, message):
        if message.type == Gst.MessageType.ERROR:
            err, debug = message.parse_error()
            self.get_logger().error(f"GStreamer error: {err}, debug: {debug}")
        elif message.type == Gst.MessageType.WARNING:
            err, debug = message.parse_warning()
            self.get_logger().warn(f"GStreamer warning: {err}, debug: {debug}")
        elif message.type == Gst.MessageType.EOS:
            self.get_logger().info("GStreamer EOS received")

    def image_callback(self, msg):
        try:
            # Convertir ROS Image → OpenCV BGR
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')

            # Verificar dimensiones
            h, w = cv_image.shape[:2]
            expected_w = self.get_parameter('width').value
            expected_h = self.get_parameter('height').value
            if w != expected_w or h != expected_h:
                # Redimensionar si necesario
                cv_image = cv2.resize(cv_image, (expected_w, expected_h))

            # Crear buffer GStreamer
            data = cv_image.tobytes()
            buf = Gst.Buffer.new_allocate(None, len(data), None)
            buf.fill(0, data)

            # Timestamp: usar timestamp del mensaje ROS
            ros_time = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
            buf.pts = buf.dts = ros_time
            buf.duration = int(1e9 / self.get_parameter('framerate').value)
            buf.flags |= Gst.BufferFlags.LIVE

            # Push al appsrc
            ret = self.appsrc.emit('push-buffer', buf)
            if ret != Gst.FlowReturn.OK:
                self.get_logger().warn(f"appsrc push-buffer failed: {ret}")

            self.frame_count += 1

            # Log periódico
            now = self.get_clock().now()
            if (now - self.last_log_time).nanoseconds > 10_000_000_000:  # 10s
                self.get_logger().info(f"Frames sent: {self.frame_count}")
                self.last_log_time = now

        except Exception as e:
            self.get_logger().error(f"Error in image_callback: {e}")

    def destroy_node(self):
        self.get_logger().info(f"Shutting down. Total frames sent: {self.frame_count}")
        if hasattr(self, 'pipeline'):
            self.pipeline.set_state(Gst.State.NULL)
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = GstCameraStream()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    # Import cv2 here to avoid issues if not available
    try:
        import cv2
    except ImportError:
        print("OpenCV (cv2) not available. Install python3-opencv.")
        sys.exit(1)
    main()