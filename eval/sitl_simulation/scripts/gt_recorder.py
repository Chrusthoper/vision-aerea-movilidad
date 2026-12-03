#!/usr/bin/env python3
"""
Nodo ROS 2: Graba ground truth de logical_camera a JSONL.
Ejecutar dentro del contenedor SITL.
"""
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
import json
import time
from gz.msgs.logical_camera_image_pb2 import LogicalCameraImage

# Nota: El mensaje logical_camera de Gazebo se convierte a ROS 2 via gz-transport -> ros_gz_bridge
# El tipo ROS 2 típico es gz_msgs/msg/LogicalCameraImage (o similar)
# Aquí asumimos que ros_gz_bridge lo convierte a un mensaje compatible.

class GtRecorder(Node):
    def __init__(self):
        super().__init__('gt_recorder')

        self.declare_parameter('gt_topic', '/gt/logical_camera')
        self.declare_parameter('output_path', '/tmp/gt_log.jsonl')

        topic = self.get_parameter('gt_topic').value
        output_path = self.get_parameter('output_path').value

        # QoS para ground truth (best effort)
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10
        )

        # Intentar suscribirse al tipo genérico
        from rclpy.serialization import deserialize_message
        from rosidl_runtime_py import get_interface_path
        from rosidl_parser import parse_message_file

        # Usar AnyMsg para flexibilidad
        from rclpy.any_msg import AnyMsg
        self.subscription = self.create_subscription(
            AnyMsg, topic, self.gt_callback, qos
        )

        self.output_file = open(output_path, 'w')
        self.frame_count = 0
        self.get_logger().info(f"GT Recorder: listening on {topic}, writing to {output_path}")

    def gt_callback(self, msg):
        try:
            # msg es AnyMsg, necesitamos deserializar
            # El tipo real depende de ros_gz_bridge; asumimos campos estándar:
            # - header (std_msgs/Header)
            # - model[] con name, pose, bounding_box
            data = {
                'timestamp': time.time(),
                'ros_timestamp': None,
                'models': []
            }

            # Intentar extraer campos comunes
            if hasattr(msg, 'header'):
                data['ros_timestamp'] = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

            if hasattr(msg, 'model'):
                for m in msg.model:
                    model_data = {
                        'name': getattr(m, 'name', ''),
                        'pose': None,
                        'bbox_3d': None
                    }
                    if hasattr(m, 'pose'):
                        p = m.pose
                        model_data['pose'] = {
                            'x': p.position.x, 'y': p.position.y, 'z': p.position.z,
                            'qx': p.orientation.x, 'qy': p.orientation.y,
                            'qz': p.orientation.z, 'qw': p.orientation.w
                        }
                    if hasattr(m, 'bounding_box'):
                        b = m.bounding_box
                        model_data['bbox_3d'] = {
                            'min': {'x': b.min.x, 'y': b.min.y, 'z': b.min.z},
                            'max': {'x': b.max.x, 'y': b.max.y, 'z': b.max.z}
                        }
                    data['models'].append(model_data)

            self.output_file.write(json.dumps(data) + '\n')
            self.frame_count += 1

            if self.frame_count % 300 == 0:
                self.get_logger().info(f"GT frames recorded: {self.frame_count}")

        except Exception as e:
            self.get_logger().error(f"Error in gt_callback: {e}")

    def destroy_node(self):
        self.output_file.close()
        self.get_logger().info(f"GT Recorder shutdown. Total frames: {self.frame_count}")
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = GtRecorder()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()