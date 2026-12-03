#!/usr/bin/env python3
"""
Launch file ROS 2 para SITL con cámara y streaming GStreamer.
Compatible con px4io/px4-sitl-gazebo-ros2:latest (ROS 2 Jazzy).
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, TimerAction
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

def generate_launch_description():
    return LaunchDescription([
        # Argumentos de lanzamiento
        DeclareLaunchArgument(
            'world',
            default_value='urban_intersection.sdf',
            description='Archivo mundo SDF a cargar en Gazebo'
        ),
        DeclareLaunchArgument(
            'model',
            default_value='x500_camera',
            description='Modelo de dron a spawnear'
        ),
        DeclareLaunchArgument(
            'camera_topic',
            default_value='/camera/image_raw',
            description='Tópico ROS 2 de la cámara RGB'
        ),
        DeclareLaunchArgument(
            'gt_topic',
            default_value='/gt/logical_camera',
            description='Tópico ROS 2 de ground truth (logical_camera)'
        ),
        DeclareLaunchArgument(
            'gst_host',
            default_value='host.docker.internal',
            description='Host destino para streaming GStreamer UDP'
        ),
        DeclareLaunchArgument(
            'gst_port',
            default_value='5600',
            description='Puerto UDP destino para streaming GStreamer'
        ),
        DeclareLaunchArgument(
            'bitrate',
            default_value='4000000',
            description='Bitrate H.264 en bps'
        ),
        DeclareLaunchArgument(
            'framerate',
            default_value='30',
            description='Framerate streaming'
        ),
        DeclareLaunchArgument(
            'spawn_x',
            default_value='0.0',
            description='Posición X inicial dron'
        ),
        DeclareLaunchArgument(
            'spawn_y',
            default_value='0.0',
            description='Posición Y inicial dron'
        ),
        DeclareLaunchArgument(
            'spawn_z',
            default_value='25.0',
            description='Altitud inicial dron (metros)'
        ),
        DeclareLaunchArgument(
            'spawn_yaw',
            default_value='0.0',
            description='Yaw inicial dron (radianes)'
        ),

        # 1. Gazebo Sim (se lanza primero)
        ExecuteProcess(
            cmd=[
                'gz', 'sim', '-r',
                PathJoinSubstitution([
                    FindPackageShare('px4_gazebo'),
                    'worlds',
                    LaunchConfiguration('world')
                ])
            ],
            output='screen',
            name='gazebo_sim'
        ),

        # 2. Spawn modelo dron en Gazebo (tras 3s para que Gazebo inicie)
        TimerAction(
            period=3.0,
            actions=[
                ExecuteProcess(
                    cmd=[
                        'gz', 'service', '-s', '/world/urban_intersection/create',
                        '--reqtype', 'gz.msgs.EntityFactory',
                        '--reptype', 'gz.msgs.Boolean',
                        '--timeout', '5000',
                        '--req', 'sdf_filename: "model://' + LaunchConfiguration('model') + '", pose: {position: {x: ' + LaunchConfiguration('spawn_x') + ', y: ' + LaunchConfiguration('spawn_y') + ', z: ' + LaunchConfiguration('spawn_z') + '}, orientation: {x: 0, y: 0, z: ' + LaunchConfiguration('spawn_yaw') + ', w: 1}}, name: "x500_camera"'
                    ],
                    output='screen',
                    name='spawn_drone'
                ),
            ]
        ),

        # 3. Nodo streaming GStreamer (ROS 2 → UDP)
        TimerAction(
            period=5.0,
            actions=[
                Node(
                    package='px4_gazebo',
                    executable='gst_camera_stream.py',
                    name='gst_camera_stream',
                    parameters=[{
                        'camera_topic': LaunchConfiguration('camera_topic'),
                        'gst_host': LaunchConfiguration('gst_host'),
                        'gst_port': LaunchConfiguration('gst_port'),
                        'bitrate': LaunchConfiguration('bitrate'),
                        'framerate': LaunchConfiguration('framerate'),
                    }],
                    output='screen',
                    respawn=True,
                    respawn_delay=2.0
                ),
            ]
        ),

        # 4. Nodo ground truth recorder (opcional)
        TimerAction(
            period=5.0,
            actions=[
                Node(
                    package='px4_gazebo',
                    executable='gt_recorder.py',
                    name='gt_recorder',
                    parameters=[{
                        'gt_topic': LaunchConfiguration('gt_topic'),
                        'output_path': '/tmp/gt_log.jsonl',
                    }],
                    output='screen',
                    respawn=True,
                    respawn_delay=2.0
                ),
            ]
        ),
    ])