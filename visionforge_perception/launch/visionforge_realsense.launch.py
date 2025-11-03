"""
VisionForge RealSense Launch File
Launches the complete perception pipeline with Intel RealSense camera
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    """Generate launch description for VisionForge with RealSense"""

    # Declare launch arguments
    camera_serial = LaunchConfiguration('camera_serial')
    camera_fps = LaunchConfiguration('camera_fps')
    enable_depth = LaunchConfiguration('enable_depth')
    enable_rgb = LaunchConfiguration('enable_rgb')
    model_path = LaunchConfiguration('model_path')
    confidence_threshold = LaunchConfiguration('confidence_threshold')
    iou_threshold = LaunchConfiguration('iou_threshold')
    enable_tracking = LaunchConfiguration('enable_tracking')
    enable_grasp_planning = LaunchConfiguration('enable_grasp_planning')
    visualize = LaunchConfiguration('visualize')

    return LaunchDescription([
        # Launch arguments
        DeclareLaunchArgument(
            'camera_serial',
            default_value='',
            description='RealSense camera serial number (empty for first available)'
        ),
        DeclareLaunchArgument(
            'camera_fps',
            default_value='30',
            description='Camera frame rate'
        ),
        DeclareLaunchArgument(
            'enable_depth',
            default_value='true',
            description='Enable depth stream'
        ),
        DeclareLaunchArgument(
            'enable_rgb',
            default_value='true',
            description='Enable RGB stream'
        ),
        DeclareLaunchArgument(
            'model_path',
            default_value='$(find visionforge_perception)/ml_models/tensorrt/yolov8n.engine',
            description='Path to YOLOv8 TensorRT engine'
        ),
        DeclareLaunchArgument(
            'confidence_threshold',
            default_value='0.25',
            description='Detection confidence threshold'
        ),
        DeclareLaunchArgument(
            'iou_threshold',
            default_value='0.45',
            description='NMS IoU threshold'
        ),
        DeclareLaunchArgument(
            'enable_tracking',
            default_value='true',
            description='Enable object tracking'
        ),
        DeclareLaunchArgument(
            'enable_grasp_planning',
            default_value='true',
            description='Enable grasp planning'
        ),
        DeclareLaunchArgument(
            'visualize',
            default_value='true',
            description='Enable visualization'
        ),

        # RealSense camera node
        Node(
            package='realsense2_camera',
            executable='realsense2_camera_node',
            name='realsense_camera',
            namespace='camera',
            parameters=[{
                'serial_no': camera_serial,
                'enable_depth': enable_depth,
                'enable_color': enable_rgb,
                'enable_infra1': False,
                'enable_infra2': False,
                'depth_module.profile': '640x480x30',
                'rgb_camera.profile': '640x480x30',
                'align_depth.enable': True,
                'spatial_filter.enable': True,
                'temporal_filter.enable': True,
                'disparity_filter.enable': True,
                'hole_filling_filter.enable': True,
            }],
            remappings=[
                ('/camera/color/image_raw', '/visionforge/rgb/image'),
                ('/camera/aligned_depth_to_color/image_raw', '/visionforge/depth/image'),
                ('/camera/color/camera_info', '/visionforge/rgb/camera_info'),
            ]
        ),

        # VisionForge perception pipeline
        Node(
            package='visionforge_perception',
            executable='perception_node',
            name='visionforge_perception',
            namespace='visionforge',
            output='screen',
            parameters=[{
                'model_path': model_path,
                'confidence_threshold': confidence_threshold,
                'iou_threshold': iou_threshold,
                'enable_tracking': enable_tracking,
                'enable_cuda_nms': True,
                'enable_cuda_pointcloud': True,
                'max_detections': 100,
                'input_width': 640,
                'input_height': 640,
            }],
            remappings=[
                ('/visionforge/rgb/image', '/visionforge/rgb/image'),
                ('/visionforge/depth/image', '/visionforge/depth/image'),
            ]
        ),

        # 6D Pose estimation node
        Node(
            package='visionforge_perception',
            executable='pose_estimation_node',
            name='pose_estimation',
            namespace='visionforge',
            output='screen',
            parameters=[{
                'model_type': 'pvn3d',
                'use_cuda': True,
            }]
        ),

        # Object tracking node
        Node(
            package='visionforge_perception',
            executable='tracking_node',
            name='object_tracking',
            namespace='visionforge',
            output='screen',
            condition=launch.conditions.IfCondition(enable_tracking),
            parameters=[{
                'tracking_algorithm': 'kalman',
                'process_noise': 0.01,
                'measurement_noise': 0.1,
                'max_age': 30,
                'min_hits': 3,
            }]
        ),

        # Grasp planning node
        Node(
            package='visionforge_perception',
            executable='grasp_planning_node',
            name='grasp_planning',
            namespace='visionforge',
            output='screen',
            condition=launch.conditions.IfCondition(enable_grasp_planning),
            parameters=[{
                'gripper_type': 'parallel_jaw',
                'gripper_width': 0.08,
                'num_grasp_candidates': 10,
                'grasp_quality_threshold': 0.5,
            }]
        ),

        # Visualization node
        Node(
            package='visionforge_perception',
            executable='visualization_node',
            name='visualization',
            namespace='visionforge',
            output='screen',
            condition=launch.conditions.IfCondition(visualize),
            parameters=[{
                'draw_detections': True,
                'draw_poses': True,
                'draw_grasps': True,
                'draw_tracking_ids': True,
                'draw_point_cloud': True,
            }]
        ),

        # Performance monitor
        Node(
            package='visionforge_perception',
            executable='performance_monitor_node',
            name='performance_monitor',
            namespace='visionforge',
            output='screen',
            parameters=[{
                'publish_rate': 1.0,
                'enable_gpu_metrics': True,
            }]
        ),
    ])
