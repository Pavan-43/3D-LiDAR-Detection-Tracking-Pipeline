"""
Launch file for the 3D LiDAR Detection & Tracking Pipeline.
Week 3: Full Pipeline — Player + Preprocess + Ground + Cluster + BBox + Tracker

Usage:
  ros2 launch lidar_pipeline_bringup pipeline.launch.py \
    data_dir:=/home/pavan/lidar_pipeline_ws/data/kitti/raw/2011_09_26/2011_09_26_drive_0005_sync/velodyne_points/data
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():

    data_dir_arg = DeclareLaunchArgument(
        'data_dir', default_value='',
        description='Path to KITTI velodyne .bin files')

    playback_rate_arg = DeclareLaunchArgument(
        'playback_rate', default_value='10.0',
        description='LiDAR playback rate in Hz')

    # ---- Static TF ----
    static_tf = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='velodyne_tf',
        arguments=['0', '0', '0', '0', '0', '0', 'map', 'velodyne'],
    )

    # ---- Node 1: KITTI Player ----
    kitti_player = Node(
        package='kitti_player',
        executable='kitti_player_node',
        name='kitti_player',
        output='screen',
        parameters=[{
            'data_dir': LaunchConfiguration('data_dir'),
            'playback_rate': LaunchConfiguration('playback_rate'),
            'loop': True,
            'frame_id': 'velodyne',
        }],
    )

    # ---- Node 2: Preprocessing ----
    preprocessing = Node(
        package='lidar_preprocessing',
        executable='preprocessing_node',
        name='lidar_preprocessing',
        output='screen',
        parameters=[{
            'x_min': 0.0, 'x_max': 70.0,
            'y_min': -40.0, 'y_max': 40.0,
            'z_min': -2.0, 'z_max': 1.0,
            'voxel_leaf_size': 0.1,
            'use_outlier_removal': False,
        }],
    )

    # ---- Node 3: Ground Removal ----
    ground_removal = Node(
        package='ground_removal',
        executable='ground_removal_node',
        name='ground_removal',
        output='screen',
        parameters=[{
            'distance_threshold': 0.2,
            'max_iterations': 200,
            'ransac_iterations': 2,
            'ground_z_max': 0.5,
        }],
    )

    # ---- Node 4: Clustering ----
    clustering = Node(
        package='object_clustering',
        executable='clustering_node',
        name='object_clustering',
        output='screen',
        parameters=[{
            'cluster_tolerance': 0.5,
            'min_cluster_size': 20,
            'max_cluster_size': 25000,
            'min_box_size': 0.2,
            'max_box_size': 15.0,
        }],
    )

    # ---- Node 5: Bounding Box Fitting ----
    bbox_fitting = Node(
        package='bbox_fitting',
        executable='bbox_fitting_node',
        name='bbox_fitting',
        output='screen',
        parameters=[{
            'min_points_for_pca': 10,
        }],
    )

    # ---- Node 6: Object Tracking ----
    tracking = Node(
        package='object_tracking',
        executable='tracking_node',
        name='object_tracking',
        output='screen',
        parameters=[{
            'max_association_dist': 3.0,
            'confirm_hits': 3,
            'max_misses': 5,
            'dt': 0.1,
            'process_noise_pos': 0.5,
            'process_noise_vel': 1.0,
            'measurement_noise': 0.3,
        }],
    )

    # ---- RViz2 ----
    rviz = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        output='screen',
    )

    return LaunchDescription([
        data_dir_arg,
        playback_rate_arg,
        LogInfo(msg=['Starting FULL LiDAR Pipeline with data from: ',
                     LaunchConfiguration('data_dir')]),
        static_tf,
        kitti_player,
        preprocessing,
        ground_removal,
        clustering,
        bbox_fitting,
        tracking,
        rviz,
    ])
