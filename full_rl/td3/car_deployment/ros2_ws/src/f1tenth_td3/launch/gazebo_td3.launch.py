#!/usr/bin/env python3

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, ExecuteProcess
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution, FindExecutable
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from ament_index_python.packages import get_package_share_directory
import os

def generate_launch_description():
    """
    Launch file that starts Gazebo with F1TENTH car and TD3 controller.
    """
    
    # Package paths
    pkg_gazebo_ros = FindPackageShare(package='gazebo_ros')
    pkg_f1tenth_td3 = FindPackageShare(package='f1tenth_td3')
    
    # URDF file path
    urdf_file = os.path.join(
        get_package_share_directory('f1tenth_td3'),
        'urdf',
        'f1tenth_car.urdf'
    )
    
    # World file path
    world_file = os.path.join(
        get_package_share_directory('f1tenth_td3'),
        'worlds',
        'f1tenth_track.world'
    )
    
    # Launch arguments
    model_path_arg = DeclareLaunchArgument(
        'model_path',
        default_value='/home/ethan/F1Tenth/full_rl/models/best_eval_checkpoint.pth',
        description='Path to the trained TD3 model'
    )
    
    # Gazebo launch
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([pkg_gazebo_ros, '/launch/gazebo.launch.py']),
        launch_arguments={
            'world': world_file,
            'verbose': 'true'
        }.items()
    )
    
    # Robot state publisher
    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        parameters=[{'robot_description': open(urdf_file.perform()).read()}],
        output='screen'
    )
    
    # Spawn F1TENTH car in Gazebo
    spawn_entity = Node(
        package='gazebo_ros',
        executable='spawn_entity.py',
        arguments=['-topic', 'robot_description', '-entity', 'f1tenth_car', '-z', '0.1'],
        output='screen'
    )
    
    # TD3 Gazebo Bridge Node (instead of gym direct)
    td3_gazebo_bridge = Node(
        package='f1tenth_td3',
        executable='td3_gazebo_bridge',
        name='td3_gazebo_bridge',
        parameters=[{
            'model_path': LaunchConfiguration('model_path'),
            'max_speed': 6.0,  # Start conservative
            'max_steering': 0.6,
        }],
        output='screen'
    )
    
    return LaunchDescription([
        model_path_arg,
        gazebo,
        robot_state_publisher,
        spawn_entity,
        td3_gazebo_bridge,
    ])
