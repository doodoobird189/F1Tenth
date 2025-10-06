#!/usr/bin/env python3

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
import os

def generate_launch_description():
    """
    Complete launch file that starts F1TENTH simulator + TD3 driver together.
    
    Usage:
    ros2 launch f1tenth_td3 complete_system.launch.py
    """
    
    # Launch arguments
    model_path_arg = DeclareLaunchArgument(
        'model_path',
        default_value='/home/ethan/F1Tenth/full_rl/models/best_eval_checkpoint.pth',
        description='Path to the trained TD3 model'
    )
    
    map_name_arg = DeclareLaunchArgument(
        'map_name',
        default_value='Nuerburgring',
        description='Map to load in simulator'
    )
    
    device_arg = DeclareLaunchArgument(
        'device',
        default_value='cuda',
        description='PyTorch device: cuda or cpu'
    )
    
    max_speed_arg = DeclareLaunchArgument(
        'max_speed',
        default_value='6.0',  # Start conservative
        description='Maximum speed in m/s'
    )
    
    # F1TENTH Simulator Launch
    try:
        simulator_launch = IncludeLaunchDescription(
            PythonLaunchDescriptionSource([
                PathJoinSubstitution([
                    FindPackageShare('f1tenth_simulator'),
                    'launch',
                    'simulator.launch.py'
                ])
            ]),
            launch_arguments={
                'map': LaunchConfiguration('map_name'),
            }.items(),
        )
    except:
        # Fallback if package structure is different
        print("Warning: Could not find f1tenth_simulator launch file. You may need to start it manually.")
        simulator_launch = None
    
    # TD3 Driver Node
    td3_driver_node = Node(
        package='f1tenth_td3',
        executable='td3_driver',
        name='td3_driver',
        parameters=[{
            'model_path': LaunchConfiguration('model_path'),
            'device': LaunchConfiguration('device'),
            'max_speed': LaunchConfiguration('max_speed'),
            'max_steering': 0.8,
        }],
        output='screen'
    )
    
    # Build launch description
    launch_desc = [
        model_path_arg,
        map_name_arg,
        device_arg,
        max_speed_arg,
    ]
    
    if simulator_launch is not None:
        launch_desc.append(simulator_launch)
    
    launch_desc.append(td3_driver_node)
    
    return LaunchDescription(launch_desc)
