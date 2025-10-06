#!/usr/bin/env python3

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def generate_launch_description():
    """
    Launch file for TD3 driver node.
    
    Usage:
    ros2 launch f1tenth_td3 td3_driver.launch.py model_path:=/path/to/model.pth
    """
    
    # Declare launch arguments
    model_path_arg = DeclareLaunchArgument(
        'model_path',
        default_value='/home/ethan/F1Tenth/full_rl/car_deployment/checkpoint_ep_1500.pth',
        description='Path to the trained TD3 model (.pth file)'
    )
    
    device_arg = DeclareLaunchArgument(
        'device',
        default_value='cuda',
        description='PyTorch device: cuda or cpu'
    )
    
    max_speed_arg = DeclareLaunchArgument(
        'max_speed',
        default_value='8.0',
        description='Maximum speed in m/s'
    )
    
    max_steering_arg = DeclareLaunchArgument(
        'max_steering',
        default_value='0.8',
        description='Maximum steering angle in radians'
    )
    
    # TD3 Driver Node
    td3_driver_node = Node(
        package='f1tenth_td3',
        executable='td3_driver',
        name='td3_driver',
        parameters=[{
            'model_path': LaunchConfiguration('model_path'),
            'device': LaunchConfiguration('device'),
            'max_speed': LaunchConfiguration('max_speed'),
            'max_steering': LaunchConfiguration('max_steering'),
        }],
        output='screen'
    )
    
    return LaunchDescription([
        model_path_arg,
        device_arg,
        max_speed_arg,
        max_steering_arg,
        td3_driver_node,
    ])
