#!/usr/bin/env python3

from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration

def generate_launch_description():
    return LaunchDescription([
        # Declare launch arguments
        DeclareLaunchArgument(
            'model_path',
            default_value='/home/racecar/td3_deployment/checkpoint_ep_1500.pth',
            description='Path to the TD3 model checkpoint'
        ),
        DeclareLaunchArgument(
            'max_speed',
            default_value='3.0',
            description='Maximum speed for physical car (m/s)'
        ),
        DeclareLaunchArgument(
            'max_steering',
            default_value='0.8',
            description='Maximum steering angle (radians)'
        ),
        
        # TD3 Physical Car Node
        Node(
            package='f1tenth_td3',
            executable='td3_physical_car.py',
            name='td3_physical_car_node',
            output='screen',
            parameters=[{
                'model_path': LaunchConfiguration('model_path'),
                'device': 'cpu',  # Physical car typically uses CPU
                'max_speed': LaunchConfiguration('max_speed'),
                'max_steering': LaunchConfiguration('max_steering'),
            }]
        ),
    ])
