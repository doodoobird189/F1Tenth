#!/usr/bin/env python3

from launch import LaunchDescription
from launch.actions import ExecuteProcess
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os

def generate_launch_description():
    """
    Simple launch file that starts Gazebo with F1TENTH car and TD3 controller.
    """
    
    # Get package directory
    pkg_dir = get_package_share_directory('f1tenth_td3')
    
    # URDF file path
    urdf_file = os.path.join(pkg_dir, 'urdf', 'f1tenth_car.urdf')
    
    # Read URDF content
    with open(urdf_file, 'r') as file:
        robot_description = file.read()
    
    # Gazebo launch
    gazebo = ExecuteProcess(
        cmd=['gazebo', '--verbose'],
        output='screen'
    )
    
    # Robot state publisher
    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        output='screen',
        parameters=[{'robot_description': robot_description}]
    )
    
    # Spawn robot in Gazebo
    spawn_robot = Node(
        package='gazebo_ros',
        executable='spawn_entity.py',
        name='spawn_f1tenth_car',
        arguments=[
            '-entity', 'f1tenth_car',
            '-topic', '/robot_description',
            '-x', '0.0',
            '-y', '0.0',
            '-z', '0.1'
        ],
        output='screen'
    )
    
    # TD3 Controller
    td3_controller = Node(
        package='f1tenth_td3',
        executable='td3_gazebo_bridge',
        name='td3_gazebo_bridge',
        output='screen',
        parameters=[
            {'model_path': '/home/ethan/F1Tenth/full_rl/models/best_eval_checkpoint.pth'},
            {'device': 'cuda'},
            {'max_speed': 6.0},
            {'max_steering': 0.6},
            {'control_frequency': 20.0}
        ]
    )
    
    return LaunchDescription([
        gazebo,
        robot_state_publisher,
        spawn_robot,
        td3_controller
    ])
