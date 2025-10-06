import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, TimerAction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory

def generate_launch_description():
    # Get the package directory
    pkg_dir = get_package_share_directory('f1tenth_td3')
    
    # World file
    world_file = os.path.join(pkg_dir, 'worlds', 'racetrack.sdf')
    
    # Launch Gazebo with the correct gz sim command
    gazebo = ExecuteProcess(
        cmd=['/opt/ros/jazzy/opt/gz_tools_vendor/bin/gz', 'sim', world_file, '--verbose', '2'],
        output='screen',
        shell=False
    )
    
    # TD3 F1TENTH controller node
    td3_controller = Node(
        package='f1tenth_td3',
        executable='td3_f1tenth_direct',
        name='td3_f1tenth_controller',
        output='screen',
        parameters=[{
            'model_path': '/home/ethan/F1Tenth/full_rl/models/best_eval_checkpoint.pth',
            'map_name': 'Spielberg',
            'num_agents': 1
        }]
    )
    
    return LaunchDescription([
        gazebo,
        TimerAction(
            period=5.0,  # Wait 5 seconds for Gazebo to fully start
            actions=[td3_controller]
        )
    ])
