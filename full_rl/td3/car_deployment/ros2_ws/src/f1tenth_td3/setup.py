from setuptools import setup, find_packages
import os
from glob import glob

package_name = 'f1tenth_td3'

setup(
    name=package_name,
    version='1.0.0',
    packages=find_packages(),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
        ('share/' + package_name + '/worlds', glob('worlds/*.sdf')),
    ],
    install_requires=[
        'setuptools',
        'rclpy',
        'sensor-msgs',
        'nav-msgs', 
        'ackermann-msgs',
        'geometry-msgs',
        'std-msgs',
    ],
    zip_safe=True,
    maintainer='Your Name',
    maintainer_email='your.email@domain.com',
    description='F1TENTH TD3 driver for autonomous racing',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'td3_driver = f1tenth_td3.td3_driver_node:main',
            'td3_gazebo_bridge = f1tenth_td3.td3_gazebo_bridge:main',
            'td3_f1tenth_direct = f1tenth_td3.td3_f1tenth_direct:main',
            'td3_physical_car = f1tenth_td3.td3_physical_car:main',
        ],
    },
)
