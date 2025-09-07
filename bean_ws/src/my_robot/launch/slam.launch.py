from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare
from launch_ros.actions import Node
from launch.actions import TimerAction

def generate_launch_description():

    pkg_name = 'my_robot'

    slam_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([
                FindPackageShare('slam_toolbox'),
                'launch',
                'online_async_launch.py'  # Or online_sync_launch.py
            ])
        ]),
        launch_arguments={
            'use_sim_time': 'true',
            'slam_params_file': PathJoinSubstitution([
                FindPackageShare(pkg_name),
                'config',
                'slam_config.yaml'
            ])
        }.items()
    )

    rviz_slam = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2_slam',
        output='screen',
        arguments=['-d', PathJoinSubstitution([
            FindPackageShare(pkg_name),
            'config',
            'rviz_slam.rviz'
        ])],
        parameters=[{'use_sim_time': True}]
    )

    # laser_filter = Node(
    #     package='laser_filters',
    #     executable='scan_to_scan_filter_chain',
    #     name='laser_scan_filter',
    #     output='screen',
    #     parameters=[PathJoinSubstitution([
    #     FindPackageShare('my_robot'),  # Change this to your actual package name
    #     'config',
    #     'scan_filter.yaml'
    #     ])],
    #     remappings=[
    #         ('scan', '/scan'),  # Input raw scan
    #         ('scan_filtered', '/scan_filtered')  # Output filtered scan
    #     ]
    # )

    return LaunchDescription([
        TimerAction(
            period=3.0,  # Delay SLAM by 3 seconds
            actions=[slam_launch]
        ),
        rviz_slam
    ])