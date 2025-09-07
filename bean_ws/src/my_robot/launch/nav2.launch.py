from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, TimerAction, ExecuteProcess
from launch_ros.actions import Node
from launch.substitutions import PathJoinSubstitution, Command
from launch_ros.substitutions import FindPackageShare
from launch.launch_description_sources import PythonLaunchDescriptionSource
from nav2_common.launch import RewrittenYaml
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch.actions import DeclareLaunchArgument


def generate_launch_description():
    pkg_name = 'my_robot'
    map_yaml_name = 'cafe_map.yaml'
    shared_footprint = "[-0.22, -0.22], [-0.22, 0.22], [0.22, 00.22], [0.22, -0.22]]"


    # Hardcoded internal map and param paths
    map_path = PathJoinSubstitution([
        FindPackageShare(pkg_name),
        'map',
        map_yaml_name
    ])

    params_file = PathJoinSubstitution([
        FindPackageShare(pkg_name),
        'config',
        'nav2_params.yaml'
    ])

    # Substitute map path directly into the yaml
    param_substitutions = {
        'use_sim_time': 'true',
        # 'yaml_filename': map_path,
        # 'local_costmap.local_costmap.footprint': shared_footprint,
        # 'global_costmap.global_costmap.footprint': shared_footprint
    }

    configured_params = RewrittenYaml(
        source_file=params_file,
        root_key='',
        param_rewrites=param_substitutions,
        convert_types=True
    )


    

    # Launch nav2_bringup with rewritten params
    nav2 = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([
            FindPackageShare('nav2_bringup'),
            'launch',
            'bringup_launch.py'
        ])),
        launch_arguments={
            'map': LaunchConfiguration('map'), 
            'use_sim_time': 'true',
            'params_file': configured_params
        }.items(),
        
    )

    # Optional: start RViz with your saved config
    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2_nav',
        output='screen',
        arguments=['-d', PathJoinSubstitution([
            FindPackageShare(pkg_name),
            'config',
            'rviz_nav2.rviz'
        ])],
        parameters=[{'use_sim_time': True}]
    )

    # Optional: publish initial pose after a few seconds
    initial_pose_publisher = TimerAction(
        period=5.0,
        actions=[
            ExecuteProcess(
                cmd=[
                    'ros2', 'topic', 'pub', '--once', '/initialpose',
                    'geometry_msgs/PoseWithCovarianceStamped',
                    '{',
                        'header:', '{frame_id: "map"},',
                        'pose:', '{',
                            'pose:', '{',
                                'position:', '{x: 0.0, y: 0.0, z: 0.0},',
                                'orientation:', '{x: 0.0, y: 0.0, z: 0.0, w: 1.0}',
                            '},',
                            'covariance:', '[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, '
                                           '0.0, 0.0, 0.0, 0.0, 0.0, 0.0, '
                                           '0.0, 0.0, 0.0, 0.0, 0.0, 0.0, '
                                           '0.0, 0.0, 0.0, 0.0, 0.0, 0.0, '
                                           '0.0, 0.0, 0.0, 0.0, 0.0, 0.0, '
                                           '0.0, 0.0, 0.0, 0.0, 0.0, 0.068]'
                        '}',
                    '}'
                ],
                shell=False
            )
        ]
    )

    # Optional: static TF if your map is offset
    static_tf = Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name='static_map_tf',
        arguments=['0', '0', '0', '0', '0', '0', 'map', 'odom']
    )


    lifecycle_manager_localization = Node(
        package='nav2_lifecycle_manager',
        executable='lifecycle_manager',
        name='lifecycle_manager_localization',
        output='screen',
        parameters=[{
            'use_sim_time': LaunchConfiguration('use_sim_time'),
            'autostart': True,
            'node_names': ['map_server', 'amcl']
        }]
    )


    return LaunchDescription([
        
        nav2,
        rviz_node,
        # initial_pose_publisher,
        lifecycle_manager_localization,
        static_tf
    ])
