import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import ExecuteProcess
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from launch_ros.parameter_descriptions import ParameterValue
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.actions import TimerAction
from launch.substitutions import Command, PathJoinSubstitution, TextSubstitution
from launch import LaunchDescription
from launch.substitutions import LaunchConfiguration
from launch.event_handlers import OnProcessExit
from launch.actions import ExecuteProcess, IncludeLaunchDescription, RegisterEventHandler

def generate_launch_description():
    pkg_name = 'my_robot'  # Replace with your package name
    description_folder_name = 'description'
    urdf_file = 'main.urdf.xacro'  # Replace with your URDF or XACRO filename
    # urdf_file = 'examine.urdf.xacro'
    # urdf_file = 'test_diff_drive.xacro.urdf'
    map_file = 'my_saved_map.pgm'
    world_file = 'test_world.world'
    urdf_path = os.path.join(
        get_package_share_directory(pkg_name),
        description_folder_name,
        urdf_file
    )
    pkg_path = get_package_share_directory('my_robot')

    # with open(urdf_path, 'r') as infp:
    #     robot_desc = infp.read()

    robot_desc = ParameterValue(
        Command([
            'xacro ',
            PathJoinSubstitution([
                FindPackageShare('my_robot'),
                description_folder_name,
                urdf_file
            ])
        ]),
        value_type=str
    )

    robot_controllers = PathJoinSubstitution([
        FindPackageShare('my_robot'),
        'config',
        'diff_drive_controller.yaml'
    ])


    #---------------------GAZEBO CLASSIC

    gazebo_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([
                FindPackageShare('gazebo_ros'),
                'launch',
                'gazebo.launch.py'
            ])
        ]),
        launch_arguments={
            'world': PathJoinSubstitution([
            FindPackageShare('my_robot'),
            'world',
            'test_world.world'
        ])
    }.items()
        # launch_arguments={'pause': 'true'}.items()
    )

    spawn_entity = Node(
        package='gazebo_ros',
        executable='spawn_entity.py',
        arguments=[
            '-topic', 'robot_description',
            '-entity', 'my_robot',
            '-x', '0', '-y', '0', '-z', '0.5'  # Small z offset avoids clipping through ground
        ],
        output='screen'
    )

        #---------------------GAZEBO IGNITION

    # gazebo_launch = IncludeLaunchDescription(
    #     PythonLaunchDescriptionSource([
    #         PathJoinSubstitution([
    #             FindPackageShare('ros_ign_gazebo'),
    #             'launch',
    #             'ign_gazebo.launch.py'
    #         ])
    #     ]),
    #     launch_arguments={'ign_args': '-r -v 4 empty.sdf'}.items()
    # )

    # spawn_entity = ExecuteProcess(
    #     cmd=[
    #         'ros2', 'run', 'ros_ign_gazebo', 'create',
    #         '-name', 'my_robot',
    #         '-topic', 'robot_description'
    #     ],
    #     output='screen'
    # )



    yaml_path = os.path.join(pkg_path, 'config', 'diff_drive_controller.yaml')


    load_joint_state_broadcaster = ExecuteProcess(
        cmd=['ros2', 'control', 'load_controller', '--set-state', 'active',
                'joint_state_broadcaster'],
        output='screen'
    )

    load_diff_controller = ExecuteProcess(
        cmd=['ros2', 'control', 'load_controller', '--set-state', 'active',
             'diff_drive_base_controller'],
        output='screen'
    )


    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        output='screen',
        parameters=[{
            'use_sim_time': True,
            'robot_description': robot_desc
        }]
    )


    controller_manager = Node(
        package='controller_manager',
        executable='ros2_control_node',
        parameters=[robot_controllers],
        remappings=[
            ('~/robot_description', '/robot_description')
        ],
        output='screen'
    )

    joint_state_broadcaster_spawner = Node(
        package="controller_manager",
        executable="spawner",
        arguments=["joint_state_broadcaster", "--controller-manager", "/controller_manager"],
    )


    # Optional: Joint state publisher GUI if you have movable joints
    joint_state_publisher_gui = Node(
        package='joint_state_publisher_gui',
        executable='joint_state_publisher_gui',
        name='joint_state_publisher_gui',
        output='screen',
        parameters=[{'use_sim_time' : True}]
    )

    # Start RViz2 with a blank config or your own .rviz config file
    rviz = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        output='screen',
        parameters=[{'use_sim_time' : True}],
        arguments=['-d', os.path.join(
            get_package_share_directory(pkg_name),
            'config',
            'rviz_controller.rviz'  # Replace with your RViz config or remove if not using
        )]
    )

    robot_controller_spawner = Node(
        package="controller_manager",
        executable="spawner",
        arguments=["diff_drive_controller", "--controller-manager", "/controller_manager"],
    )

    delay_rviz_after_joint_state_broadcaster_spawner = RegisterEventHandler(
        event_handler=OnProcessExit(
            target_action=joint_state_broadcaster_spawner,
            on_exit=[rviz],
        )
    )

    delay_joint_state_broadcaster_after_robot_controller_spawner = RegisterEventHandler(
        event_handler=OnProcessExit(
            target_action=robot_controller_spawner,
            on_exit=[joint_state_broadcaster_spawner],
        )
    )
    
    # load_joint_state_broadcaster = Node(
    #     package='controller_manager',
    #     executable='spawner',
    #     arguments=['joint_state_broadcaster', '--controller-manager', '/controller_manager'],
    #     output='screen'
    # )

    # load_diff_controller = Node(
    #     package='controller_manager',
    #     executable='spawner',
    #     arguments=[
    #         'diff_drive_controller',
    #         '--controller-manager', '/controller_manager',
    #         '--param-file', yaml_path
    #     ],
    #     output='screen'
    # )


    #so the urdf controller comes first which will invoke the controller manger then only laod controller comes in

    return LaunchDescription([

        # load_joint_state_broadcaster, #broadcasts joint states (YAML)
        # load_diff_controller, #plug in that converts cmd vel into wheel velocity

        RegisterEventHandler(
            event_handler=OnProcessExit(
                target_action=spawn_entity,
                on_exit=[load_joint_state_broadcaster],
            )
        ),
        RegisterEventHandler(
            event_handler=OnProcessExit(
                target_action=load_joint_state_broadcaster,
                on_exit=[load_diff_controller],
            )
        ),

        gazebo_launch, #spawn the gazebo world
        robot_state_publisher, #for publishing TFs


        spawn_entity, #spawn the actual robot
        # controller_manager, #idk
        


        rviz #rviz for visuals


    ])


