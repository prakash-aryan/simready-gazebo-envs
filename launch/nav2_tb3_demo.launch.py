#!/usr/bin/env python3
"""Self-contained ROS 2 Jazzy Nav2 + Gazebo bridge launch file for TurtleBot3 Burger and Crazyflie 2.1."""

from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node, SetParameter
from launch_ros.descriptions import ParameterFile
from nav2_common.launch import RewrittenYaml


def generate_launch_description():
    repo_dir = Path(__file__).resolve().parent.parent
    bridge_cfg = str(repo_dir / "config" / "gz_ros_bridge.yaml")
    nav2_params_path = str(repo_dir / "config" / "nav2_tb3_burger_params.yaml")
    tb3_urdf_path = Path("/opt/ros/jazzy/share/turtlebot3_gazebo/urdf/turtlebot3_burger.urdf")
    robot_desc = tb3_urdf_path.read_text(encoding="utf-8")

    map_yaml = LaunchConfiguration("map")
    tb3_x = LaunchConfiguration("tb3_x", default="0.0")
    tb3_y = LaunchConfiguration("tb3_y", default="0.0")
    tb3_yaw = LaunchConfiguration("tb3_yaw", default="0.0")

    configured_params = ParameterFile(
        RewrittenYaml(
            source_file=nav2_params_path,
            root_key="",
            param_rewrites={"use_sim_time": "True", "autostart": "True"},
            convert_types=True,
        ),
        allow_substs=True,
    )

    lifecycle_nodes = [
        "map_server",
        "controller_server",
        "smoother_server",
        "planner_server",
        "behavior_server",
        "bt_navigator",
        "waypoint_follower",
        "velocity_smoother",
    ]

    bridge_node = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        name="gz_ros_bridge",
        output="screen",
        parameters=[{"config_file": bridge_cfg, "use_sim_time": True}],
    )

    rsp_node = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        name="robot_state_publisher",
        output="screen",
        parameters=[{"use_sim_time": True, "robot_description": robot_desc}],
    )

    map_odom_tf = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="map_to_odom_tf",
        output="screen",
        arguments=[
            "--x", tb3_x,
            "--y", tb3_y,
            "--z", "0.0",
            "--yaw", tb3_yaw,
            "--pitch", "0.0",
            "--roll", "0.0",
            "--frame-id", "map",
            "--child-frame-id", "odom",
        ],
        parameters=[{"use_sim_time": True}],
    )

    nav_nodes = [
        Node(
            package="nav2_map_server",
            executable="map_server",
            name="map_server",
            output="screen",
            parameters=[configured_params, {"yaml_filename": map_yaml}],
        ),
        Node(
            package="nav2_controller",
            executable="controller_server",
            name="controller_server",
            output="screen",
            parameters=[configured_params],
            remappings=[("cmd_vel", "cmd_vel_nav")],
        ),
        Node(
            package="nav2_smoother",
            executable="smoother_server",
            name="smoother_server",
            output="screen",
            parameters=[configured_params],
        ),
        Node(
            package="nav2_planner",
            executable="planner_server",
            name="planner_server",
            output="screen",
            parameters=[configured_params],
        ),
        Node(
            package="nav2_behaviors",
            executable="behavior_server",
            name="behavior_server",
            output="screen",
            parameters=[configured_params],
            remappings=[("cmd_vel", "cmd_vel_nav")],
        ),
        Node(
            package="nav2_bt_navigator",
            executable="bt_navigator",
            name="bt_navigator",
            output="screen",
            parameters=[configured_params],
        ),
        Node(
            package="nav2_waypoint_follower",
            executable="waypoint_follower",
            name="waypoint_follower",
            output="screen",
            parameters=[configured_params],
        ),
        Node(
            package="nav2_velocity_smoother",
            executable="velocity_smoother",
            name="velocity_smoother",
            output="screen",
            parameters=[configured_params],
            remappings=[("cmd_vel", "cmd_vel_nav"), ("cmd_vel_smoothed", "cmd_vel")],
        ),
        Node(
            package="nav2_lifecycle_manager",
            executable="lifecycle_manager",
            name="lifecycle_manager_navigation",
            output="screen",
            parameters=[
                {"use_sim_time": True},
                {"autostart": True},
                {"node_names": lifecycle_nodes},
            ],
        ),
    ]

    return LaunchDescription([
        DeclareLaunchArgument("map", description="Full path to occupancy map YAML"),
        DeclareLaunchArgument("tb3_x", default_value="0.0"),
        DeclareLaunchArgument("tb3_y", default_value="0.0"),
        DeclareLaunchArgument("tb3_yaw", default_value="0.0"),
        SetParameter("use_sim_time", True),
        bridge_node,
        rsp_node,
        map_odom_tf,
        *nav_nodes,
    ])
