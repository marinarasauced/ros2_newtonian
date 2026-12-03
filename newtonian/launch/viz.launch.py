
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchContext, LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _node(context: LaunchContext) -> list:
    """
    """
    share = get_package_share_directory("newtonian")
    config = LaunchConfiguration("config").perform(context=context)
    if not os.path.isabs(config):
        config = os.path.join(share, "config", f"{config}.yaml")
    markers = [t.strip() for t in LaunchConfiguration("markers_topics").perform(context=context).split(",") if t.strip()]
    parameters: dict[str, object] = {
        "config": config,
        "rate": float(LaunchConfiguration("rate").perform(context=context)),
        "markers_topics": markers,
    }
    for arg in ("odom_topic", "joint_states_topic"):
        value = LaunchConfiguration(arg).perform(context=context)
        if value:
            parameters[arg] = value
    return [
        Node(
            package="newtonian",
            executable="viz",
            name="newtonian_viz",
            output="screen",
            parameters=[parameters],
        ),
    ]


def generate_launch_description():
    """
    """
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                name="config",
                default_value="unitree_go2",
                description="robot config name in config/ or parameter file path",
            ),
            DeclareLaunchArgument(
                name="odom_topic",
                default_value="",
                description="odometry topic override (default : sensors.odom.topic from config)",
            ),
            DeclareLaunchArgument(
                name="joint_states_topic",
                default_value="",
                description="joint state topic override (default : sensors.joint_states.topic from config)",
            ),
            DeclareLaunchArgument(
                name="markers_topics",
                default_value="/unitree_go2/terrain/markers",
                description="comma-separated MarkerArray topics (e.g. terrain markers, rollout lines)",
            ),
            DeclareLaunchArgument(
                name="rate",
                default_value="40.0",
                description="viewer render rate in Hz",
            ),
            OpaqueFunction(
                function=_node
            ),
        ]
    )
