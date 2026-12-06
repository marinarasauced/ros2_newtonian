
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
    overrides: dict[str, object] = {"config": config}
    marker_topics = [t.strip() for t in LaunchConfiguration("marker_topics").perform(context=context).split(",") if t.strip()]
    if marker_topics:
        overrides["marker_topics"] = marker_topics
    namespace = LaunchConfiguration("namespace").perform(context=context).strip("/")
    return [
        Node(
            package="newtonian",
            executable="viz",
            name="newtonian_viz",
            namespace=namespace,
            output="screen",
            parameters=[config, overrides],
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
                name="namespace",
                default_value="",
                description="optional ROS 2 namespace for the visualizer node",
            ),
            DeclareLaunchArgument(
                name="marker_topics",
                default_value="",
                description="optional comma-separated MarkerArray topics override",
            ),
            OpaqueFunction(
                function=_node
            ),
        ]
    )
