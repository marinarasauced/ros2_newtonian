
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchContext, LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node, SetParameter


def _node(context: LaunchContext) -> list:
    """
    """
    share = get_package_share_directory("newtonian")
    config = LaunchConfiguration("config").perform(context=context)
    if not os.path.isabs(config):
        config = os.path.join(share, "config", f"{config}.yaml")
    parameters: list = [config]
    terrain = LaunchConfiguration("terrain").perform(context=context)
    if terrain:
        if not os.path.isabs(terrain):
            terrain = os.path.join(share, "config", "terrains", f"{terrain}.yaml")
        parameters.append(terrain)
    overrides: dict[str, float] = {}
    for arg, key in (
        ("step_height", "environments.ground.step_height"),
        ("step_length", "environments.ground.step_length"),
        ("slope_angle", "environments.ground.angle"),
    ):
        value = LaunchConfiguration(arg).perform(context=context)
        if value:
            overrides[key] = float(value)
    if overrides:
        parameters.append(overrides)
    namespace = LaunchConfiguration("namespace").perform(context=context).strip("/")
    return [
        Node(
            package="newtonian",
            executable="sim",
            name="newtonian",
            namespace=namespace,
            output="screen",
            parameters=parameters,
        ),
    ]


def generate_launch_description():
    """
    """
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                name="config",
                default_value="racecar",
                description="config name or parameter file path",
            ),
            DeclareLaunchArgument(
                name="namespace",
                default_value="",
                description="optional ROS 2 namespace for the simulator node",
            ),
            DeclareLaunchArgument(
                name="terrain",
                default_value="",
                description="terrain override name in config/terrains (flat, slope, smooth, stairs) or parameter file path",
            ),
            DeclareLaunchArgument(
                name="step_height",
                default_value="",
                description="optional override for stair step_height in meters",
            ),
            DeclareLaunchArgument(
                name="step_length",
                default_value="",
                description="optional override for stair step_length in meters",
            ),
            DeclareLaunchArgument(
                name="slope_angle",
                default_value="",
                description="optional override for slope angle in degrees",
            ),
            DeclareLaunchArgument(
                name="use_sim_time",
                default_value="true",
                description="use /clock time in the nodes of this launch (the simulator always steps on wall time)",
            ),
            SetParameter(
                name="use_sim_time",
                value=LaunchConfiguration("use_sim_time"),
            ),
            OpaqueFunction(
                function=_node
            ),
        ]
    )
