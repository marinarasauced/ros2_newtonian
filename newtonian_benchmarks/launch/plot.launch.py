
from launch import LaunchContext, LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration


def _process(context: LaunchContext) -> list:
    raw_dirs = LaunchConfiguration("dirs").perform(context=context).strip()
    dirs = [d.strip() for d in raw_dirs.replace(",", " ").split() if d.strip()] or ["results"]

    cmd: list[str] = ["ros2", "run", "newtonian_benchmarks", "plot", *dirs]

    for arg, flag in (
        ("out", "--out"),
        ("kinds", "--kinds"),
        ("scenario", "--scenario"),
        ("seed", "--seed"),
        ("controller", "--controller"),
        ("format", "--format"),
    ):
        val = LaunchConfiguration(arg).perform(context=context).strip()
        if val:
            cmd += [flag, val]

    return [ExecuteProcess(cmd=cmd, output="screen")]


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument(name="dirs", default_value="results", description="results folders (default 'results' resolves results/latest)"),
            DeclareLaunchArgument(name="out", default_value="", description="optional output root folder"),
            DeclareLaunchArgument(name="kinds", default_value="overview,survival,envelope,compare,health", description="comma-separated plot kinds (also accepts 'failures' or 'video')"),
            DeclareLaunchArgument(name="scenario", default_value="", description="on-request scenario name (e.g. smooth_vx-0.6 or smoke__smooth_vx-0.6)"),
            DeclareLaunchArgument(name="seed", default_value="", description="optional seed filter (used with scenario)"),
            DeclareLaunchArgument(name="controller", default_value="", description="optional controller filter (used with scenario)"),
            DeclareLaunchArgument(name="format", default_value="png", description="output image format (png, pdf, svg)"),
            OpaqueFunction(function=_process),
        ]
    )
